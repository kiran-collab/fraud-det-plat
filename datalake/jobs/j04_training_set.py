"""04 - TRAINING. Point-in-time-correct feature set (plus a leaky twin).

Every entity aggregate is computed over ``rowsBetween(unboundedPreceding, -1)``
-- strictly PRIOR rows of the same uid. The -1 is the whole ballgame: the
default frame in Spark includes the current row, so the obvious spelling of
"average amount for this account" silently includes the transaction being
scored. On a fraud dataset that inflates AUC by a wide margin and the model
collapses in production.

``uid_prior_fraud_count`` carries a second, subtler constraint. Knowing an
account's past fraud is legitimate -- but only once the chargeback has actually
arrived, which takes 30-120 days. Counting a fraud label the instant it exists
in the table means using information the real system would not have had for a
month. So that feature is lagged by ``LABEL_LAG_DAYS`` and any fraud newer than
that is invisible to it.

A deliberately LEAKY twin of the same table is written alongside, so the next
job can put a number on what the discipline is worth rather than asserting it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyspark.sql import Window
from pyspark.sql import functions as F

import conf
import schema
from spark_session import build

LABEL_LAG_DAYS = 30
SEC_PER_DAY = 86_400


def _entity_features(narrow, leaky: bool):
    """Window aggregates over a NARROW projection, joined back by key afterwards.

    Computing these against the full 412-column frame makes Spark shuffle and
    buffer every V-column through the window operator, which OOMs the driver on
    a local run and is pure waste on a cluster: the aggregates depend on five
    columns. Project first, window, then join back on the primary key.
    """
    base = Window.partitionBy("uid").orderBy(conf.TIME_COL)
    # rangeBetween, NOT rowsBetween. Both exclude the current row, but a ROW
    # frame breaks ties in arbitrary order, so when one account has two
    # transactions at the identical TransactionDT, one of them counts its
    # simultaneous twin as prior history. A RANGE frame is defined on the
    # ordering VALUE: TransactionDT is integer seconds, so `<= t-1` is exactly
    # `< t`, and tied rows are excluded from each other's history. Real
    # IEEE-CIS has 13 such pairs; the synthetic fixture had none, so only
    # reconciliation check 8 on real data caught this.
    frame = (
        base.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
        if leaky
        else base.rangeBetween(Window.unboundedPreceding, -1)
    )
    amt = F.col("TransactionAmt")

    df = (
        narrow.withColumn("uid_txn_count_prior", F.count(F.lit(1)).over(frame))
        .withColumn("uid_amt_sum_prior", F.sum(amt).over(frame))
        .withColumn("uid_amt_mean_prior", F.avg(amt).over(frame))
        .withColumn("uid_amt_max_prior", F.max(amt).over(frame))
        .withColumn("uid_amt_std_prior", F.stddev(amt).over(frame))
        # lag() shares the tie flaw: on a tie it returns the twin, making
        # seconds_since_prior 0 from a simultaneous event rather than null.
        # max() over the strict frame is the tie-safe equivalent.
        .withColumn(
            "uid_prev_dt",
            F.lag(conf.TIME_COL).over(base) if leaky else F.max(conf.TIME_COL).over(frame),
        )
        .withColumn("uid_seconds_since_prior", F.col(conf.TIME_COL) - F.col("uid_prev_dt"))
        .withColumn(
            "uid_amt_ratio_to_mean",
            amt / F.when(F.col("uid_amt_mean_prior") > 0, F.col("uid_amt_mean_prior")),
        )
        .withColumn(
            "uid_amt_zscore",
            (amt - F.col("uid_amt_mean_prior"))
            / F.when(F.col("uid_amt_std_prior") > 0, F.col("uid_amt_std_prior")),
        )
        .withColumn("uid_is_first_txn", (F.col("uid_txn_count_prior") == 0).cast("int"))
    )

    if leaky:
        df = df.withColumn("uid_prior_fraud_count", F.sum(conf.TARGET).over(frame))
    else:
        lag_w = (
            Window.partitionBy("uid")
            .orderBy(conf.TIME_COL)
            .rangeBetween(Window.unboundedPreceding, -LABEL_LAG_DAYS * SEC_PER_DAY)
        )
        df = df.withColumn(
            "uid_prior_fraud_count", F.coalesce(F.sum(conf.TARGET).over(lag_w), F.lit(0))
        )

    derived = [c for c in df.columns if c.startswith("uid_") and c != "uid_is_weak"]
    return df.select(conf.PK, *[c for c in derived if c != "uid_prev_dt"])


def main() -> None:
    s = build("04_training_set")
    cur = s.read.table(f"{conf.DB}.transactions_curated")

    keep = [
        conf.PK,
        conf.TARGET,
        conf.TIME_COL,
        "txn_date",
        "txn_hour",
        "uid",
        "uid_is_weak",
        "has_identity",
        "TransactionAmt",
        "ProductCD",
        *schema.CARD_COLS,
        *schema.ADDR_COLS,
        *schema.DIST_COLS,
        *schema.EMAIL_COLS,
        *schema.C_COLS,
        *schema.D_COLS,
        *schema.M_COLS,
        *schema.V_COLS,
        "DeviceType",
        "DeviceInfo",
    ]
    keep = [c for c in keep if c in cur.columns]
    cur = cur.select(*keep).withColumn("log_amount", F.log1p("TransactionAmt"))

    narrow = cur.select(conf.PK, "uid", conf.TIME_COL, "TransactionAmt", conf.TARGET)
    narrow.cache()
    for leaky in (False, True):
        feats = _entity_features(narrow, leaky)
        out = cur.join(feats, on=conf.PK, how="inner")
        dest = conf.TRAINING / ("leaky" if leaky else "point_in_time")
        out.write.mode("overwrite").partitionBy("txn_date").parquet(str(dest))
        print(f"  {'LEAKY  ' if leaky else 'PIT    '} -> {dest}  ({out.count():,} rows)")
    narrow.unpersist()

    pit = s.read.parquet(str(conf.TRAINING / "point_in_time"))
    r = pit.agg(
        F.sum("uid_is_first_txn").alias("first"),
        F.sum("uid_prior_fraud_count").alias("pf"),
        F.count(F.lit(1)).alias("n"),
    ).first()
    rep = {
        "rows": int(r["n"]),
        "first_txn_of_uid": int(r["first"]),
        "sum_prior_fraud": int(r["pf"] or 0),
        "label_lag_days": LABEL_LAG_DAYS,
        "feature_columns": len(pit.columns),
    }
    (conf.REPORTS / "training_report.json").write_text(json.dumps(rep, indent=2))
    for k, v in rep.items():
        print(f"  {k:20} {v:,}" if isinstance(v, int) else f"  {k:20} {v}")
    s.stop()


if __name__ == "__main__":
    main()
