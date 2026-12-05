"""02 - CLEAN. Derive the account key, quarantine bad rows, deduplicate.

Two things here are the substance of the whole pipeline.

**The account key.** IEEE-CIS has no cardholder identifier. card1-card6 are
masked card *attributes*, not an id, so per-entity history is impossible until
you manufacture a key. D1 is "days since this account began", so for a given
account ``floor(TransactionDT/86400) - D1`` is invariant across its lifetime.
Combining that with card1 and addr1 yields a stable pseudo-account. It is a
DERIVED key and will both split one real account (if addr1 changes) and merge
two (if a card1/addr1/start-day triple collides) -- which is why it is named
uid, kept as a column, and never presented as ground truth.

**Deduplication.** Deduplicating on TransactionID would be theatre: it is unique
by construction, so the job would always report zero. Real duplication in an
authorization stream is the same card re-presenting the same amount at the same
merchant seconds apart. So two classes are removed: byte-identical rows, and
business-key repeats inside a 60s window. Both counts are retained for
reconciliation -- nothing is silently dropped.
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


def derive_uid(df):
    day = (F.col(conf.TIME_COL) / F.lit(86400)).cast("long")
    start_day = day - F.coalesce(F.col("D1"), F.lit(0.0)).cast("long")
    return df.withColumn(
        "uid",
        F.concat_ws(
            "_",
            F.coalesce(F.col("card1").cast("long"), F.lit(-1)),
            F.coalesce(F.col("addr1").cast("long"), F.lit(-1)),
            start_day,
        ),
    ).withColumn(
        "uid_is_weak",
        (F.col("card1").isNull() | F.col("addr1").isNull() | F.col("D1").isNull()).cast("int"),
    )


def main() -> None:
    s = build("02_clean")
    raw = s.read.parquet(str(conf.RAW / "transaction"))
    n_raw = raw.count()

    # --- quarantine: keep, never drop -------------------------------------
    bad = (
        F.col(conf.PK).isNull()
        | F.col(conf.TIME_COL).isNull()
        | F.col("TransactionAmt").isNull()
        | (F.col("TransactionAmt") <= 0)
    )
    quar = raw.filter(bad).withColumn(
        "quarantine_reason",
        F.when(F.col(conf.PK).isNull(), "null_primary_key")
        .when(F.col(conf.TIME_COL).isNull(), "null_event_time")
        .when(F.col("TransactionAmt").isNull(), "null_amount")
        .otherwise("non_positive_amount"),
    )
    quar.write.mode("overwrite").parquet(str(conf.QUARANT))
    n_quar = quar.count()
    ok = raw.filter(~bad)

    # --- exact duplicates (byte-identical rows) ---------------------------
    deduped_exact = ok.dropDuplicates()
    n_exact = ok.count() - deduped_exact.count()

    # --- business-key retries inside the window ---------------------------
    df = derive_uid(deduped_exact)
    w = Window.partitionBy(*schema.DEDUP_KEY).orderBy(conf.TIME_COL)
    flagged = df.withColumn("_prev", F.lag(conf.TIME_COL).over(w)).withColumn(
        "_is_retry",
        # A null card1 makes the business key too weak to assert identity, so
        # those rows are never deduplicated -- a false merge destroys a real
        # transaction, which is strictly worse than keeping a duplicate.
        (
            F.col("_prev").isNotNull()
            & F.col("card1").isNotNull()
            & ((F.col(conf.TIME_COL) - F.col("_prev")) <= conf.DEDUP_WINDOW_SECONDS)
        ).cast("int"),
    )
    retries = flagged.filter(F.col("_is_retry") == 1).drop("_prev", "_is_retry")
    clean = flagged.filter(F.col("_is_retry") == 0).drop("_prev", "_is_retry")
    retries.write.mode("overwrite").parquet(str(conf.LAKE_ROOT / "dropped_retries"))
    n_retry = retries.count()

    clean.write.mode("overwrite").parquet(str(conf.CLEAN / "transaction"))
    n_clean = clean.count()

    back = s.read.parquet(str(conf.CLEAN / "transaction"))
    r = back.agg(
        F.sum("TransactionAmt").alias("amt"),
        F.sum(conf.TARGET).alias("fraud"),
        F.countDistinct("uid").alias("uids"),
        F.sum("uid_is_weak").alias("weak"),
    ).first()
    rep = {
        "rows_raw": n_raw,
        "rows_quarantined": n_quar,
        "rows_exact_dupes": n_exact,
        "rows_retry_dupes": n_retry,
        "rows_clean": n_clean,
        "amount_sum_clean": float(r["amt"] or 0),
        "fraud_rows_clean": int(r["fraud"] or 0),
        "distinct_uid": int(r["uids"] or 0),
        "rows_weak_uid": int(r["weak"] or 0),
        "dedup_window_seconds": conf.DEDUP_WINDOW_SECONDS,
    }
    (conf.REPORTS / "clean_report.json").write_text(json.dumps(rep, indent=2))
    for k, v in rep.items():
        print(f"  {k:24} {v:,}" if isinstance(v, int) else f"  {k:24} {v}")
    s.stop()


if __name__ == "__main__":
    main()
