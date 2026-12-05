"""03 - CURATED. Join identity, derive the date, write partitioned Hive tables.

Partitioning is by ``txn_date``, which is the only partition key that makes the
point-in-time query cheap: every training-set build filters "everything strictly
before T", and a date partition turns that from a full scan into partition
pruning. Partitioning by card or product instead would optimise a query nobody
runs and skew badly (ProductCD 'W' is ~74% of rows).

The identity join is a LEFT join and must stay one: only ~24% of transactions
carry identity data, and an inner join would silently discard three quarters of
the dataset -- including most of the fraud.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyspark.sql import functions as F

import conf
from spark_session import build


def main() -> None:
    s = build("03_partition")
    tx = s.read.parquet(str(conf.CLEAN / "transaction"))
    n_before = tx.count()

    ident = s.read.parquet(str(conf.RAW / "identity"))
    # Orphan identity rows reference transactions that do not exist. Dropping
    # them here (rather than letting the join quietly ignore them) is what makes
    # reconciliation check 7 able to report a number instead of a shrug.
    ident_dedup = ident.dropDuplicates(["TransactionID"]).filter(F.col("TransactionID").isNotNull())
    n_ident = ident_dedup.count()
    orphans = ident_dedup.join(tx.select(conf.PK), on=conf.PK, how="left_anti").count()

    ts = F.to_timestamp(F.lit(conf.DT_REFERENCE)) + F.expr(
        f"make_interval(0,0,0,0,0,0,{conf.TIME_COL})"
    )
    out = (
        tx.join(ident_dedup, on=conf.PK, how="left")
        .withColumn("txn_ts", ts)
        .withColumn("txn_date", F.to_date("txn_ts"))
        .withColumn("txn_hour", F.hour("txn_ts"))
        .withColumn("has_identity", F.col("DeviceType").isNotNull().cast("int"))
    )
    n_after = out.count()

    s.sql(f"CREATE DATABASE IF NOT EXISTS {conf.DB}")
    s.sql(f"DROP TABLE IF EXISTS {conf.DB}.transactions_curated")
    (
        out.write.mode("overwrite")
        .partitionBy("txn_date")
        .format("parquet")
        .option("path", str(conf.CURATED / "transactions_curated"))
        .saveAsTable(f"{conf.DB}.transactions_curated")
    )

    parts = s.sql(f"SHOW PARTITIONS {conf.DB}.transactions_curated").count()
    rep = {
        "rows_in": n_before,
        "rows_out": n_after,
        "join_fanout": n_after - n_before,
        "identity_rows": n_ident,
        "identity_orphans": orphans,
        "partitions": parts,
        "date_min": str(out.agg(F.min("txn_date")).first()[0]),
        "date_max": str(out.agg(F.max("txn_date")).first()[0]),
    }
    (conf.REPORTS / "curated_report.json").write_text(json.dumps(rep, indent=2))
    for k, v in rep.items():
        print(f"  {k:20} {v:,}" if isinstance(v, int) else f"  {k:20} {v}")
    print(f"\n  Hive table: {conf.DB}.transactions_curated ({parts} date partitions)")
    s.stop()


if __name__ == "__main__":
    main()
