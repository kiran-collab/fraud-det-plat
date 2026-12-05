"""01 - RAW landing. CSV -> schema-enforced parquet. No transformation.

The raw layer is a faithful, queryable copy of what arrived. Nothing is fixed,
dropped or renamed here: if a row is broken it stays broken, because the value
of this layer is that every later number can be traced back to it. The manifest
written alongside is what the reconciliation job balances against.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyspark.sql import functions as F

import conf
import schema
from spark_session import build


def main(landing: Path) -> None:
    s = build("01_ingest")
    out = {}
    for name, sch, has_label in (
        ("transaction", schema.transaction_schema(True), True),
        ("identity", schema.identity_schema(), False),
    ):
        src = landing / f"train_{name}.csv"
        if not src.exists():
            print(f"  skip {name}: {src} not found")
            continue
        df = s.read.option("header", True).option("mode", "PERMISSIVE").schema(sch).csv(str(src))
        # Narrow the tolerant Double back to the integer identity it really is.
        # Nulls survive as nulls and are quarantined downstream, not here.
        df = df.withColumn("TransactionID", F.col("TransactionID").cast("long"))
        dest = conf.RAW / name
        df.write.mode("overwrite").parquet(str(dest))
        back = s.read.parquet(str(dest))
        agg = {"rows": back.count()}
        if has_label:
            r = back.agg(
                F.sum("TransactionAmt").alias("amt"),
                F.sum(conf.TARGET).alias("fraud"),
                F.min(conf.TIME_COL).alias("dt_min"),
                F.max(conf.TIME_COL).alias("dt_max"),
            ).first()
            agg |= {
                "amount_sum": float(r["amt"] or 0),
                "fraud_rows": int(r["fraud"] or 0),
                "dt_min": int(r["dt_min"]),
                "dt_max": int(r["dt_max"]),
            }
        out[name] = agg
        print(f"  {name:12} {agg['rows']:>9,} rows -> {dest}")
    conf.REPORTS.mkdir(parents=True, exist_ok=True)
    (conf.REPORTS / "raw_manifest.json").write_text(json.dumps(out, indent=2))
    print(f"  manifest -> {conf.REPORTS / 'raw_manifest.json'}")
    s.stop()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else conf.LAKE_ROOT / "landing")
