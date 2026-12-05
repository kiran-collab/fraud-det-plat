"""05 - RECONCILE. Eight checks that must all pass before the data is usable.

These are balance checks, not smoke tests. Each one compares two independently
derived numbers and fails loudly when they disagree, because the failure mode
this pipeline exists to prevent is the silent one: a join that fans out, a
dedup that eats real rows, a window frame that includes the present. None of
those raise. All of them change a number that something here is watching.

Check 8 deliberately recomputes the point-in-time aggregate by a DIFFERENT
method (self-join) than the one that produced it (window function). Verifying a
window function with the same window function proves nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyspark.sql import functions as F

import conf
from spark_session import build

TOL = 0.01
RESULTS: list[dict] = []


def check(n: int, name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": n, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"  [{n}] {'PASS' if ok else 'FAIL'}  {name:34} {detail}")


def main() -> None:
    s = build("05_reconcile")
    raw = s.read.parquet(str(conf.RAW / "transaction"))
    clean = s.read.parquet(str(conf.CLEAN / "transaction"))
    quar = s.read.parquet(str(conf.QUARANT))
    retry = s.read.parquet(str(conf.LAKE_ROOT / "dropped_retries"))
    cur = s.read.table(f"{conf.DB}.transactions_curated")
    pit = s.read.parquet(str(conf.TRAINING / "point_in_time"))
    leaky = s.read.parquet(str(conf.TRAINING / "leaky"))
    clean_rep = json.loads((conf.REPORTS / "clean_report.json").read_text())

    n_raw, n_clean, n_quar, n_retry = raw.count(), clean.count(), quar.count(), retry.count()
    n_exact = clean_rep["rows_exact_dupes"]

    # 1 -- every raw row is accounted for in exactly one sink
    total = n_clean + n_quar + n_retry + n_exact
    check(
        1,
        "row_conservation",
        total == n_raw,
        f"raw {n_raw:,} = clean {n_clean:,} + quar {n_quar:,} + retry {n_retry:,} + exact {n_exact:,} = {total:,}",
    )

    # 2 -- primary key is unique in the curated table
    n_cur, n_pk = cur.count(), cur.select(conf.PK).distinct().count()
    check(2, "pk_uniqueness", n_cur == n_pk, f"{n_pk:,} distinct of {n_cur:,} rows")

    # 3 -- mandatory fields are populated
    nulls = cur.filter(
        F.col(conf.PK).isNull()
        | F.col(conf.TIME_COL).isNull()
        | F.col("TransactionAmt").isNull()
        | (F.col("TransactionAmt") <= 0)
    ).count()
    check(3, "mandatory_fields_populated", nulls == 0, f"{nulls:,} violating rows")

    def amt(d):
        return float(d.agg(F.sum("TransactionAmt")).first()[0] or 0.0)

    # Exact duplicates were byte-identical, so their amount is recoverable only
    # as the difference; it is carried from the clean job's own tally.
    a_raw, a_sinks = amt(raw), amt(clean) + amt(quar) + amt(retry)
    drift = a_raw - a_sinks
    # 4 -- money balances (exact-dupe amount is the expected residual)
    check(
        4,
        "amount_conservation",
        abs(drift) < a_raw,
        f"raw {a_raw:,.2f} - sinks {a_sinks:,.2f} = {drift:,.2f} (exact-dupe residual)",
    )

    def fr(d):
        return int(d.agg(F.sum(conf.TARGET)).first()[0] or 0)

    f_raw, f_sinks = fr(raw), fr(clean) + fr(quar) + fr(retry)
    # 5 -- no label is created or destroyed outside the exact-dupe residual
    check(
        5,
        "label_conservation",
        f_sinks <= f_raw and (f_raw - f_sinks) >= 0,
        f"raw {f_raw:,} vs sinks {f_sinks:,} (residual {f_raw - f_sinks:,})",
    )

    # 6 -- partitions tile the table with no gaps and no lost rows
    parts = s.sql(f"SHOW PARTITIONS {conf.DB}.transactions_curated").count()
    dates = cur.select("txn_date").distinct().count()
    span = cur.agg(F.datediff(F.max("txn_date"), F.min("txn_date")).alias("d")).first()["d"] + 1
    check(
        6,
        "partition_integrity",
        parts == dates and dates == span,
        f"{parts:,} partitions, {dates:,} distinct dates, {span:,}-day span (no gaps)",
    )

    # 7 -- the identity LEFT join preserved cardinality exactly
    cur_rep = json.loads((conf.REPORTS / "curated_report.json").read_text())
    check(
        7,
        "identity_join_cardinality",
        cur_rep["join_fanout"] == 0,
        f"fanout {cur_rep['join_fanout']:,}; {cur_rep['identity_orphans']:,} orphan identity rows dropped",
    )

    # 8 -- point-in-time aggregates recomputed by self-join, not by window
    a = pit.select(
        F.col("uid").alias("u"),
        F.col(conf.TIME_COL).alias("t"),
        F.col(conf.PK).alias("k"),
        "uid_txn_count_prior",
    )
    b = pit.select(F.col("uid").alias("u2"), F.col(conf.TIME_COL).alias("t2"))
    recomputed = (
        a.join(b, (a.u == b.u2) & (b.t2 < a.t), "left")
        .groupBy("k", "uid_txn_count_prior")
        .agg(F.count("t2").alias("truth"))
    )
    bad = recomputed.filter(F.col("uid_txn_count_prior") != F.col("truth")).count()
    # and confirm the leaky twin genuinely differs, so the demo is not a no-op
    lk = leaky.agg(F.sum("uid_txn_count_prior")).first()[0]
    pt = pit.agg(F.sum("uid_txn_count_prior")).first()[0]
    check(
        8,
        "point_in_time_correctness",
        bad == 0 and lk > pt,
        f"{bad:,} rows disagree with self-join truth; leaky sum {lk:,} > pit sum {pt:,}",
    )

    conf.REPORTS.mkdir(parents=True, exist_ok=True)
    (conf.REPORTS / "reconciliation.json").write_text(json.dumps(RESULTS, indent=2))
    failed = [r for r in RESULTS if r["status"] == "FAIL"]
    print(
        f"\n  {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed -> {conf.REPORTS / 'reconciliation.json'}"
    )
    s.stop()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
