#!/usr/bin/env python
"""Run the whole lake pipeline.

    source datalake/env.sh
    python datalake/run.py --landing /path/to/ieee-cis     # real Kaggle CSVs
    python datalake/run.py --fixture                       # synthetic stand-in

``--landing`` must contain train_transaction.csv and train_identity.csv.
Any job failing stops the run; job 05 exits non-zero if a check fails, so this
doubles as a gate you can put in CI.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [
    "j01_ingest",
    "j02_clean",
    "j03_partition",
    "j04_training_set",
    "j05_reconcile",
    "j06_train",
]

p = argparse.ArgumentParser()
p.add_argument("--landing", type=Path, default=None)
p.add_argument("--fixture", action="store_true", help="generate a synthetic stand-in first")
p.add_argument("--rows", type=int, default=40_000, help="fixture size")
p.add_argument("--from-job", default=None, help="resume at this job, e.g. j04_training_set")
a = p.parse_args()

landing = a.landing or (HERE / "lake" / "landing")
if a.fixture:
    subprocess.run(
        [
            sys.executable,
            str(HERE / "make_fixture.py"),
            "--rows",
            str(a.rows),
            "--out",
            str(landing),
        ],
        check=True,
    )

jobs = JOBS[JOBS.index(a.from_job) :] if a.from_job else JOBS
t0 = time.time()
for j in jobs:
    print(f"\n{'=' * 72}\n{j}\n{'=' * 72}")
    cmd = [sys.executable, "-u", str(HERE / "jobs" / f"{j}.py")]
    if j == "j01_ingest":
        cmd.append(str(landing))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"\n{j} FAILED (exit {r.returncode}) - stopping")
        sys.exit(r.returncode)
print(f"\n{'=' * 72}\npipeline complete in {time.time() - t0:.1f}s")
