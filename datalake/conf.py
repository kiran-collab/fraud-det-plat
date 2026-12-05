"""Paths and constants for the IEEE-CIS data lake.

Layout follows a raw -> clean -> curated -> training progression. Each layer is
immutable output of the one before it, so any number can be traced back to the
bytes that produced it.
"""

from __future__ import annotations

import os
from pathlib import Path

LAKE_ROOT = Path(os.environ.get("IEEE_LAKE_ROOT", Path(__file__).resolve().parent / "lake"))

RAW = LAKE_ROOT / "raw"  # as-landed, schema-enforced, no transformation
CLEAN = LAKE_ROOT / "clean"  # deduped + typed; quarantine split out
QUARANT = LAKE_ROOT / "quarantine"  # rows that failed validation, kept not dropped
CURATED = LAKE_ROOT / "curated"  # partitioned Hive tables
TRAINING = LAKE_ROOT / "training"  # point-in-time feature sets
REPORTS = LAKE_ROOT / "reports"  # reconciliation output
WAREHOUSE = LAKE_ROOT / "warehouse"  # Hive metastore warehouse dir
DB = "ieee_cis"

# TransactionDT is a timedelta in SECONDS from an undisclosed reference datetime
# -- Kaggle never published it. 2017-12-01 is the community-standard assumption,
# derived from matching the day-of-week distribution of holiday spending spikes.
# It is a CONVENTION, not a fact: every downstream date is therefore relative,
# and only ordering and deltas are load-bearing. Nothing here depends on the
# absolute calendar being right.
DT_REFERENCE = "2017-12-01"

# Rows whose business key repeats inside this window are treated as retries of
# one authorization rather than distinct transactions.
DEDUP_WINDOW_SECONDS = 60

TARGET = "isFraud"
PK = "TransactionID"
TIME_COL = "TransactionDT"
