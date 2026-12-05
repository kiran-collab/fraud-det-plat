"""IEEE-CIS column groups and schema enforcement.

Kaggle masks the column semantics: V1-V339 are Vesta-engineered features with no
published data dictionary, and card1-card6 are *masked card attributes* (type,
category, issuer, country) -- NOT a cardholder identifier. There is no card id in
this dataset at all, which is the single most consequential fact about it; see
``derive_uid`` in jobs/j02_clean.py for how an account key is reconstructed.
"""

from __future__ import annotations

from pyspark.sql import types as T

C_COLS = [f"C{i}" for i in range(1, 15)]  # counting features
D_COLS = [f"D{i}" for i in range(1, 16)]  # timedelta features (days)
M_COLS = [f"M{i}" for i in range(1, 10)]  # match flags, "T"/"F"
V_COLS = [f"V{i}" for i in range(1, 340)]  # Vesta engineered
CARD_COLS = ["card1", "card2", "card3", "card4", "card5", "card6"]
ADDR_COLS = ["addr1", "addr2"]
DIST_COLS = ["dist1", "dist2"]
EMAIL_COLS = ["P_emaildomain", "R_emaildomain"]

# Nominally string-typed columns; everything else numeric.
_STRING = set(["ProductCD", "card4", "card6", *EMAIL_COLS, *M_COLS])

ID_NUMERIC = [f"id_{i:02d}" for i in range(1, 12)]  # id_01..id_11 are numeric
ID_STRING = [f"id_{i:02d}" for i in range(12, 39)]  # id_12..id_38 are categorical


def transaction_schema(with_label: bool = True) -> T.StructType:
    """Explicit schema. Inferring it costs a full extra pass over 590k rows and,
    worse, lets a column's type change between runs when a chunk happens to hold
    only integers -- which silently breaks downstream joins."""
    # Read as Double, not Long. A single null anywhere in the column makes a
    # CSV writer emit "2987680.0", which a LongType parser rejects -- silently
    # nulling EVERY row under PERMISSIVE mode. The ingest job casts to Long
    # after parsing, which preserves genuine nulls and recovers the rest.
    fields = [T.StructField("TransactionID", T.DoubleType(), True)]
    if with_label:
        fields.append(T.StructField("isFraud", T.IntegerType(), True))
    fields += [
        T.StructField("TransactionDT", T.LongType(), False),
        T.StructField("TransactionAmt", T.DoubleType(), True),
        T.StructField("ProductCD", T.StringType(), True),
    ]
    for c in CARD_COLS + ADDR_COLS + DIST_COLS + EMAIL_COLS + C_COLS + D_COLS + M_COLS + V_COLS:
        fields.append(T.StructField(c, T.StringType() if c in _STRING else T.DoubleType(), True))
    return T.StructType(fields)


def identity_schema() -> T.StructType:
    fields = [T.StructField("TransactionID", T.DoubleType(), True)]
    fields += [T.StructField(c, T.DoubleType(), True) for c in ID_NUMERIC]
    fields += [T.StructField(c, T.StringType(), True) for c in ID_STRING]
    fields += [
        T.StructField("DeviceType", T.StringType(), True),
        T.StructField("DeviceInfo", T.StringType(), True),
    ]
    return T.StructType(fields)


# Columns forming the business key for deduplication. Deliberately EXCLUDES
# TransactionID: that column is unique by construction, so deduplicating on it
# is a no-op that proves nothing. Real duplicates in an auth stream are the same
# card re-presenting the same amount at the same merchant seconds apart.
DEDUP_KEY = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "TransactionAmt",
    "ProductCD",
    "P_emaildomain",
]
