"""Generate IEEE-CIS-SHAPED CSVs for pipeline validation.

This is a TEST FIXTURE, not training data. It exists so every job can be
executed and asserted against before the real 1.2 GB Kaggle download arrives,
and so the reconciliation checks have known-bad rows to catch. It deliberately
plants defects the pipeline must find: exact duplicates, near-duplicate retries,
null primary keys, negative amounts, and identity rows that orphan.

    python make_fixture.py --rows 40000 --out lake/landing
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from schema import C_COLS, D_COLS, ID_NUMERIC, ID_STRING, M_COLS, V_COLS

P = argparse.ArgumentParser()
P.add_argument("--rows", type=int, default=40_000)
P.add_argument("--out", type=Path, default=Path("lake/landing"))
P.add_argument("--seed", type=int, default=17)
a = P.parse_args()
rng = np.random.default_rng(a.seed)
n = a.rows

n_accounts = max(50, n // 25)
acct = rng.integers(0, n_accounts, n)
# Each synthetic account gets a stable card1/addr1 and a start-day, exactly the
# structure the real UID derivation keys on (card1 + addr1 + (day - D1)).
acct_card1 = rng.integers(1000, 19000, n_accounts)
acct_addr1 = rng.choice([np.nan, *range(100, 540)], n_accounts, p=[0.11, *([0.89 / 440] * 440)])
acct_start = rng.integers(0, 120, n_accounts)

day = np.sort(rng.integers(0, 182, n))
dt = day * 86400 + rng.integers(0, 86400, n)
order = np.argsort(dt)
dt = dt[order]
acct = acct[order]
day = dt // 86400

df = pd.DataFrame(
    {
        "TransactionID": np.arange(2_987_000, 2_987_000 + n, dtype=np.int64),
        "TransactionDT": dt.astype(np.int64),
        "TransactionAmt": np.round(np.exp(rng.normal(4.0, 1.0, n)), 3),
        "ProductCD": rng.choice(list("WCHRS"), n, p=[0.74, 0.12, 0.06, 0.05, 0.03]),
        "card1": acct_card1[acct],
        "card2": rng.choice([np.nan, *range(100, 600)], n),
        "card3": rng.choice([150.0, 185.0, np.nan], n, p=[0.88, 0.10, 0.02]),
        "card4": rng.choice(
            ["visa", "mastercard", "american express", "discover", None],
            n,
            p=[0.65, 0.31, 0.02, 0.015, 0.005],
        ),
        "card5": rng.choice([226.0, 224.0, 166.0, np.nan], n, p=[0.5, 0.3, 0.18, 0.02]),
        "card6": rng.choice(["debit", "credit", None], n, p=[0.74, 0.25, 0.01]),
        "addr1": acct_addr1[acct],
        "addr2": rng.choice([87.0, 60.0, np.nan], n, p=[0.86, 0.05, 0.09]),
        "dist1": rng.choice([np.nan, *range(0, 500)], n),
        "dist2": rng.choice([np.nan] * 20 + list(range(0, 100)), n),
        "P_emaildomain": rng.choice(
            ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", None],
            n,
            p=[0.42, 0.22, 0.13, 0.18, 0.05],
        ),
        "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n, p=[0.2, 0.1, 0.7]),
    }
)
# D1 = days since the account's FIRST transaction, so it is non-negative by
# construction and (day - D1) is exactly invariant per account -- which is the
# property the real UID derivation relies on. Deriving it from a random start
# day and clipping at 0 instead (the obvious shortcut) breaks the invariant for
# every transaction before that day and shatters one account into hundreds.
first_day = pd.Series(day).groupby(acct).transform("min").to_numpy()
df["D1"] = (day - first_day).astype(float)
# ~6% of real D1 values are null; the pipeline must flag these as weak keys.
df.loc[rng.random(n) < 0.06, "D1"] = np.nan
for c in D_COLS[1:]:
    df[c] = np.where(rng.random(n) < 0.45, np.nan, rng.integers(0, 640, n).astype(float))
for c in C_COLS:
    df[c] = rng.integers(0, 60, n).astype(float)
for c in M_COLS:
    df[c] = rng.choice(["T", "F", None], n, p=[0.45, 0.35, 0.20])
for c in V_COLS:
    df[c] = np.where(rng.random(n) < 0.50, np.nan, np.round(rng.normal(0, 1, n), 4))

# --- label: episodic fraud concentrated on compromised accounts -------------
df["isFraud"] = 0
bad = rng.choice(n_accounts, max(2, n_accounts // 18), replace=False)
hit = np.isin(acct, bad) & (rng.random(n) < 0.42)
df.loc[hit, "isFraud"] = 1
df.loc[hit, "TransactionAmt"] = np.round(
    df.loc[hit, "TransactionAmt"] * rng.uniform(1.6, 5.0, hit.sum()), 3
)

# --- planted defects the pipeline MUST catch --------------------------------
exact = df.sample(max(1, n // 100), random_state=1)  # 1% exact dupes
retry = df.sample(max(1, n // 80), random_state=2).copy()  # ~1.2% retries
retry["TransactionID"] = np.arange(9_900_000, 9_900_000 + len(retry))
retry["TransactionDT"] = retry["TransactionDT"] + rng.integers(1, 55, len(retry))
bad_pk = df.sample(max(1, n // 500), random_state=3).copy()
bad_pk["TransactionID"] = np.nan  # null PK
bad_amt = df.sample(max(1, n // 500), random_state=4).copy()
bad_amt["TransactionID"] = np.arange(9_800_000, 9_800_000 + len(bad_amt))
bad_amt["TransactionAmt"] = -abs(bad_amt["TransactionAmt"])  # negative amount

out = pd.concat([df, exact, retry, bad_pk, bad_amt], ignore_index=True)
out = out.sample(frac=1.0, random_state=5).reset_index(drop=True)  # land unsorted

cols = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    *C_COLS,
    *D_COLS,
    *M_COLS,
    *V_COLS,
]
out = out[cols]

a.out.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out / "train_transaction.csv", index=False)

# identity: ~24% coverage, plus orphan ids referencing no transaction
ident_ids = out["TransactionID"].dropna().sample(frac=0.24, random_state=6).astype(np.int64)
m = len(ident_ids)
idf = pd.DataFrame({"TransactionID": ident_ids.to_numpy()})
for c in ID_NUMERIC:
    idf[c] = np.where(rng.random(m) < 0.35, np.nan, rng.integers(0, 500, m).astype(float))
for c in ID_STRING:
    idf[c] = rng.choice(["Found", "NotFound", "T", "F", None], m)
idf["DeviceType"] = rng.choice(["desktop", "mobile", None], m, p=[0.55, 0.42, 0.03])
idf["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "MacOS", "Trident/7.0", None], m)
orph = idf.head(max(1, m // 200)).copy()
orph["TransactionID"] = np.arange(7_000_000, 7_000_000 + len(orph))
pd.concat([idf, orph], ignore_index=True).to_csv(a.out / "train_identity.csv", index=False)

print(f"landed {len(out):,} transaction rows -> {a.out / 'train_transaction.csv'}")
print(f"       {len(idf) + len(orph):,} identity rows -> {a.out / 'train_identity.csv'}")
print(
    f"planted: {len(exact):,} exact dupes, {len(retry):,} retries, "
    f"{len(bad_pk):,} null PK, {len(bad_amt):,} negative amounts, {len(orph):,} orphan identity"
)
print(f"fraud rate {out['isFraud'].mean():.3%}  accounts {n_accounts:,}")
