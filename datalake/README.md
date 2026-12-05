# IEEE-CIS transaction data lake

Raw-to-clean PySpark pipeline over the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
dataset (Kaggle, 2019; data supplied by Vesta Corporation), producing
partitioned Hive tables and leakage-free, point-in-time-correct training sets.

Separate from the main `src/fraudplat` platform: that one scores a synthetic
real-time stream, this one is a batch lake over a real public dataset.

## Running it

```bash
source datalake/env.sh                              # JAVA_HOME + PYSPARK_PYTHON
python datalake/run.py --landing /path/to/ieee-cis  # real Kaggle CSVs
python datalake/run.py --fixture --rows 40000       # synthetic stand-in
```

`--landing` must hold `train_transaction.csv` and `train_identity.csv`.
Requires Java 17 (`brew install openjdk@17`) and `pyspark`.

## Layers

| Layer | Contents |
|---|---|
| `raw/` | schema-enforced parquet, byte-faithful to the CSVs, nothing repaired |
| `clean/` | deduplicated and typed; bad rows split to `quarantine/`, not dropped |
| `curated/` | `ieee_cis.transactions_curated`, Hive table partitioned by `txn_date` |
| `training/` | `point_in_time/` and a deliberate `leaky/` twin |
| `reports/` | manifests and `reconciliation.json` |

## Two facts about IEEE-CIS that drive the design

**There is no card identifier.** `card1`–`card6` are masked card *attributes*
(type, category, issuer, country), not an id. Per-account history is impossible
until you manufacture a key. `D1` is "days since this account began", so
`floor(TransactionDT/86400) - D1` is invariant per account; combined with
`card1` and `addr1` it yields a stable pseudo-account. It is derived, it both
splits and merges real accounts, and it is therefore flagged per row via
`uid_is_weak` and never presented as ground truth.

**`TransactionDT` is not a timestamp.** It is a timedelta in seconds from a
reference Kaggle never published. `2017-12-01` is the community-standard
assumption and is used only to make dates human-readable — every load-bearing
computation uses ordering and deltas, so nothing breaks if the convention is
wrong.

## The eight reconciliation checks

| # | Check | What it catches |
|---|---|---|
| 1 | `row_conservation` | raw = clean + quarantine + retries + exact dupes |
| 2 | `pk_uniqueness` | a join that fanned out |
| 3 | `mandatory_fields_populated` | nulls or non-positive amounts surviving into curated |
| 4 | `amount_conservation` | money created or destroyed between layers |
| 5 | `label_conservation` | fraud labels lost to a filter |
| 6 | `partition_integrity` | partitions that don't tile the date span; gaps |
| 7 | `identity_join_cardinality` | the identity LEFT join changing row count |
| 8 | `point_in_time_correctness` | any aggregate seeing its own row or the future |

Check 8 recomputes the prior-transaction aggregate by **self-join**, a different
method than the window function that produced it — verifying a window function
with the same window function proves nothing. Job 05 exits non-zero on any
failure, so it works as a CI gate.

That check earned its keep on the first real run: it failed with 13 rows
disagreeing. `rowsBetween(unboundedPreceding, -1)` excludes the current row but
breaks *ties* in arbitrary order, so where one account has two transactions at
the identical `TransactionDT`, one of them counted its simultaneous twin as
prior history — including one account whose very first transaction claimed a
prior fraud. The fix is `rangeBetween`, which is defined on the ordering value:
`TransactionDT` is integer seconds, so `<= t-1` is exactly `< t` and ties are
excluded symmetrically. 13 rows in 581,965 cannot move a metric, so no amount of
eyeballing AUC would have found it; and had check 8 verified the window with
another window, both would have agreed on the wrong answer. The synthetic
fixture generates unique timestamps per account and never exposed it.

## Why there is a deliberately leaky twin

"Leakage-free" is unfalsifiable until you build the leaky version and measure
the gap. Spark's default window frame **includes the current row**, so the
obvious spelling of "average amount for this account" silently averages in the
transaction being scored. `j04` writes both, `j06` trains both:

```
model                    ROC-AUC    PR-AUC    iters    test n   frauds
point_in_time             0.9361    0.6256      304    87,295    3,008
leaky                     0.9990    0.9741      221    87,295    3,008
leakage inflation        +0.0629   +0.3485
```

Same 581,965 rows, same 408 features, same chronological split — the only
difference is the window frame. `uid_prior_fraud_count` carries most of it: in
the leaky model it dominates with 578,037 gain, ten times the next feature; in
the point-in-time model it falls to 52,352 and sits second behind `V258`.

Note ROC-AUC moves +0.06 while PR-AUC moves +0.35. At 3.4% prevalence ROC-AUC
is the wrong instrument — it would have let this leak through almost unnoticed,
which is why PR-AUC is the metric quoted for an imbalanced problem.

For contrast, the same two models on the synthetic fixture: 0.6066 vs 0.7374,
inflation **+0.1308**. The fixture understated the leak by 2.7x. Had the
pipeline only ever been tested against it, the conclusion would have been that
point-in-time discipline is worth ~13 PR-AUC points. On real data it is worth 35.

`uid_prior_fraud_count` carries a second constraint: knowing an account's past
fraud is legitimate only once the chargeback has arrived, which takes 30–120
days. That feature is lagged by `LABEL_LAG_DAYS = 30`; fraud newer than that is
invisible to it.

## Status

Verified end to end on the **real IEEE-CIS data**: 590,540 transactions and 394
columns, all six jobs, **8/8 reconciliation checks**, 138.6s wall clock on a
14-core laptop with `IEEE_SPARK_MEM=10g`.

| | real IEEE-CIS | synthetic fixture |
|---|---|---|
| raw rows | 590,540 | 41,060 |
| clean rows | 581,965 | 40,000 |
| exact duplicates | 0 | 400 (planted) |
| 60s retry duplicates | 8,575 | 500 (planted) |
| quarantined | 0 | 160 (planted) |
| fraud rows (clean) | 19,781 | 148 |
| distinct derived uids | 217,605 | 3,905 |
| weak uids | 65,629 (11.3%) | 6,578 |
| date partitions | 183 | 183 |
| date range | 2017-12-02 → 2018-06-02 | — |
| identity join fanout | 0 | 0 |

Two of those are worth reading twice. **8,575 retry duplicates and 0 exact
duplicates**: Vesta shipped no byte-identical rows, so a pipeline deduplicating
on `TransactionID` or on full-row equality would have reported zero and looked
like it did something. The 8,575 are genuine same-card/same-amount/same-merchant
re-presentations inside 60 seconds, found only because `DEDUP_KEY` is a business
key that deliberately excludes the primary key. And **0 quarantined**: the
quarantine path is real and proven by the fixture, but on this input it
correctly does nothing — better to report that than imply the checks caught
dirt that was never there.

The fixture remains the CI path: it plants defects the pipeline must find (exact
dupes, retries, null PKs, negative amounts, orphan identity rows), all recovered
exactly, and needs no 700 MB download or Kaggle credentials.

Not done: no model in `src/fraudplat` is trained on this data. `j06` trains
LightGBM twice purely to quantify the leak, and persists nothing to the model
registry — the feature contract in `FEATURE_NAMES` is ~40 behavioral features,
not the 339 anonymized `V` columns, and there is no mapping between them.
