# FLOW

Every command, in order, from data to a trained model to an evaluated one.

There are **two independent tracks**. Pick one; they do not share artifacts.

| Track | Data | Where it lives |
|---|---|---|
| **A — platform** | synthetic stream, generated locally | `src/fraudplat`, `scripts/` |
| **B — lake** | real IEEE-CIS (590,540 rows, Kaggle) | `datalake/` |

---

## Setup (once)

```bash
make venv                 # creates .venv and installs everything
make install-tracking     # adds MLflow (needed for the registry steps)
```

Track B also needs Java 17 and PySpark:

```bash
brew install openjdk@17
.venv/bin/pip install pyspark
```

---

# Track A — synthetic platform

## 1. Data

Nothing to run. `train.py` generates the dataset on first use and caches it to
`artifacts/data/transactions.parquet`. To make it explicitly:

```bash
make table                                        # 300k rows, train/valid/test split, CSV + parquet
.venv/bin/python scripts/export_training_table.py --rows 500000 --days 180
```

## 2. Train

```bash
make train                                        # 250k rows, promotes to 'current'
```

```bash
.venv/bin/python scripts/train.py \
    --rows 250000 \
    --epochs 4 \
    --seed 17 \
    --promote                                     # repoint 'current' at this version
```

Trains all four scorers (LightGBM, Isolation Forest, sequence transformer,
log-odds blend), prints a per-model report, and writes a version to
`artifacts/models/v<timestamp>/`.

Leave `--promote` off to train without changing what the API serves.

## 3. Export

```bash
make export                                       # ONNX + int8 quantization
```

```bash
.venv/bin/python scripts/export_onnx.py --version v20260811-003915
```

Fails on a numerical-parity regression above `1e-4`, not just on a crash.
Output: `artifacts/models/<version>/onnx/`.

## 4. Evaluate

```bash
make governance                                   # fairness, drift, performance pack
make bench                                        # latency against the 50ms budget
make analytics                                    # marts, KPIs, threshold economics
```

```bash
# Exit non-zero on any finding — this is the CI gate
.venv/bin/python scripts/governance_report.py --strict

# Latency, per component and end to end
.venv/bin/python scripts/benchmark_inference.py --iterations 2000

# Threshold economics with your own cost assumptions
.venv/bin/python scripts/build_analytics.py \
    --false-decline-cost 25 \
    --review-cost 4 \
    --max-false-decline-rate 0.001
```

## 5. Register in MLflow

```bash
make mlflow                                       # backfill + parity-check every version
make mlflow-ui                                    # browse at localhost:5000
```

```bash
.venv/bin/python scripts/mlflow_register.py --verify
```

`--verify` loads every registered version back and compares it against the
artifact on disk. Expect `max|Δ| = 0.00e+00`.

## 6. Run it

```bash
make serve                                        # scoring API on :8080
make demo                                         # end-to-end walkthrough, no infra
```

## Everything in one go

```bash
make all                                          # train → export → index → governance → analytics → bi
```

---

# Track B — IEEE-CIS lake

## 1. Data

Download the real dataset (needs a Kaggle account and the competition rules
accepted):

```bash
.venv/bin/kaggle auth login                       # opens a browser; no kaggle.json needed
.venv/bin/kaggle competitions download ieee-fraud-detection -f train_transaction.csv -p ~/Downloads/ieee-cis --unzip
.venv/bin/kaggle competitions download ieee-fraud-detection -f train_identity.csv -p ~/Downloads/ieee-cis --unzip
```

The competition name is **positional** — there is no `-c` flag in the current
CLI. Accept the rules on the competition page first, or the download 403s even
though listing the files works.

No Kaggle account? Use the synthetic stand-in instead:

```bash
source datalake/env.sh
.venv/bin/python datalake/run.py --fixture --rows 40000
```

## 2. Build the lake

```bash
source datalake/env.sh                            # JAVA_HOME + PYSPARK_PYTHON
.venv/bin/python datalake/run.py --landing ~/Downloads/ieee-cis
```

Runs six jobs in order: `j01_ingest` → `j02_clean` → `j03_partition` →
`j04_training_set` → `j05_reconcile` → `j06_train`. Takes ~140s on 590k rows.

Resume partway through:

```bash
.venv/bin/python datalake/run.py --landing ~/Downloads/ieee-cis --from-job j04_training_set
```

More memory for the shuffle-heavy joins:

```bash
IEEE_SPARK_MEM=16g .venv/bin/python datalake/run.py --landing ~/Downloads/ieee-cis
```

## 3. Evaluate the data

`j05_reconcile` runs 8 checks and exits non-zero on any failure, so it works as
a CI gate. Read the result:

```bash
cat datalake/lake/reports/reconciliation.json
```

Check 8 is the important one: it recomputes the point-in-time aggregates by
self-join and fails if any aggregate saw its own row or the future.

## 4. Measure leakage

`j06_train` trains LightGBM twice — once on the point-in-time set, once on the
deliberately leaky twin — and persists nothing. The gap is the point.

```bash
cat datalake/lake/reports/training_metrics.json
```

Expect roughly `0.6256` PR-AUC point-in-time vs `0.9741` leaky — **+0.3485 of
pure leakage**.

## 5. Train and save all four models

Not part of `run.py`; run it directly.

```bash
.venv/bin/python datalake/jobs/j07_train_all.py
```

Saves to `datalake/lake/models/cis-v<timestamp>/` with a manifest. These are
deliberately **not** loadable by the serving path — the feature contract is the
lake schema (408 columns), not the platform's `FEATURE_NAMES` (31).

## 6. Register in MLflow

Same command as Track A; it discovers both tracks' bundles.

```bash
.venv/bin/python scripts/mlflow_register.py --verify
```

---

## Where things land

| Path | Contents |
|---|---|
| `artifacts/data/` | generated synthetic dataset |
| `artifacts/models/<version>/` | Track A model bundle + manifest + `onnx/` |
| `artifacts/models/current` | symlink to the serving version |
| `artifacts/reports/` | training reports, governance pack |
| `artifacts/analytics/` | marts, KPIs, BI extracts |
| `artifacts/mlflow/` | MLflow SQLite store + artifacts |
| `datalake/lake/` | raw → clean → curated → training layers |
| `datalake/lake/reports/` | reconciliation + leakage metrics |
| `datalake/lake/models/cis-<version>/` | Track B model bundle |

All of `artifacts/` and `datalake/lake/` is gitignored.

---

## Checks

```bash
make test                                         # test suite
make lint                                         # ruff check + format check
make fmt                                          # apply fixes
make pipeline                                     # compile the Kubeflow pipeline
make docker                                       # build both images
```
