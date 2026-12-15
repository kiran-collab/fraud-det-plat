"""07 - Train all four scorers on the IEEE-CIS point-in-time set, and save them.

``j06`` trains LightGBM twice to *measure* leakage and deliberately persists
nothing. This job is the other thing: it fits the full stack - supervised,
isolation forest, sequence transformer and the log-odds blend - on the real
590k-row dataset and writes every artifact to disk.

Three things differ from the platform's own trainer, and all three are forced
by the data rather than chosen:

**The entity key is derived.** IEEE-CIS has no card identifier, so the sequence
model groups by ``uid`` (see ``j02_clean.derive_uid``). 11.3% of rows carry a
weak key; they are kept, because dropping them would silently bias the
sequences toward accounts with complete attributes.

**The feature spaces differ per model, on purpose.** LightGBM gets everything,
including the 339 anonymised ``V`` columns, because gradient boosting is the
only one of the three that can exploit them. The anomaly detectors get the
behavioural subset: a reconstruction target built from columns nobody can
interpret is a number without a meaning, and an isolation forest over 400
mostly-sparse columns isolates on noise.

**The sequence targets are chosen, not inherited.** The platform predicts 15
named "choice" features. Here the only interpretable choice-like columns are
amount, hour and distance, so the target set is derived at runtime from those
candidates, filtered by null rate - a target that is 90% imputed is a constant,
and a constant contributes zero reconstruction error while still diluting the
mean.

Nothing here is promoted into ``artifacts/models``. The feature contract does
not match ``FEATURE_NAMES``, so the serving path would refuse to load it - and
should.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import conf  # noqa: E402
from fraudplat.models_impl_code.ensemble import EnsembleScorer  # noqa: E402
from fraudplat.models_impl_code.iforest import IsolationForestScorer  # noqa: E402
from fraudplat.models_impl_code.transformer import SequenceAnomalyModel  # noqa: E402

DROP = {conf.PK, conf.TARGET, "uid", "txn_date"}

# Behavioural columns: derived account history plus the raw transaction facts.
# Everything here has a meaning someone can state out loud.
BEHAVIOURAL = [
    "uid_txn_count_prior",
    "uid_amt_sum_prior",
    "uid_amt_mean_prior",
    "uid_amt_max_prior",
    "uid_amt_std_prior",
    "uid_seconds_since_prior",
    "uid_amt_ratio_to_mean",
    "uid_amt_zscore",
    "uid_is_first_txn",
    "uid_prior_fraud_count",
    "uid_is_weak",
    "has_identity",
    "TransactionAmt",
    "log_amount",
    "txn_hour",
    "dist1",
    "dist2",
    "C1",
    "C2",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",
]

# Candidates for what the transformer reconstructs. Deliberately excludes every
# uid_* aggregate: those ARE the input window summarised, so predicting them is
# arithmetic rather than behaviour, and the error stops discriminating.
SEQ_TARGET_CANDIDATES = ["log_amount", "txn_hour", "dist1", "dist2"]
MAX_TARGET_NULL_RATE = 0.40

SEED = 17
EPOCHS = 4
BATCH = 1024


def log(msg: str) -> None:
    print(f"  {msg}", flush=True)


def split_idx(n: int, train: float = 0.70, valid: float = 0.15):
    a, b = int(n * train), int(n * (train + valid))
    return slice(0, a), slice(a, b), slice(b, n)


def numeric_matrix(df: pd.DataFrame, cols: list[str], medians: pd.Series | None):
    """Impute and sanitise. Medians are fitted on train and reused, never
    recomputed per split - that would leak the test distribution."""
    x = df[cols].astype("float64")
    x = x.replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = x.median()
    medians = medians.fillna(0.0)
    return x.fillna(medians).to_numpy(), medians


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def main() -> None:
    t0 = time.time()
    out_root = conf.LAKE_ROOT / "models"
    version = datetime.now(UTC).strftime("cis-v%Y%m%d-%H%M%S")
    dest = out_root / version
    dest.mkdir(parents=True, exist_ok=True)

    log(f"loading {conf.TRAINING / 'point_in_time'}")
    df = pd.read_parquet(conf.TRAINING / "point_in_time").sort_values(
        conf.TIME_COL, ignore_index=True
    )
    y_all = df[conf.TARGET].astype(int).to_numpy()
    tr, va, te = split_idx(len(df))
    log(
        f"{len(df):,} rows | train {tr.stop:,} valid {va.stop - va.start:,} test {te.stop - te.start:,}"
    )

    # ---------------------------------------------------------------- 1. LightGBM
    import lightgbm as lgb

    x_all = df.drop(columns=[c for c in DROP if c in df.columns])
    for c in x_all.columns:
        if x_all[c].dtype == object or str(x_all[c].dtype) == "category":
            x_all[c] = x_all[c].astype("category")
    log(f"[1/4] LightGBM on {x_all.shape[1]} features")
    booster = lgb.train(
        dict(
            objective="binary",
            learning_rate=0.05,
            num_leaves=64,
            min_data_in_leaf=50,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            verbose=-1,
            seed=SEED,
        ),
        lgb.Dataset(x_all[tr], y_all[tr]),
        num_boost_round=600,
        valid_sets=[lgb.Dataset(x_all[va], y_all[va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_sup = {k: booster.predict(x_all[s]) for k, s in (("va", va), ("te", te))}
    log(f"      stopped at iteration {booster.best_iteration}")

    # ------------------------------------------------- 2/3. shared numeric matrix
    cols = [c for c in BEHAVIOURAL if c in df.columns]
    x_num_tr, medians = numeric_matrix(df.iloc[tr], cols, None)
    x_num_va, _ = numeric_matrix(df.iloc[va], cols, medians)
    x_num_te, _ = numeric_matrix(df.iloc[te], cols, medians)

    # ---------------------------------------------------------- 2. Isolation Forest
    log(f"[2/4] Isolation Forest on {len(cols)} behavioural features (legit rows only)")
    iforest = IsolationForestScorer().fit(x_num_tr, y_all[tr], seed=SEED)
    s_if = {"va": iforest.score(x_num_va), "te": iforest.score(x_num_te)}

    # -------------------------------------------------------------- 3. Transformer
    null_rate = df.iloc[tr][SEQ_TARGET_CANDIDATES].isna().mean()
    targets = [c for c in SEQ_TARGET_CANDIDATES if null_rate[c] <= MAX_TARGET_NULL_RATE]
    if len(targets) < 2:
        targets = ["log_amount", "txn_hour"]
    target_idx = np.array([cols.index(c) for c in targets], dtype=np.int64)
    log(
        f"[3/4] Transformer, reconstructing {targets} (dropped: "
        f"{[c for c in SEQ_TARGET_CANDIDATES if c not in targets]})"
    )

    uid_all = df["uid"].to_numpy()
    sequence = SequenceAnomalyModel(epochs=EPOCHS, batch_size=BATCH, target_idx=target_idx)
    sequence.fit(x_num_tr, uid_all[tr], y_all[tr], seed=SEED)
    s_seq = {
        "va": sequence.score(x_num_va, uid_all[va]),
        "te": sequence.score(x_num_te, uid_all[te]),
    }

    # ------------------------------------------------------------------ 4. Blend
    log("[4/4] calibrating the ensemble on the validation split")
    ensemble = EnsembleScorer()
    ensemble.fit(p_sup["va"], y_all[va], s_if["va"], s_seq["va"])
    blended = ensemble.blend(p_sup["te"], s_if["te"], s_seq["te"])

    y_te = y_all[te]
    metrics = {
        "supervised_only": evaluate(y_te, ensemble.calibrate(p_sup["te"])),
        "iforest_only": evaluate(y_te, s_if["te"]),
        "sequence_only": evaluate(y_te, s_seq["te"]),
        "ensemble": evaluate(y_te, blended),
    }

    # ----------------------------------------------------------------- persist
    booster.save_model(str(dest / "supervised.lgb"))
    iforest.save(dest / "iforest.joblib")
    sequence.save(dest / "sequence.pt")
    ensemble.save(dest / "calibrator.joblib")
    (dest / "medians.json").write_text(json.dumps({c: float(v) for c, v in medians.items()}))

    manifest = {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": "IEEE-CIS (Kaggle/Vesta) via datalake point_in_time",
        "rows_total": int(len(df)),
        "rows_train": int(tr.stop),
        "rows_valid": int(va.stop - va.start),
        "rows_test": int(te.stop - te.start),
        "test_frauds": int(y_te.sum()),
        "prevalence_test": float(y_te.mean()),
        "supervised_features": int(x_all.shape[1]),
        "behavioural_features": cols,
        "sequence_targets": targets,
        "best_iteration": int(booster.best_iteration),
        "seed": SEED,
        "ensemble_weights": {
            "iforest_logit_weight": ensemble.weights.iforest_logit_weight,
            "sequence_logit_weight": ensemble.weights.sequence_logit_weight,
            "ref_iforest": ensemble.ref_iforest,
            "ref_sequence": ensemble.ref_sequence,
        },
        "metrics": metrics,
        "note": (
            "NOT loadable by fraudplat.models_impl_code.registry: the feature contract is the "
            "IEEE-CIS lake schema, not FEATURE_NAMES. Kept separate deliberately."
        ),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n{'model':22} {'ROC-AUC':>9} {'PR-AUC':>9}")
    print("-" * 42)
    for name in ("supervised_only", "iforest_only", "sequence_only", "ensemble"):
        m = metrics[name]
        print(f"{name:22} {m['roc_auc']:9.4f} {m['pr_auc']:9.4f}")
    print(f"\nprevalence in test window: {y_te.mean():.3%} (PR-AUC floor)")
    print(f"saved -> {dest}")
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
