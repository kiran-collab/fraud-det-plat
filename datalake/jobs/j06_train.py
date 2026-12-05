"""06 - TRAIN. LightGBM on the point-in-time set, and on the leaky twin.

Training both is the point. A leakage-free pipeline is an unfalsifiable claim
until you build the leaky version and show the gap. The number this job prints
is what the discipline in job 04 is worth.

Splitting is chronological, never random: a random split over a dataset with
per-account history leaks an account's future into its own training rows, which
inflates every metric independently of the window-frame leak.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

import conf

DROP = {conf.PK, conf.TARGET, "uid", "txn_date"}


def load(kind: str) -> pd.DataFrame:
    df = pd.read_parquet(conf.TRAINING / kind)
    return df.sort_values(conf.TIME_COL, ignore_index=True)


def prep(df: pd.DataFrame):
    y = df[conf.TARGET].astype(int).to_numpy()
    x = df.drop(columns=[c for c in DROP if c in df.columns])
    for c in x.columns:
        if x[c].dtype == object or str(x[c].dtype) == "category":
            x[c] = x[c].astype("category")
    return x, y


def split(n: int, train=0.70, valid=0.15):
    a, b = int(n * train), int(n * (train + valid))
    return slice(0, a), slice(a, b), slice(b, n)


def run(kind: str) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    df = load(kind)
    x, y = prep(df)
    tr, va, te = split(len(df))
    params = dict(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbose=-1,
        seed=17,
    )
    m = lgb.train(
        params,
        lgb.Dataset(x[tr], y[tr]),
        num_boost_round=600,
        valid_sets=[lgb.Dataset(x[va], y[va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p = m.predict(x[te])
    imp = sorted(zip(x.columns, m.feature_importance("gain"), strict=True), key=lambda t: -t[1])[:6]
    return {
        "kind": kind,
        "rows": len(df),
        "features": x.shape[1],
        "best_iter": m.best_iteration,
        "test_rows": int(te.stop - te.start),
        "test_frauds": int(y[te].sum()),
        "roc_auc": float(roc_auc_score(y[te], p)),
        "pr_auc": float(average_precision_score(y[te], p)),
        "prevalence": float(y[te].mean()),
        "top_features": [(c, float(g)) for c, g in imp],
    }


def main() -> None:
    out = [run("point_in_time"), run("leaky")]
    pit, lk = out
    print(f"\n{'model':22} {'ROC-AUC':>9} {'PR-AUC':>9} {'iters':>7} {'test n':>9} {'frauds':>8}")
    print("-" * 70)
    for r in out:
        print(
            f"{r['kind']:22} {r['roc_auc']:9.4f} {r['pr_auc']:9.4f} "
            f"{r['best_iter']:7d} {r['test_rows']:9,} {r['test_frauds']:8,}"
        )
    print(
        f"\nleakage inflation: ROC-AUC {lk['roc_auc'] - pit['roc_auc']:+.4f}  "
        f"PR-AUC {lk['pr_auc'] - pit['pr_auc']:+.4f}"
    )
    print(f"prevalence in test window: {pit['prevalence']:.3%} (PR-AUC floor)")
    print("\ntop gain features (point-in-time):")
    for c, g in pit["top_features"]:
        print(f"  {c:28} {g:12,.0f}")
    (conf.REPORTS / "training_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n-> {conf.REPORTS / 'training_metrics.json'}")


if __name__ == "__main__":
    main()
