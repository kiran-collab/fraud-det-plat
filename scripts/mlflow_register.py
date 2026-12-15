"""Backfill every trained model version into MLflow tracking + the Model Registry.

The project's own registry (``fraudplat.models_impl_code.registry``) stays the source of
truth for *serving*: it is a directory of immutable versions plus a ``current``
symlink, which is what the FastAPI scorer loads and what the governance pack is
generated from. MLflow is added alongside it for the two things a filesystem
registry cannot do - comparing runs, and giving a model version an identity that
survives outside this repository.

Four decisions worth stating, because each one is load-bearing:

**Two experiments, not one.** Synthetic and IEEE-CIS runs are kept separate on
purpose. Their fraud rates differ by a factor of four (0.84% vs 3.45%), so their
PR-AUC floors differ too, and a single leaderboard would invite reading 0.6180
against 0.6163 as if the higher number were the better model. Each run therefore
also logs ``pr_auc_lift_over_floor`` - the only form of the metric that is
comparable across the two.

**One registered model per (component, feature contract).** The supervised head
trained on synthetic data takes 31 features; the IEEE-CIS one takes 408. Filing
them as versions of a single registered model would let an alias move between
two incompatible contracts, which is precisely the failure the local registry's
``feature_names`` check exists to prevent. Hence the ``-synthetic`` and
``-ieee-cis`` suffixes, and no alias crosses between them.

**A registered model returns what the platform's scorer returns.** All four
components are registered as ``pyfunc`` wrappers, because none of the native
flavours means the right thing here. ``mlflow.sklearn`` would call
``IsolationForest.predict`` and hand back inlier/outlier labels where the blend
expects a calibrated [0,1] score. ``mlflow.pytorch`` cannot round-trip the
sequence net at all: its ``nn.Module`` subclass is defined inside a factory
function, so it pickles by a reference that does not resolve on load.
``mlflow.lightgbm`` is closer - its ``pyfunc`` view calls ``Booster.predict``,
which is already ``predict_proba`` - but 16 of the 408 IEEE-CIS features are
categorical, and MLflow's schema has no category type: it records them as
strings and then refuses the ``category`` dtype LightGBM wants, failing with
"cannot safely convert category to <U0". The wrapper accepts strings, which is
also the only thing JSON scoring can carry, and casts them back. The level
ordering is not this script's problem - LightGBM stores it inside the ``.lgb``
file and remaps at predict time, which is why scoring a 64-row head with only a
subset of the levels present reproduces training predictions exactly. The
native LightGBM and sklearn objects are logged alongside, unregistered, for
anyone who wants them.

**Aliases, not stages.** Stages are deprecated in MLflow 3. ``champion`` marks
the version the local ``current`` symlink resolves to - the one actually
serving. The IEEE-CIS versions get ``candidate`` and nothing more: their feature
contract is the lake schema rather than ``FEATURE_NAMES``, so the serving path
would refuse to load them, and the registry should say so rather than imply a
promotion that cannot happen.

Idempotent: a version already backfilled (matched on the ``source_version`` run
tag) is skipped, so this can be re-run after every training job.

    python scripts/mlflow_register.py              # backfill everything
    python scripts/mlflow_register.py --verify     # parity-check every version
    mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# MLflow advises adding type hints to every PythonModel.predict to enable its
# own input validation. Declined deliberately: these wrappers take a 3-D array
# and a 408-column frame of mixed dtypes, neither of which its hint-based
# validator models, and an explicit signature is logged for each one instead.
warnings.filterwarnings("ignore", message="Add type hints to the")

import mlflow  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

# artifacts/ is gitignored, so the store never lands in version control.
#
# SQLite rather than the old ``./mlruns`` file store: MLflow 3 put the
# filesystem backend into maintenance mode and refuses to open it without an
# opt-out env var. A DB backend is also what the Model Registry has always
# needed - the file store never supported it - so this is the same shape as a
# real deployment, with SQLite standing in for Postgres.
STORE = REPO / "artifacts" / "mlflow"
DEFAULT_URI = f"sqlite:///{STORE / 'mlflow.db'}"
ARTIFACT_ROOT = (STORE / "artifacts").as_uri()

# Explicit rather than inferred: MLflow's dependency inference walks the whole
# environment and is both slow and non-deterministic across machines.
REQ_LGB = ["lightgbm", "numpy", "pandas"]
REQ_SK = ["scikit-learn", "numpy", "joblib"]
REQ_FP = ["torch", "scikit-learn", "lightgbm", "numpy", "pandas", "joblib", "pydantic"]

# MLflow 3 serialises sklearn models with skops, which refuses to load tree node
# storage unless the caller names it trusted - a malicious file can point a
# node's child index out of bounds and segfault the process on predict(). These
# files are written by this repository's own training jobs, so the provenance is
# not in question.
TRUSTED_SKOPS = ["sklearn.tree._tree.Tree"]

BLEND_COLS = ["supervised_score", "anomaly_score", "sequence_score"]
PARITY_TOL = 1e-9

FP_CODE = [str(REPO / "src" / "fraudplat")]


# --------------------------------------------------------------------------- #
# pyfunc wrappers - each returns exactly what the serving path returns
# --------------------------------------------------------------------------- #
class SupervisedScorer(mlflow.pyfunc.PythonModel):
    """(n, d) features, categoricals as strings -> (n,) fraud probability."""

    def load_context(self, context):
        import lightgbm as lgb

        d = Path(context.artifacts["bundle"])
        self._b = lgb.Booster(model_file=str(d / "supervised.lgb"))
        self._cat = json.loads((d / "categorical.json").read_text())

    def predict(self, context, model_input, params=None):
        df = pd.DataFrame(model_input).copy()
        for c in self._cat:
            if c in df.columns:
                df[c] = df[c].astype("category")
        # Reindexed to the booster's own feature order rather than trusting the
        # caller's column order, which JSON payloads do not preserve.
        return np.asarray(self._b.predict(df[self._b.feature_name()]), dtype=np.float64)


class ForestScorer(mlflow.pyfunc.PythonModel):
    """(n, d) features -> (n,) anomaly score in [0, 1], percentile-calibrated."""

    def load_context(self, context):
        from fraudplat.models_impl_code.iforest import IsolationForestScorer

        self._m = IsolationForestScorer.load(Path(context.artifacts["bundle"]) / "iforest.joblib")

    def predict(self, context, model_input, params=None):
        return self._m.score(np.asarray(model_input, dtype=np.float64))


class SequenceScorer(mlflow.pyfunc.PythonModel):
    """(n, seq_len, d_in) windows -> (n,) reconstruction-error score in [0, 1]."""

    def load_context(self, context):
        from fraudplat.models_impl_code.transformer import SequenceAnomalyModel

        self._m = SequenceAnomalyModel.load(Path(context.artifacts["bundle"]) / "sequence.pt")

    def predict(self, context, model_input, params=None):
        x = np.asarray(model_input, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError(f"expected (n, seq_len, d_in), got {x.shape}")
        return np.array([self._m.score_window(w) for w in x], dtype=np.float64)


class EnsembleBlend(mlflow.pyfunc.PythonModel):
    """The three component scores -> one calibrated risk score, blended in logit space."""

    def load_context(self, context):
        from fraudplat.models_impl_code.ensemble import EnsembleScorer

        self._m = EnsembleScorer.load(Path(context.artifacts["bundle"]) / "calibrator.joblib")

    def predict(self, context, model_input, params=None):
        df = pd.DataFrame(model_input)
        missing = [c for c in BLEND_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        return self._m.blend(*(df[c].to_numpy(dtype=np.float64) for c in BLEND_COLS))


# --------------------------------------------------------------------------- #
# bundle description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Bundle:
    dir: Path
    experiment: str
    suffix: str
    dataset: str
    contract: str
    serving_eligible: bool

    @property
    def manifest(self) -> dict:
        return json.loads((self.dir / "manifest.json").read_text())

    @property
    def is_cis(self) -> bool:
        return self.suffix == "ieee-cis"

    def name(self, component: str) -> str:
        return f"fraudplat-{component}-{self.suffix}"


def discover() -> list[Bundle]:
    found: list[Bundle] = []
    for d in sorted((REPO / "artifacts" / "models").glob("v*")):
        if (d / "manifest.json").exists() and not d.is_symlink():
            found.append(
                Bundle(
                    d,
                    "fraudplat-synthetic",
                    "synthetic",
                    "synthetic-generator",
                    "FEATURE_NAMES (31)",
                    serving_eligible=True,
                )
            )
    for d in sorted((REPO / "datalake" / "lake" / "models").glob("cis-*")):
        if (d / "manifest.json").exists():
            found.append(
                Bundle(
                    d,
                    "fraudplat-ieee-cis",
                    "ieee-cis",
                    "ieee-cis-kaggle-vesta",
                    "IEEE-CIS lake schema (408)",
                    serving_eligible=False,
                )
            )
    return found


def ensure_experiment(client: MlflowClient, name: str):
    """Create the experiment with an explicit artifact root if it is new.

    Under a SQLite backend MLflow would otherwise drop artifacts into
    ``./mlruns`` relative to the working directory, which puts them outside the
    gitignored ``artifacts/`` tree and makes the store depend on where it ran.
    """
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=f"{ARTIFACT_ROOT}/{name}")
    return mlflow.set_experiment(name)


def champion_version() -> str | None:
    link = REPO / "artifacts" / "models" / "current"
    return link.resolve().name if link.is_symlink() else None


# --------------------------------------------------------------------------- #
# feature frames - real data where the dtypes matter
# --------------------------------------------------------------------------- #
def synthetic_feature_frame(n: int = 4) -> pd.DataFrame:
    from fraudplat.features.transforms import FEATURE_NAMES

    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)


def cis_feature_frame(n: int = 4) -> pd.DataFrame:
    """A head of the real point-in-time set, read from one parquet fragment.

    Real rows rather than synthesised ones because 16 of the 408 columns are
    strings that LightGBM consumes as pandas categoricals; a frame of zeros
    would record the wrong schema for exactly those columns.
    """
    import pyarrow.dataset as pads

    src = REPO / "datalake" / "lake" / "training" / "point_in_time"
    frag = next(iter(pads.dataset(src, format="parquet").get_fragments()))
    df = frag.head(max(n, 64)).to_pandas()
    df = df.drop(columns=[c for c in ("TransactionID", "isFraud", "uid", "txn_date") if c in df])
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("category")
    return df.head(n)


def categorical_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if str(df[c].dtype) == "category"]


def as_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Recast category columns to object, keeping nulls as None rather than the
    string "nan" that ``astype(str)`` would produce."""
    out = df.copy()
    for c in categorical_cols(df):
        out[c] = out[c].astype(object).where(df[c].notna(), None)
    return out


def numeric_frame(cols: list[str], n: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)


def frames(bundle: Bundle, n: int = 32) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Supervised features, behavioural features and sequence windows for one bundle."""
    sup = cis_feature_frame(n) if bundle.is_cis else synthetic_feature_frame(n)
    cols = bundle.manifest.get("behavioural_features") or list(sup.columns)
    beh = numeric_frame(cols, n) if bundle.is_cis else synthetic_feature_frame(n)
    meta = json.loads((bundle.dir / "sequence.meta.json").read_text())
    seq = np.random.default_rng(2).normal(size=(4, meta["seq_len"], meta["d_in"]))
    return sup, beh, seq


# --------------------------------------------------------------------------- #
# metrics / params
# --------------------------------------------------------------------------- #
def flat_metrics(manifest: dict) -> dict[str, float]:
    """Flatten manifest metrics to ``<component>.<metric>`` scalars.

    ``pr_auc_lift_over_floor`` is derived here rather than stored: PR-AUC is
    bounded below by prevalence, so the raw number is only interpretable
    against the floor of the window it was measured on.
    """
    out: dict[str, float] = {}
    floor = float(manifest.get("prevalence_test") or manifest.get("prevalence") or 0.0)
    for component, block in (manifest.get("metrics") or {}).items():
        if not isinstance(block, dict):
            continue
        for k, v in block.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{component}.{k}"] = float(v)
        pr = block.get("pr_auc")
        if isinstance(pr, (int, float)) and floor > 0:
            out[f"{component}.pr_auc_lift_over_floor"] = float(pr) / floor
    if floor:
        out["pr_auc_floor"] = floor
    return out


def flat_params(manifest: dict, bundle: Bundle) -> dict[str, str]:
    keep = (
        "seed",
        "rows_total",
        "rows_train",
        "rows_valid",
        "rows_test",
        "best_iteration",
        "lgbm_best_iteration",
        "supervised_features",
        "feature_count",
        "test_frauds",
        "training_seconds",
        "dataset",
    )
    out = {k: str(manifest[k]) for k in keep if k in manifest}
    out["feature_contract"] = bundle.contract
    for k, v in (manifest.get("ensemble_weights") or {}).items():
        out[f"ensemble.{k}"] = str(v)
    if "sequence_targets" in manifest:
        out["sequence_targets"] = ",".join(manifest["sequence_targets"])
    if "behavioural_features" in manifest:
        out["behavioural_feature_count"] = str(len(manifest["behavioural_features"]))
    for w in ("train_window", "test_window"):
        if w in manifest:
            out[w] = " -> ".join(str(x)[:19] for x in manifest[w])
    return out


def start_ms(manifest: dict) -> int | None:
    try:
        return int(datetime.fromisoformat(manifest["created_at"]).timestamp() * 1000)
    except Exception:
        return None


def stage(dir_: Path, names: list[str]) -> Path:
    """Copy a subset of a bundle into a temp dir, so a pyfunc artifact carries
    the file pair its loader expects (``X.joblib`` + ``X.calib.json``) and
    nothing else."""
    tmp = Path(tempfile.mkdtemp(prefix="fp-mlflow-"))
    for n in names:
        src = dir_ / n
        if src.exists():
            shutil.copy2(src, tmp / n)
    return tmp


# --------------------------------------------------------------------------- #
# logging one bundle
# --------------------------------------------------------------------------- #
def log_bundle(bundle: Bundle, client: MlflowClient, champion: str | None) -> dict[str, int]:
    import joblib
    import lightgbm as lgb

    m = bundle.manifest
    version = m["version"]
    exp = ensure_experiment(client, bundle.experiment)

    existing = client.search_runs(
        [exp.experiment_id], filter_string=f"tags.source_version = '{version}'"
    )
    if existing:
        print(f"  {version}: already backfilled (run {existing[0].info.run_id[:8]}) - skipped")
        return {}

    run = client.create_run(
        exp.experiment_id,
        start_time=start_ms(m),
        run_name=version,
        tags={
            "source_version": version,
            "dataset": bundle.dataset,
            "feature_contract": bundle.contract,
            "serving_eligible": str(bundle.serving_eligible).lower(),
            "git_sha": str(m.get("git_sha", "unknown")),
            "backfilled_from": str(bundle.dir.relative_to(REPO)),
            "mlflow.note.content": m.get("note", ""),
        },
    )

    registered: dict[str, int] = {}
    sup_x, beh_x, seq_x = frames(bundle)

    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_params(flat_params(m, bundle))
        for k, v in flat_metrics(m).items():
            mlflow.log_metric(k, v)
        mlflow.log_dict(m, "manifest.json")

        # ---- supervised: pyfunc over the booster -------------------------
        booster = lgb.Booster(model_file=str(bundle.dir / "supervised.lgb"))
        sup_dir = stage(bundle.dir, ["supervised.lgb"])
        (sup_dir / "categorical.json").write_text(json.dumps(categorical_cols(sup_x)))
        info = mlflow.pyfunc.log_model(
            name="supervised",
            python_model=SupervisedScorer(),
            artifacts={"bundle": str(sup_dir)},
            code_paths=FP_CODE,
            signature=infer_signature(as_strings(sup_x), booster.predict(sup_x)),
            registered_model_name=bundle.name("supervised"),
            pip_requirements=REQ_FP,
        )
        registered[bundle.name("supervised")] = info.registered_model_version
        # The booster itself, unregistered, for anyone who wants LightGBM's own API.
        mlflow.lightgbm.log_model(booster, name="supervised-lightgbm", pip_requirements=REQ_LGB)
        shutil.rmtree(sup_dir, ignore_errors=True)

        # ---- isolation forest: pyfunc returning the calibrated score -----
        if_dir = stage(bundle.dir, ["iforest.joblib", "iforest.calib.json"])
        info = mlflow.pyfunc.log_model(
            name="iforest",
            python_model=ForestScorer(),
            artifacts={"bundle": str(if_dir)},
            code_paths=FP_CODE,
            signature=infer_signature(beh_x.to_numpy(), np.zeros(len(beh_x))),
            registered_model_name=bundle.name("iforest"),
            pip_requirements=REQ_FP,
        )
        registered[bundle.name("iforest")] = info.registered_model_version
        # The estimator itself, unregistered, for anyone who wants sklearn's own API.
        mlflow.sklearn.log_model(
            joblib.load(bundle.dir / "iforest.joblib"),
            name="iforest-sklearn",
            pip_requirements=REQ_SK,
            skops_trusted_types=TRUSTED_SKOPS,
        )
        shutil.rmtree(if_dir, ignore_errors=True)

        # ---- sequence net: pyfunc over state_dict + meta -----------------
        seq_dir = stage(bundle.dir, ["sequence.pt", "sequence.meta.json"])
        info = mlflow.pyfunc.log_model(
            name="sequence",
            python_model=SequenceScorer(),
            artifacts={"bundle": str(seq_dir)},
            code_paths=FP_CODE,
            signature=infer_signature(seq_x, np.zeros(len(seq_x))),
            registered_model_name=bundle.name("sequence"),
            pip_requirements=REQ_FP,
        )
        registered[bundle.name("sequence")] = info.registered_model_version
        shutil.rmtree(seq_dir, ignore_errors=True)

        # ---- ensemble blend: pyfunc over the calibrator ------------------
        ens_dir = stage(bundle.dir, ["calibrator.joblib", "calibrator.weights.json"])
        ens_x = pd.DataFrame(np.random.default_rng(3).uniform(size=(4, 3)), columns=BLEND_COLS)
        info = mlflow.pyfunc.log_model(
            name="ensemble",
            python_model=EnsembleBlend(),
            artifacts={"bundle": str(ens_dir)},
            code_paths=FP_CODE,
            signature=infer_signature(ens_x, np.zeros(4)),
            registered_model_name=bundle.name("ensemble"),
            pip_requirements=REQ_FP,
        )
        registered[bundle.name("ensemble")] = info.registered_model_version
        shutil.rmtree(ens_dir, ignore_errors=True)

        for extra in ("merchant_profile.json", "medians.json"):
            if (bundle.dir / extra).exists():
                mlflow.log_artifact(str(bundle.dir / extra))

    # ---- aliases + descriptions ------------------------------------------
    alias = "champion" if (champion and version == champion) else "candidate"
    note = f"{bundle.dataset} / {version}. Feature contract: {bundle.contract}. " + (
        "Serving-eligible: loadable by fraudplat.models_impl_code.registry."
        if bundle.serving_eligible
        else "NOT serving-eligible: the feature contract is the IEEE-CIS lake "
        "schema, so fraudplat.models_impl_code.registry refuses to load it."
    )
    for name, mv in registered.items():
        client.set_registered_model_alias(name, alias, mv)
        client.update_model_version(name, mv, description=note)
        client.set_model_version_tag(name, mv, "source_version", version)
        client.set_model_version_tag(name, mv, "dataset", bundle.dataset)

    print(
        f"  {version}: run {run.info.run_id[:8]} | "
        f"{len(registered)} models registered, alias '{alias}'"
    )
    return registered


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def find_version(client: MlflowClient, name: str, source_version: str) -> str | None:
    for mv in client.search_model_versions(f"name = '{name}'"):
        if mv.tags.get("source_version") == source_version:
            return mv.version
    return None


def verify(client: MlflowClient, bundles: list[Bundle]) -> int:
    """Load every registered version back and check it against the file on disk.

    Parity, not a smoke test: a registry entry that scores differently from the
    artifact it was built from is worse than no entry, because it will be
    believed. Same idea as the 1e-4 ONNX parity gate in ``scripts/export_onnx.py``,
    tightened to 1e-9 because this path is the same Python code, not a
    re-implementation.
    """
    import lightgbm as lgb

    from fraudplat.models_impl_code.ensemble import EnsembleScorer
    from fraudplat.models_impl_code.iforest import IsolationForestScorer
    from fraudplat.models_impl_code.transformer import SequenceAnomalyModel

    bad = 0
    for b in bundles:
        v = b.manifest["version"]
        sup_x, beh_x, seq_x = frames(b)
        ens_x = pd.DataFrame(np.random.default_rng(4).uniform(size=(8, 3)), columns=BLEND_COLS)

        booster = lgb.Booster(model_file=str(b.dir / "supervised.lgb"))
        forest = IsolationForestScorer.load(b.dir / "iforest.joblib")
        seq = SequenceAnomalyModel.load(b.dir / "sequence.pt")
        blend = EnsembleScorer.load(b.dir / "calibrator.joblib")

        cases = [
            ("supervised", as_strings(sup_x), booster.predict(sup_x)),
            ("iforest", beh_x.to_numpy(), forest.score(beh_x.to_numpy())),
            ("sequence", seq_x, np.array([seq.score_window(w) for w in seq_x])),
            ("ensemble", ens_x, blend.blend(*(ens_x[c].to_numpy() for c in BLEND_COLS))),
        ]
        for component, x, expected in cases:
            name = b.name(component)
            mv = find_version(client, name, v)
            if mv is None:
                print(f"  MISSING {name} for {v}")
                bad += 1
                continue
            try:
                got = np.asarray(
                    mlflow.pyfunc.load_model(f"models:/{name}/{mv}").predict(x)
                ).ravel()
                err = float(np.max(np.abs(got - np.asarray(expected).ravel())))
                ok = err <= PARITY_TOL
                bad += 0 if ok else 1
                print(
                    f"  {'OK  ' if ok else 'FAIL'} {name:34} v{mv}  n={got.size:<3} "
                    f"max|Δ| vs disk = {err:.2e}"
                )
            except Exception as e:
                bad += 1
                print(f"  FAIL {name:34} v{mv}  {type(e).__name__}: {e}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=DEFAULT_URI)
    ap.add_argument(
        "--verify",
        action="store_true",
        help="load every version back and parity-check it against disk",
    )
    args = ap.parse_args()

    STORE.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    print(f"tracking uri: {args.tracking_uri}\n")

    champion = champion_version()
    bundles = discover()
    print(f"found {len(bundles)} model version(s) on disk; champion = {champion}\n")
    for b in bundles:
        log_bundle(b, client, champion)

    print("\nregistry:")
    for rm in sorted(client.search_registered_models(), key=lambda r: r.name):
        # Aliases hang off the RegisteredModel, not off the versions that
        # search_model_versions returns - those come back with aliases=[].
        n = len(client.search_model_versions(f"name = '{rm.name}'"))
        al = ", ".join(f"{a}=v{v}" for a, v in sorted(dict(rm.aliases).items()))
        print(f"  {rm.name:34} {n} version(s)   {al or '-'}")

    if args.verify:
        print("\nparity check (MLflow pyfunc vs the artifact on disk):")
        bad = verify(client, bundles)
        print(f"\n{'all versions load and match' if not bad else f'{bad} FAILED'}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
