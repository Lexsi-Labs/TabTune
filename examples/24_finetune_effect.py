"""Does fine-tuning help? Inference vs finetune vs peft for the 0.2.2 and 0.2.5 models.

Covers LimiX-2, Kumo Tabular, TabAbax, Causilo 1.5, LightPFN, FirePFN (CUDA), Nori
(regression only), Inpriora, TabDPT 1.3 and PredictLM.

Each model is trained three ways on the same training rows and scored on the
same held-out rows: zero-shot inference, full fine-tuning and LoRA (peft).

    python examples/24_finetune_effect.py --device cuda
    python examples/24_finetune_effect.py --models nori inpriora predictlm  # subset
    python examples/24_finetune_effect.py --report-only          # tables from finished runs
    python examples/24_finetune_effect.py --no-validation        # the old blind loop

Fine-tuning runs the validated episodic loop; --no-validation keeps whatever
weights the loop ends on. Each fit's outcome ("kept") is recorded in fits.csv
and its report summary is printed with --verbose.

Default datasets (OpenML id: rows, task), capped at --max-rows:
    1464 blood-transfusion      748   binary
      31 credit-g              1000   binary, categorical features
      44 spambase              4601   binary
    1590 adult                48842   binary, categorical features, capped
     537 houses               20640   regression, capped

Every fit is appended to <out-dir>/fits.csv as soon as it finishes. Stopping
and rerunning the same command skips finished fits, so a run can be resumed at
any point. Results are rebuilt from fits.csv at the end (or with --report-only):

    comparison.csv  one row per dataset and model: inference / finetune / peft
                    scores and the % change of the fine-tuned ones
    summary.csv     per model and strategy: better / same / worse across datasets
    results.csv     one row per dataset, model and strategy

Primary metric: log-loss for classification and RMSE for regression, both
lower-is-better and sensitive to calibration; accuracy, ROC-AUC and R^2 are
reported alongside.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

# CLI key -> (registry name, model_params, supported tasks)
CATALOG = {
    "limixv2": ("LimiXv2", {}, ("classification", "regression")),
    "kumo-small": ("KumoTabular", {"size": "small"}, ("classification", "regression")),
    "kumo-medium": ("KumoTabular", {"size": "medium"}, ("classification", "regression")),
    "kumo-large": ("KumoTabular", {"size": "large"}, ("classification", "regression")),
    "tababax": ("TabAbax", {}, ("classification", "regression")),
    "causilo15": ("Causilo15", {}, ("classification", "regression")),
    "lightpfn": ("LightPFN", {}, ("classification", "regression")),
    "firepfn": ("FirePFN", {}, ("classification",)),
    "nori": ("Nori", {}, ("regression",)),
    "inpriora": ("Inpriora", {}, ("classification", "regression")),
    "tabdpt": ("TabDPT", {}, ("classification", "regression")),
    "predictlm": ("PredictLM", {}, ("classification", "regression")),
}
MODELS = list(CATALOG)
DEFAULT_MODELS = ["limixv2", "kumo-small", "tababax", "causilo15", "lightpfn", "nori",
                  "inpriora", "tabdpt", "predictlm"]
# Fine-tuning uses the native class slots; above this the model is skipped.
NATIVE_CLASS_SLOTS = {"limixv2": 10, "tababax": 10, "inpriora": 10, "predictlm": 10,
                      "lightpfn": 10, "firepfn": 10}
OPENML_DEFAULT = [1464, 31, 44, 1590, 537]
GRID = {"lr": [1e-5, 3e-5, 1e-4], "epochs": [5, 10]}
KEY = ["dataset", "size", "seed", "model", "strategy", "lr", "epochs", "steps", "rank", "grid"]
METRICS = ["logloss", "acc", "auc", "rmse", "r2"]
# Fixed schema: classification and regression rows share one appended CSV.
COLUMNS = KEY + ["task", "train_rows", "test_rows", "seconds"] + [
    f"{split}_{m}" for split in ("test", "val") for m in METRICS
] + ["kept", "best_epoch", "epochs_run", "ft_val_baseline", "ft_val_best"]


# ------------------------------------------------------------------ data

def openml_dataset(data_id: int, max_rows: int, seed: int):
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X, y = bunch.data, bunch.target
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    task = "regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20 else "classification"
    if task == "classification":
        y = y.astype(str)
    keep = y.notna()
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    total = len(X)
    if len(X) > max_rows:
        X, _, y, _ = train_test_split(
            X, y, train_size=max_rows, random_state=seed,
            stratify=y if task == "classification" else None,
        )
    name = f"{data_id}_{bunch.details.get('name', 'openml')}"
    print(f"loaded {name}: {len(X)} of {total} rows, {X.shape[1]} features, {task}", flush=True)
    return name, task, X.reset_index(drop=True), y.reset_index(drop=True)


def builtin_datasets():
    from sklearn.datasets import load_breast_cancer, load_diabetes

    data = load_breast_cancer(as_frame=True)
    out = [("breast_cancer", "classification", data.data, data.target.astype(str))]
    data = load_diabetes(as_frame=True)
    out.append(("diabetes", "regression", data.data, data.target))
    return out


def load_datasets(args):
    datasets = builtin_datasets() if args.builtin else []
    for data_id in args.openml:
        try:
            datasets.append(openml_dataset(data_id, args.max_rows, args.seed))
        except Exception as exc:  # noqa: BLE001
            print(f"skipping OpenML {data_id}: {exc}", flush=True)
    return datasets


def split(task, X, y, seed, train_size=None, val_fraction=0.0):
    def cut(X, y, size):
        strat = y if task == "classification" else None
        return train_test_split(X, y, test_size=size, random_state=seed, stratify=strat)

    X_tr, X_te, y_tr, y_te = cut(X, y, 0.3)
    if train_size and train_size < len(X_tr):
        X_tr, _, y_tr, _ = cut(X_tr, y_tr, len(X_tr) - train_size)
    X_val = y_val = None
    if val_fraction:
        X_tr, X_val, y_tr, y_val = cut(X_tr, y_tr, val_fraction)
    return tuple(None if d is None else d.reset_index(drop=True) for d in (X_tr, y_tr, X_val, y_val, X_te, y_te))


# ---------------------------------------------------------------- scoring

def primary(task):
    return "logloss" if task == "classification" else "rmse"


def metrics(task, pipe, X, y, classes):
    if task == "regression":
        pred = np.asarray(pipe.predict(X), dtype=float)
        return {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": float(r2_score(y, pred))}
    # predict_proba columns follow the sorted training labels.
    proba = np.clip(np.asarray(pipe.predict_proba(X), dtype=float), 1e-12, 1)
    proba = proba / proba.sum(axis=1, keepdims=True)
    out = {
        "logloss": float(log_loss(y, proba, labels=classes)),
        "acc": float(accuracy_score(y, classes[proba.argmax(axis=1)])),
    }
    if len(classes) == 2:
        out["auc"] = float(roc_auc_score((np.asarray(y) == classes[1]).astype(int), proba[:, 1]))
    return out


# -------------------------------------------------------------- running

def model_config(model, args, task="classification"):
    name, base, _ = CATALOG[model]
    params = dict(base)
    if args.device:
        params["device"] = args.device
    if model == "limixv2" and args.limix_path:
        params["model_path"] = args.limix_path
    if model == "tababax" and args.tababax_path:
        ckpt = "tababax-classifier.ckpt" if task == "classification" else "tababax-regressor.ckpt"
        params["model_path"] = str(Path(args.tababax_path) / ckpt)
    if model.startswith("kumo-") and args.kumo_path:
        params["model_path"] = args.kumo_path
    return name, params


def tuning_params(fit, args):
    if fit["strategy"] == "inference":
        return {}
    params = {"learning_rate": fit["lr"], "epochs": fit["epochs"], "steps_per_epoch": fit["steps"]}
    if fit["strategy"] == "peft":
        params["peft_config"] = {"r": fit["rank"], "lora_alpha": 2 * fit["rank"], "lora_dropout": 0.0}
    if args.no_validation:
        params["validation_fraction"] = 0.0
    else:
        params.update(validation_fraction=args.val_fraction, patience=args.patience)
    if args.support_size:
        params["support_size"] = args.support_size
    return params


def fit_and_score(model_name, params, task, fit, X_tr, y_tr, eval_sets, args):
    from tabtune import TabularPipeline

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = TabularPipeline(
            model_name=model_name, task_type=task, tuning_strategy=fit["strategy"],
            model_params=dict(params), tuning_params=tuning_params(fit, args),
        )
        pipe.fit(X_tr, y_tr)
        classes = np.unique(y_tr) if task == "classification" else None
        scores = {name: metrics(task, pipe, X, y, classes) for name, (X, y) in eval_sets.items()}
        report = getattr(pipe.model, "finetune_report_", None)
        if report is not None:
            scores["finetune"] = {
                "kept": report.kept, "best_epoch": report.best_epoch, "epochs_run": report.epochs_run,
                "ft_val_baseline": report.baseline, "ft_val_best": report.best,
            }
            if args.verbose:
                print("   " + report.summary(), flush=True)
        return scores


def plan(args, datasets):
    fits = []
    seeds = range(args.seed, args.seed + args.seeds)
    for (name, task, _X, y), size, seed, model in itertools.product(
        datasets, args.train_sizes or [None], seeds, args.models
    ):
        if task not in CATALOG[model][2]:
            continue  # e.g. Nori is regression-only, FirePFN classification-only
        slots = NATIVE_CLASS_SLOTS.get(model)
        if slots and task == "classification" and y.nunique() > slots:
            continue  # fine-tuning is limited to the native class slots
        for strategy in ["inference", *args.strategies]:
            if strategy == "inference":
                configs = [(None, None)]
            elif args.grid:
                configs = list(itertools.product(GRID["lr"], GRID["epochs"]))
            else:
                configs = [(args.peft_lr if strategy == "peft" else args.lr, args.epochs)]
            for lr, epochs in configs:
                fits.append({
                    "dataset": name, "size": size or "all", "seed": seed, "model": model,
                    "strategy": strategy, "lr": lr, "epochs": epochs,
                    "steps": None if strategy == "inference" else args.steps,
                    "rank": args.rank if strategy == "peft" else None, "grid": args.grid,
                })
    return fits


def key_of(row) -> tuple:
    out = []
    for k in KEY:
        v = row.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(None)
        elif k in ("seed", "epochs", "steps", "rank"):
            out.append(int(v))
        elif k == "lr":
            out.append(round(float(v), 12))
        elif k == "grid":
            out.append(str(v).lower() == "true")
        else:
            out.append(str(v))
    return tuple(out)


def fmt(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


def run(args, fits_path: Path) -> None:
    datasets = load_datasets(args)
    by_name = {d[0]: d for d in datasets}
    todo = plan(args, datasets)
    done = set()
    if fits_path.exists():
        existing = pd.read_csv(fits_path)
        if list(existing.columns) != COLUMNS:
            sys.exit(f"{fits_path} was written by a different version of this script; "
                     "rerun with --fresh or choose another --out-dir")
        done = {key_of(r) for r in existing.to_dict("records")}
    remaining = [f for f in todo if key_of(f) not in done]
    print(f"\n{len(todo)} fits planned, {len(todo) - len(remaining)} already done, "
          f"{len(remaining)} to run. Log: {fits_path}\n", flush=True)

    durations: dict[str, list[float]] = {}
    session_start = time.time()
    splits: dict[tuple, tuple] = {}
    for i, fit in enumerate(remaining, 1):
        name, task, X, y = by_name[fit["dataset"]]
        size = None if fit["size"] == "all" else int(fit["size"])
        split_key = (name, size, fit["seed"])
        if split_key not in splits:
            splits = {split_key: split(task, X, y, fit["seed"], size, 0.2 if args.grid else 0.0)}
        X_tr, y_tr, X_val, y_val, X_te, y_te = splits[split_key]
        eval_sets = {"test": (X_te, y_te)}
        if args.grid:
            eval_sets["val"] = (X_val, y_val)
        model_name, params = model_config(fit["model"], args, task)

        start = time.time()
        try:
            scores = fit_and_score(model_name, params, task, fit, X_tr, y_tr, eval_sets, args)
        except Exception:  # noqa: BLE001 - nothing is recorded, so a rerun retries it
            traceback.print_exc()
            print(f"[{i}/{len(remaining)}] FAILED {name} {fit['model']} {fit['strategy']}", flush=True)
            continue
        seconds = time.time() - start
        durations.setdefault(fit["model"], []).append(seconds)

        row = {**fit, "task": task, "train_rows": len(X_tr), "test_rows": len(X_te), "seconds": round(seconds, 1)}
        row.update(scores.pop("finetune", {}))
        for split_name, values in scores.items():
            row.update({f"{split_name}_{k}": v for k, v in values.items()})
        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
            fits_path, mode="a", header=not fits_path.exists(), index=False
        )

        overall = float(np.mean([d for ds in durations.values() for d in ds]))
        eta = sum(float(np.mean(durations.get(f["model"], [overall]))) for f in remaining[i:])
        cfg = "" if fit["strategy"] == "inference" else f"lr={fit['lr']:g} ep={fit['epochs']}"
        shown = "  ".join(f"{k}={v:.4f}" for k, v in scores["test"].items())
        if row.get("kept"):
            shown += f"  kept={row['kept']}@{row['best_epoch']}"
        print(f"[{i}/{len(remaining)}] {name:28} {fit['model']:12} {fit['strategy']:9} {cfg:16} "
              f"{shown}  | {fmt(seconds)}  elapsed {fmt(time.time() - session_start)}  eta {fmt(eta)}",
              flush=True)


# -------------------------------------------------------------- analysis

def select(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset, split, model and strategy (best validation config under --grid)."""
    rows = []
    keys = ["dataset", "size", "seed", "model", "strategy", "grid", "steps", "rank"]
    for _, group in fits.groupby(keys, dropna=False, sort=False):
        task = group["task"].iloc[0]
        metric = "val_" + primary(task)
        if not (str(group["grid"].iloc[0]).lower() == "true" and metric in group):
            metric = "test_" + primary(task)
        rows.append(group.loc[group[metric].idxmin()])
    return pd.DataFrame(rows).reset_index(drop=True)


def compare(results: pd.DataFrame, tie_tol: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (dataset, model) comparison table and per (model, strategy) tally."""
    table, deltas = [], []
    for (dataset, size, seed, model), group in results.groupby(["dataset", "size", "seed", "model"], sort=False):
        task = group["task"].iloc[0]
        metric = "test_" + primary(task)
        by_strategy = group.set_index("strategy")
        if "inference" not in by_strategy.index:
            continue
        base = by_strategy.loc["inference", metric]
        row = {"dataset": dataset, "model": model, "metric": primary(task), "inference": round(base, 4)}
        for strategy in ("finetune", "peft"):
            if strategy in by_strategy.index:
                value = by_strategy.loc[strategy, metric]
                change = (value - base) / max(abs(base), 1e-12)
                row[strategy] = round(value, 4)
                row[f"{strategy}_change_%"] = round(100 * change, 2)
                deltas.append({"model": model, "strategy": strategy, "change": change})
        secondary = "test_acc" if task == "classification" else "test_r2"
        for strategy in ("inference", "finetune", "peft"):
            if strategy in by_strategy.index:
                row[f"{secondary[5:]}_{strategy}"] = round(by_strategy.loc[strategy, secondary], 4)
        if size != "all" or results["seed"].nunique() > 1:
            row["size"], row["seed"] = size, seed
        table.append(row)

    tally = []
    if deltas:
        for (model, strategy), group in pd.DataFrame(deltas).groupby(["model", "strategy"]):
            change = group["change"]
            better, worse = int((change < -tie_tol).sum()), int((change > tie_tol).sum())
            entry = {"model": model, "strategy": strategy, "datasets": len(change),
                     "better": better, "same": len(change) - better - worse, "worse": worse,
                     "mean_change_%": round(100 * change.mean(), 2),
                     "median_change_%": round(100 * change.median(), 2)}
            if len(change) >= 6:
                from scipy.stats import wilcoxon

                entry["wilcoxon_p"] = round(float(wilcoxon(change, zero_method="zsplit").pvalue), 4)
            tally.append(entry)
    return pd.DataFrame(table), pd.DataFrame(tally)


def report(fits_path: Path, out_dir: Path, tie_tol: float) -> None:
    fits = pd.read_csv(fits_path)
    results = select(fits)
    results.to_csv(out_dir / "results.csv", index=False)
    table, tally = compare(results, tie_tol)
    table.to_csv(out_dir / "comparison.csv", index=False)
    tally.to_csv(out_dir / "summary.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\nInference vs fine-tuning on the test set (log-loss / RMSE: lower is better; "
          "negative change = fine-tuning improved it)")
    print(table.to_string(index=False) if not table.empty else "nothing to compare yet")
    print(f"\nPer model: datasets where fine-tuning was better / same (within {100 * tie_tol:.1f}%) / worse")
    print(tally.to_string(index=False) if not tally.empty else "nothing to compare yet")
    print(f"\nFiles: {out_dir / 'comparison.csv'}\n       {out_dir / 'summary.csv'}\n"
          f"       {out_dir / 'results.csv'}\n       {fits_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=MODELS)
    parser.add_argument("--strategies", nargs="+", default=["finetune", "peft"], choices=["finetune", "peft"])
    parser.add_argument("--openml", nargs="*", type=int, default=OPENML_DEFAULT, help="OpenML dataset ids")
    parser.add_argument("--builtin", action="store_true", help="also run breast_cancer and diabetes")
    parser.add_argument("--max-rows", type=int, default=10000, help="subsample larger datasets to this many rows")
    parser.add_argument("--train-sizes", nargs="*", type=int, default=None, help="cap the training rows")
    parser.add_argument("--seeds", type=int, default=1, help="random train/test splits per dataset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30, help="optimiser steps per epoch")
    parser.add_argument("--lr", type=float, default=1e-5, help="learning rate for full fine-tuning")
    parser.add_argument("--peft-lr", type=float, default=1e-4, help="learning rate for LoRA")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="share of the training rows the fine-tuning loop holds out for model selection")
    parser.add_argument("--patience", type=int, default=3, help="early-stopping patience in epochs")
    parser.add_argument("--support-size", type=int, default=None,
                        help="fixed support rows per episode (default: as many as the training part allows)")
    parser.add_argument("--no-validation", action="store_true",
                        help="disable validation and model selection (the original blind loop)")
    parser.add_argument("--grid", action="store_true",
                        help="try lr x epochs from GRID and pick on a validation split")
    parser.add_argument("--tie-tol", type=float, default=0.005, help="relative change counted as 'same'")
    parser.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (default: cuda if available)")
    parser.add_argument("--kumo-path", default=None, help="local dir with <size>/{classifier,regressor}.pt")
    parser.add_argument("--limix-path", default=None, help="local LimiX-2.ckpt")
    parser.add_argument("--tababax-path", default=None,
                        help="local dir with tababax-classifier.ckpt and tababax-regressor.ckpt")
    parser.add_argument("--out-dir", default="finetune_effect_results")
    parser.add_argument("--fresh", action="store_true", help="discard earlier fits instead of resuming")
    parser.add_argument("--report-only", action="store_true", help="only rebuild the tables from fits.csv")
    parser.add_argument("--verbose", action="store_true", help="show TabTune's INFO logs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fits_path = out_dir / "fits.csv"
    if args.fresh and fits_path.exists():
        fits_path.unlink()

    if not args.report_only:
        import tabtune  # noqa: F401 - sets up TabTune's loggers before they are quietened

        if not args.verbose:
            logging.getLogger("tabtune").setLevel(logging.WARNING)
        run(args, fits_path)
    if not fits_path.exists():
        print("No fits recorded yet.")
        return 1
    report(fits_path, out_dir, args.tie_tol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
