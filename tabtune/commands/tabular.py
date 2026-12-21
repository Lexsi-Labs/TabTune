"""Command line interface: ``tabtune tabular <command>``.

Commands:

* ``list-models``: registered tabular models with tasks, family and licence
* ``info NAME``: one model's registry entry as JSON
* ``fit``: fit a model on a CSV/Parquet file, print hold-out metrics, save joblib
* ``predict``: predict a CSV / Parquet file with a saved model (``--scale auto`` streams it
  in batches through :class:`tabtune.scale.ScaledModel`)
* ``plan``: print the :class:`tabtune.scale.ScalePlan` for a model and a data file
* ``leaderboard``: compare models on one split (licence guardrail with ``--commercial``)
* ``explain``: top features for the first rows of a CSV
* ``doctor``: environment diagnostics

Saved models are joblib files; loading one executes code, so only load files you trust.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from collections.abc import Sequence
from typing import Any

__all__ = ["main", "build_parser"]

logger = logging.getLogger(__name__)


def _names(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def _scale_arg(text: str) -> Any:
    low = text.strip().lower()
    if low in ("none", "off", "no", ""):
        return None
    if low == "auto":
        return "auto"
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("--scale takes 'auto', 'none' or a JSON object") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("--scale JSON must be an object")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tabtune tabular",
                                     description="Tabular foundation models in TabTune.")
    parser.add_argument("-v", "--verbose", action="store_true", help="show TabTune's progress log")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list-models", help="list registered tabular models")
    p.add_argument("--task", choices=["classification", "regression"])
    p.add_argument("--strategy")
    p.add_argument("--commercial", action="store_true", help="only weights cleared for commercial use")
    p.add_argument("--family")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("info", help="show one model's registry entry")
    p.add_argument("name")

    p = sub.add_parser("fit", help="fit a model and report hold-out metrics")
    p.add_argument("--data", required=True, help="CSV or Parquet file")
    p.add_argument("--target", required=True)
    p.add_argument("--model", default="TabICLv2")
    p.add_argument("--task", choices=["classification", "regression"])
    p.add_argument("--strategy", default="inference", help="inference | finetune | peft")
    p.add_argument("--out", help="save the fitted model as joblib")
    p.add_argument("--test-size", dest="test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--refit-full", dest="refit_full", action="store_true",
                   help="refit on all rows before saving")
    p.add_argument("--commercial", action="store_true",
                   help="refuse weights not cleared for commercial use")
    p.add_argument("--model-params", dest="model_params", type=json.loads, default=None,
                   help='JSON dict, e.g. \'{"n_estimators": 4}\'')
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("predict", help="predict a CSV / Parquet file with a saved model")
    p.add_argument("--model", required=True, help="joblib file from `fit --out`")
    p.add_argument("--data", required=True, help="CSV or Parquet file")
    p.add_argument("--proba", action="store_true")
    p.add_argument("--output", help="output .csv or .parquet (CSV on stdout if omitted)")
    p.add_argument("--scale", type=_scale_arg, default=None,
                   help="'auto' streams the file through the Scale Engine (measured chunks, "
                        "OOM backoff, multi-device); 'none' (default) loads it whole; or a "
                        "JSON dict of ScalePlan overrides, e.g. '{\"chunk_size\": 512}'")
    p.add_argument("--chunk-size", dest="chunk_size", type=int, default=None,
                   help="rows read and predicted per streamed batch (implies streaming)")
    p.add_argument("--keep", type=_names, default=[],
                   help="comma-separated input columns copied to the output (ids)")

    p = sub.add_parser("plan", help="explain how the Scale Engine would run a model on a file")
    p.add_argument("--model", required=True, help="registry name, e.g. TabPFN")
    p.add_argument("--data", required=True, help="CSV or Parquet training file")
    p.add_argument("--target", required=True)
    p.add_argument("--task", choices=["classification", "regression"])
    p.add_argument("--devices", type=_names, default=None,
                   help="comma-separated devices (default: detected)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("leaderboard", help="compare models on one split")
    p.add_argument("--data", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--models", type=_names, required=True, help="comma-separated names")
    p.add_argument("--task", choices=["classification", "regression"])
    p.add_argument("--test-size", dest="test_size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--commercial", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("explain", help="explain the first rows of a CSV")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--top-k", dest="top_k", type=int, default=5)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("doctor", help="environment diagnostics")
    p.add_argument("--json", action="store_true")
    return parser


# ------------------------------------------------------------------ helpers


def _read(path: str):
    import pandas as pd

    lower = path.lower()
    try:
        if lower.endswith((".parquet", ".pq")):
            return pd.read_parquet(path)
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc


def _xy(frame: Any, target: str):
    if target not in frame.columns:
        raise SystemExit(f"no target column {target!r}; columns are {list(frame.columns)}")
    frame = frame[frame[target].notna()]
    return frame.drop(columns=[target]), frame[target]


def _load(path: str) -> Any:
    import joblib

    try:
        return joblib.load(path)
    except (OSError, EOFError) as exc:
        raise SystemExit(f"cannot load model {path}: {exc}") from exc


def _features(model: Any, frame: Any):
    from ._helpers import feature_names_of

    names = feature_names_of(model)
    if names:
        missing = [n for n in names if n not in frame.columns]
        if missing:
            raise SystemExit(f"data is missing feature column(s) {missing}")
        return frame[names]
    return frame


def _print_json(obj: Any) -> None:
    from ._helpers import jsonable

    print(json.dumps(jsonable(obj), indent=2))


def _print_metrics(metrics: dict[str, Any]) -> None:
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:>22}: {value:.4f}")
        else:
            print(f"{key:>22}: {value}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    tab_logger = logging.getLogger("tabtune")
    level = tab_logger.level
    if not args.verbose:
        tab_logger.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings():
            if not args.verbose:
                warnings.simplefilter("ignore", category=FutureWarning)
            # Models from installed `tabtune.models` entry points register their
            # specs here, so list-models, info and fit see them like built-ins.
            from ..adapters.plugins import load_plugins

            load_plugins()
            return _run(args)
    finally:
        tab_logger.setLevel(level)


# ------------------------------------------------------------------ commands


def _run(args: argparse.Namespace) -> int:  # noqa: C901 - flat command dispatch
    cmd = args.command
    if cmd == "list-models":
        from ..registry import models_dataframe

        frame = models_dataframe(task=args.task, strategy=args.strategy,
                                 commercial_ok=True if args.commercial else None,
                                 family=args.family)
        if args.json:
            print(frame.to_json(orient="records", indent=2))
        else:
            cols = ["Model", "Family", "Tasks", "Max classes", "Max rows", "License", "Commercial"]
            print(frame[cols].to_string(index=False) if len(frame) else "no matching models")
        return 0

    if cmd == "info":
        from ..registry import ModelNotFoundError, get_model_spec

        try:
            print(json.dumps(get_model_spec(args.name).to_dict(), indent=2))
        except ModelNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0

    if cmd == "doctor":
        from ..scale.diagnostics import doctor, print_doctor

        report = doctor()
        if args.json:
            _print_json(report)
        else:
            print_doctor(report)
        return 0

    if cmd == "fit":
        return _fit(args)
    if cmd == "predict":
        return _predict(args)
    if cmd == "plan":
        return _plan(args)
    if cmd == "leaderboard":
        return _leaderboard(args)
    if cmd == "explain":
        return _explain(args)
    print(f"unknown command {cmd!r}", file=sys.stderr)  # pragma: no cover - argparse guards
    return 2


def _fit(args: argparse.Namespace) -> int:
    import joblib

    from ._helpers import evaluate, infer_task
    from ..registry import LicenseError, ModelNotFoundError, check_license, get_model_spec
    from ..sklearn import TabTuneClassifier, TabTuneRegressor

    license_mode = "commercial" if args.commercial else "research"
    try:
        spec = get_model_spec(args.model)
        check_license(spec, license_mode)
    except (ModelNotFoundError, LicenseError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    X, y = _xy(_read(args.data), args.target)
    task = args.task or infer_task(y)
    if task not in spec.tasks:
        print(f"{spec.name} does not support {task}; supported: {list(spec.tasks)}",
              file=sys.stderr)
        return 2
    cls = TabTuneClassifier if task == "classification" else TabTuneRegressor
    make = lambda: cls(model=spec.name, tuning_strategy=args.strategy,  # noqa: E731
                       model_params=args.model_params, license_mode=license_mode)
    metrics: dict[str, Any] = {}
    if args.test_size > 0:
        from sklearn.model_selection import train_test_split

        strat = y if task == "classification" and y.value_counts().min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size,
                                                  random_state=args.seed, stratify=strat)
        est = make().fit(X_tr, y_tr)
        metrics = evaluate(est, task, X_te, y_te)
        if args.refit_full:
            est = make().fit(X, y)
    else:
        est = make().fit(X, y)
    result = {"model": spec.name, "task": task, "n_rows": len(X), "test_size": args.test_size,
              "license": spec.license.name, "commercial": spec.license.badge, "metrics": metrics}
    if args.out:
        joblib.dump(est, args.out)
        result["saved_to"] = args.out
    if args.json:
        _print_json(result)
    else:
        print(f"{spec.name} ({task}) on {len(X)} rows; licence {spec.license.name} "
              f"[commercial: {spec.license.badge}]")
        if metrics:
            print(f"hold-out metrics (test_size={args.test_size}):")
            _print_metrics(metrics)
        if args.out:
            print(f"saved model to {args.out}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    model = _load(args.model)
    if args.scale is not None or args.chunk_size is not None:
        return _predict_stream(args, model)
    frame = _read(args.data)
    X = _features(model, frame)
    if args.proba:
        if not hasattr(model, "predict_proba"):
            print("this model has no predict_proba", file=sys.stderr)
            return 2
        proba = np.asarray(model.predict_proba(X))
        classes = getattr(model, "classes_", range(proba.shape[1]))
        out = pd.DataFrame(proba, columns=[f"proba_{c}" for c in classes])
    else:
        out = pd.DataFrame({"prediction": np.asarray(model.predict(X))})
    if args.keep:
        missing = [c for c in args.keep if c not in frame.columns]
        if missing:
            raise SystemExit(f"--keep column(s) {missing} are not in {args.data}")
        out = pd.concat([frame[args.keep].reset_index(drop=True), out], axis=1)
    if args.output:
        _write(out, args.output)
        print(f"wrote {len(out)} rows to {args.output}", file=sys.stderr)
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


def _write(frame: Any, path: str) -> None:
    """Write ``frame`` as Parquet for a ``.parquet``/``.pq`` path, else CSV."""
    try:
        if path.lower().endswith((".parquet", ".pq")):
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False)
    except (OSError, ValueError, ImportError) as exc:
        raise SystemExit(f"cannot write {path}: {exc}") from exc


def _predict_stream(args: argparse.Namespace, model: Any) -> int:
    """Stream ``--data`` through a :class:`~tabtune.scale.ScaledModel` in batches."""
    from ..scale import ScaledModel
    from ._helpers import feature_names_of

    if args.proba and not hasattr(model, "predict_proba"):
        print("this model has no predict_proba", file=sys.stderr)
        return 2
    plan = args.scale if args.scale is not None else {"strategy": "full"}
    if isinstance(plan, dict):
        plan = {"strategy": "full", **plan}
    scaled = ScaledModel(model, plan=plan)
    names = feature_names_of(model)
    if names:
        from ..scale.stream import iter_frames

        head = next(iter_frames(args.data, 1), None)
        missing = [] if head is None else [n for n in names if n not in head.columns]
        if missing:
            raise SystemExit(f"data is missing feature column(s) {missing}")
    output = args.output if args.output else sys.stdout
    try:
        report = scaled.predict_stream(args.data, output,
                                       method="predict_proba" if args.proba else "predict",
                                       batch_rows=args.chunk_size, keep_columns=args.keep)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot predict {args.data}: {exc}") from exc
    print(f"wrote {report.rows} rows ({report.rows_per_second:,.0f} rows/s, "
          f"chunk_size={scaled.chunk_size_}) to {args.output or 'stdout'}", file=sys.stderr)
    return 0


def _plan(args: argparse.Namespace) -> int:
    import pandas as pd

    from ..registry import ModelNotFoundError, get_model_spec
    from ..scale import ScalePlan
    from ..scale.stream import iter_frames
    from ._helpers import infer_task

    try:
        spec = get_model_spec(args.model)
    except ModelNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        head = next(iter_frames(args.data, 1), None)
        if head is None or args.target not in head.columns:
            cols = [] if head is None else list(head.columns)
            raise SystemExit(f"no target column {args.target!r}; columns are {cols}")
        y = pd.concat(list(iter_frames(args.data, 500_000, columns=[args.target])))[args.target]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {args.data}: {exc}") from exc
    y = y[y.notna()]
    task = args.task or infer_task(y)
    overrides = {"devices": tuple(args.devices)} if args.devices else {}
    plan = ScalePlan.auto(spec.name, (len(y), head.shape[1] - 1), task, y=y,
                          **overrides)
    if args.json:
        _print_json(plan.to_dict())
    else:
        print(plan.explain())
    return 0


def _leaderboard(args: argparse.Namespace) -> int:
    import pandas as pd

    from ._helpers import leaderboard

    X, y = _xy(_read(args.data), args.target)
    result = leaderboard(X, y, args.models, task=args.task, test_size=args.test_size,
                         random_state=args.seed,
                         license_mode="commercial" if args.commercial else "research")
    if args.json:
        _print_json(result)
        return 0
    frame = pd.DataFrame(result["rows"])
    keep = [c for c in ("model", result["rank_by"], "accuracy", "log_loss", "rmse", "mae",
                        "fit_seconds", "status") if c in frame.columns]
    print(f"task={result['task']} rank_by={result['rank_by']} "
          f"(train={result['n_train']}, test={result['n_test']})")
    print(frame[keep].to_string(index=False) if len(frame) else "no models ran")
    for item in result["skipped"]:
        print(f"skipped {item['model']}: {item['reason']}", file=sys.stderr)
    return 0


def _explain(args: argparse.Namespace) -> int:
    from ._helpers import explain_rows

    model = _load(args.model)
    background = _features(model, _read(args.data))
    X = background.head(max(1, args.rows))
    out = explain_rows(model, X, background=background, top_k=args.top_k)
    if args.json:
        _print_json(out)
        return 0
    print(f"method: {out['method']}")
    for i, feats in enumerate(out["top_features"]):
        shown = ", ".join(f"{f['feature']}={f['attribution']:+.4f}" for f in feats)
        print(f"row {i}: {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
