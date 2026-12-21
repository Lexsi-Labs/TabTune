"""Regenerate scale_plans_golden.json: default ScalePlan.auto decisions of the 0.2.4 planner.

Usage (from the root of a 0.2.4 checkout): PYTHONPATH=. python tests/data/make_scale_plans_golden.py
The file pins every registry model's default plan on a fixed 16 GB CPU so that
``tests/test_scale_planner.py`` can check that a release changes default plans only
where it says so.
"""
import json
import sys
from pathlib import Path

from tabtune.registry import list_model_names
from tabtune.scale import Hardware, ScalePlan

NS = (5_000, 200_000, 1_000_000)
RS = (None, 1_000, 3_000)
TASKS = ("classification", "regression")


def plan_record(plan) -> list:
    d = plan.to_dict()
    return [d["strategy"], d["strategy_params"], d["features"], d["feature_params"], d["classes"],
            d["class_params"], d["chunk_size"], d["precision"], d["devices"], d["context_cache"],
            d["limits"]["row_budget"]]


def dump() -> dict:
    cpu = Hardware.cpu(memory_gb=16)
    out = {}
    for name in sorted(list_model_names()):
        for task in TASKS:
            for n in NS:
                for R in RS:
                    kw = {} if R is None else {"max_context_rows": R}
                    plan = ScalePlan.auto(name, (n, 20), task, cpu,
                                          n_classes=3 if task == "classification" else None, **kw)
                    out[f"{name}|{task}|{n}|{R}"] = plan_record(plan)
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name(
        "scale_plans_golden.json")
    with open(target, "w") as fh:
        fh.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}"
                                    for k, v in sorted(dump().items())) + "\n}\n")
