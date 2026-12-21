"""Smoke-run the weight-free examples as subprocesses (slow; CPU only, no weight downloads)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[1]
# Examples that need no model download (24_finetune_effect.py downloads weights).
EXAMPLES = [
    "16_sklearn_and_adapters.py",
    "22_explain.py",
    "23_scale_engine.py",
    "26_survival.py",
]


@pytest.mark.parametrize("script", EXAMPLES)
def test_example_runs(script):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, str(ROOT / "examples" / script)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
