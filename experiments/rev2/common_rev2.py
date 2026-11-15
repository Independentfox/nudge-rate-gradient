"""Shared helpers for the final-pass diagnostics: configs/rev2, results/rev2, master seed 20261115."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "rev"))

import yaml  # noqa: E402

from pgrad.results import write_results  # noqa: E402

RES_REV2 = ROOT / "results" / "rev2"
MASTER_SEED = 20261115


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / "rev2" / f"{name}.yaml").read_text())


def save(name, cfg, results, t_start):
    results = dict(results, wall_time_s=round(time.time() - t_start, 1))
    return write_results(name, cfg, results, outdir=RES_REV2, fingerprint=True)
