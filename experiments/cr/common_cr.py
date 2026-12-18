"""Shared helpers for the camera-ready checks: configs/cr, results/cr, master seed 20261115."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "rev"))
sys.path.insert(0, str(ROOT / "experiments" / "rev2"))

import yaml  # noqa: E402

from pgrad.results import write_results  # noqa: E402

RES_CR = ROOT / "results" / "cr"
MASTER_SEED = 20261115


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / "cr" / f"{name}.yaml").read_text())


def save(name, cfg, results, t_start):
    results = dict(results, wall_time_s=round(time.time() - t_start, 1))
    return write_results(name, cfg, results, outdir=RES_CR, fingerprint=True)
