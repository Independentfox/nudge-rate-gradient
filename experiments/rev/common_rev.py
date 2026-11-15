"""Shared helpers for revision experiments: configs/rev, results/rev, master seed 20261115."""
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pgrad.results import write_results  # noqa: E402

RES_REV = ROOT / "results" / "rev"
MASTER_SEED = 20261115


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / "rev" / f"{name}.yaml").read_text())


def seeds(k, seed=MASTER_SEED):
    """Child seeds in a fixed order: SeedSequence(seed).spawn(k)."""
    return np.random.SeedSequence(seed).spawn(k)


def save(name, cfg, results, t_start):
    results = dict(results, wall_time_s=round(time.time() - t_start, 1))
    return write_results(name, cfg, results, outdir=RES_REV, fingerprint=True)


EXP_INDEX = dict(expA=0, expB=1, expC=2, expD=3, expE=4, expF=5)


def exp_seed(exp):
    """The experiment's own SeedSequence: SeedSequence(20261115).spawn(6)[EXP_INDEX[exp]]."""
    return seeds(6)[EXP_INDEX[exp]]
