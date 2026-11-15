"""Shared helpers for experiment scripts: config loading, seeds, checkpoints."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


def child_seeds(seed, k):
    return np.random.SeedSequence(seed).spawn(k)


def checkpoint(name, payload):
    path = ROOT / "results" / f"{name}.checkpoint.json"
    path.write_text(json.dumps(payload, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
