"""Writing results/<exp>.json deterministically.

The main JSON holds config, results, git hash and library versions, so the same config,
seed and commit give byte-identical files (test 8). The wall-clock timestamp would break
that, so it goes to a sidecar results/<exp>.provenance.json.
"""
import datetime
import hashlib
import json
import logging
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

LIBS = ("numpy", "scipy", "pandas", "scikit-learn", "pyyaml", "matplotlib")
ROOT = Path(__file__).resolve().parents[1]


def git_hash():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_fingerprint():
    """SHA-256 of every Python source and config, so a result stays tied to its code even
    when it was produced from a working tree with uncommitted edits ("-dirty" git hash)."""
    files = sorted(p for pat in ("pgrad/*.py", "experiments/**/*.py", "configs/**/*.yaml", "scripts/**/*.py")
                   for p in ROOT.glob(pat))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files}


def environment():
    return dict(python=platform.python_version(), **{lib: version(lib) for lib in LIBS})


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"not JSON serialisable: {type(x)}")


def dumps(obj):
    return json.dumps(obj, sort_keys=True, indent=1, default=_plain) + "\n"


def write_results(name, config, results, outdir=ROOT / "results", fingerprint=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    doc = dict(experiment=name, config=config, results=results,
               git=git_hash(), environment=environment())
    if fingerprint:
        doc["code_sha256"] = code_fingerprint()
    path = outdir / f"{name}.json"
    path.write_text(dumps(doc))
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    (outdir / f"{name}.provenance.json").write_text(dumps(dict(timestamp_utc=stamp)))
    return path


def get_logger(name, outdir=ROOT / "results"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fh = logging.FileHandler(Path(outdir) / f"{name}.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(fh)
    return log
