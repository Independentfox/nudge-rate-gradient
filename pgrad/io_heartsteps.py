"""HeartSteps V1 loader (github.com/klasnja/HeartStepsV1, CC BY 4.0): (I, A, P, Y, meta).

Decision points indexed by decision.index.nogap (travel days excluded), restricted to
0..209 (study day <= 42, 5 decisions a day). I = avail; A = send (randomised with
probability 0.6 when available); persons with fewer decisions are padded with I = 0 and
missing outcomes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "heartsteps" / "data_files"
T_MAX = 210
P_SEND = 0.6


def load_suggestions():
    d = pd.read_csv(RAW / "suggestions.csv", low_memory=False)
    d = d[d["decision.index.nogap"].notna()].copy()
    d["t"] = d["decision.index.nogap"].astype(int)
    return d[d.t < T_MAX]


def _grid(d, values, fill):
    users = np.sort(d["user.index"].unique())
    out = np.full((len(users), T_MAX), fill, dtype=float)
    r = np.searchsorted(users, d["user.index"].to_numpy())
    out[r, d.t.to_numpy()] = values
    return out, users


def load(outcome="log_steps30"):
    """outcome: log_steps30 (log(jbsteps30.zero + 0.5), primary), log_steps30_na (NA kept),
    avail (availability as an outcome), log_steps30_120 (steps 30-120 min after)."""
    d = load_suggestions()
    I, users = _grid(d, d.avail.astype(float).to_numpy(), 0.0)
    A, _ = _grid(d, (d.send == True).astype(float).to_numpy(), 0.0)  # noqa: E712
    A = A * I
    if outcome == "log_steps30":
        y = np.log(d["jbsteps30.zero"].to_numpy() + 0.5)
    elif outcome == "log_steps30_na":
        y = np.log(d["jbsteps30"].to_numpy() + 0.5)
    elif outcome == "avail":
        y = d.avail.astype(float).to_numpy()
    elif outcome == "log_steps30_120":
        y = np.log(np.clip(d["jbsteps120.zero"].to_numpy() - d["jbsteps30.zero"].to_numpy(), 0, None) + 0.5)
    else:
        raise ValueError(outcome)
    Y, _ = _grid(d, y, np.nan)
    observed = _grid(d, np.ones(len(d)), 0.0)[0] == 1
    meta = dict(users=users, T=T_MAX, outcome=outcome, observed=observed,
                n_deviations=int(((d.send == True) & (d.avail == False)).sum()))  # noqa: E712
    return I, A, np.full(I.shape, P_SEND), Y, meta
