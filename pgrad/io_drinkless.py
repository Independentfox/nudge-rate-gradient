"""Drink Less MRT loader: arrays (I, A, P, Y, meta); no analysis inside."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "drinkless"
ARMS = {1: "standard", 2: "mrt", 3: "none"}


def _read(letter):
    return list(pyreadr.read_r(RAW / f"FINAL Dataset_{letter}.rds", encoding="latin1").values())[0]


def load_mrt(outcome="primary_outcome"):
    """Dataset A as (n, 30) arrays. A = any notification; K = arm index
    (0 none, 1 standard 'Y', 2 new 'X'); P = 0.6; Q = (0.4, 0.3, 0.3)."""
    df = _read("A").sort_values(["ID", "days_since_download"])
    ids = df.ID.unique()
    T = int(df.days_since_download.max())
    assert len(df) == len(ids) * T
    shape = (len(ids), T)
    A = df.treatment.to_numpy(float).reshape(shape)
    K = df.subversion.map({"Z": 0, "Y": 1, "X": 2}).to_numpy(int).reshape(shape)
    Y = df[outcome].to_numpy(float).reshape(shape)
    I = np.ones(shape)
    meta = dict(ids=ids, T=T, outcome=outcome, Q=np.array([0.4, 0.3, 0.3]),
                day=df.days_since_download.to_numpy(int).reshape(shape),
                frame=df)
    return I, A, np.full(shape, 0.6), Y, meta


def load_sessions():
    """Dataset C with local (Europe/London) session times and arm labels."""
    df = _read("C").copy()
    for col in ("screen_view", "Download_at"):
        df[col + "_local"] = (pd.to_datetime(df[col], unit="s", utc=True)
                              .dt.tz_convert("Europe/London"))
    df["arm"] = df.trialVersion.map(ARMS)
    return df


def arm_ids():
    d = _read("D")
    return {ARMS[v]: d.ID[d.trialVersion == v].to_numpy() for v in ARMS}, d


def daily_from_sessions(sessions, ids, T=30):
    """Per person-day outcomes from session starts, for the given IDs (rows in order):
    eve = any session 20:00-20:59 local, anyday = any session that day,
    before8 = any session before 20:00. Day index is Dataset C's days_since_download,
    which reproduces Dataset A's primary_outcome exactly for MRT persons."""
    idx = {i: k for k, i in enumerate(ids)}
    out = {k: np.zeros((len(ids), T)) for k in ("eve", "anyday", "before8")}
    s = sessions[sessions.ID.isin(idx)]
    day = s.days_since_download.astype(int).to_numpy()
    ok = (day >= 1) & (day <= T)
    r, c = s.ID.map(idx).to_numpy()[ok], day[ok] - 1
    h = s.screen_view_local.dt.hour.to_numpy()[ok]
    out["anyday"][r, c] = 1
    out["eve"][r[h == 20], c[h == 20]] = 1
    out["before8"][r[h < 20], c[h < 20]] = 1
    return out
