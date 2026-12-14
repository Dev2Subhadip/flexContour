"""Optional cell state-of-charge (SOC) versus time, aligned to pressure timestamps."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .importer import UNIT_S
from .processing import interp_nan

DEFAULT_SOC = dict(
    path=None, time_col=None, soc_col=None,
    time_mode="datetime",     # 'datetime' | 'elapsed'
    elapsed_unit="s",
    scale="percent",          # 'percent' | 'fraction' (fraction is multiplied by 100)
    offset_s=0.0,             # added to SOC time before alignment
    max_gap_s=60.0,           # SOC is not interpolated across anchors further apart than this
    rest_eps=0.0,             # |dSOC| per sample (percent) at or below this is 'rest'
)


def read_soc(cfg: dict, pressure_t0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (soc elapsed seconds on the pressure clock, SOC in percent), sorted by time, NaNs dropped."""
    df = pd.read_csv(cfg["path"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
    val = pd.to_numeric(df[cfg["soc_col"]], errors="coerce").to_numpy(float)
    if cfg["scale"] == "fraction":
        val = val * 100.0
    if cfg["time_mode"] == "datetime":
        if pressure_t0 is None:
            raise ValueError("SOC uses timestamps but the pressure recording uses elapsed time; "
                             "choose elapsed mode for SOC and set the offset.")
        ts = pd.to_datetime(df[cfg["time_col"]], errors="coerce")
        tt = (ts - pressure_t0).dt.total_seconds().to_numpy(float)
    else:
        tt = pd.to_numeric(df[cfg["time_col"]], errors="coerce").to_numpy(float) * UNIT_S[cfg["elapsed_unit"]]
    tt = tt + float(cfg["offset_s"])
    ok = np.isfinite(tt) & np.isfinite(val)
    tt, val = tt[ok], val[ok]
    order = np.argsort(tt, kind="stable")
    tt, val = tt[order], val[order]
    keep = np.r_[True, np.diff(tt) > 0]          # first of any duplicate SOC time
    return tt[keep], val[keep]


def align(t, soc_t, soc_v, max_gap_s: float) -> np.ndarray:
    """SOC at pressure times t by linear time interpolation.
    Missing outside the SOC time range and between anchors more than max_gap_s apart
    (a pressure time exactly on an anchor is always valid)."""
    t = np.asarray(t, float)
    if len(soc_t) == 0:
        return np.full(len(t), np.nan)
    out = interp_nan(t, soc_t, soc_v)
    if len(soc_t) > 1:
        j = np.clip(np.searchsorted(soc_t, t, side="right") - 1, 0, len(soc_t) - 2)
        gap = soc_t[j + 1] - soc_t[j]
        on_anchor = (t == soc_t[j]) | (t == soc_t[j + 1])
        out[(gap > max_gap_s) & ~on_anchor] = np.nan
    return out


def direction(soc: np.ndarray, eps: float = 0.0):
    """Label each sample 'charge' / 'discharge' / 'rest' / '' (no SOC) in acquisition order and number the
    consecutive runs, so repeated SOC values on different passes stay on separate paths."""
    n = len(soc)
    lab = np.full(n, "", dtype=object)
    fin = np.flatnonzero(np.isfinite(soc))
    if len(fin) > 1:
        d = np.diff(soc[fin])
        l = np.where(d > eps, "charge", np.where(d < -eps, "discharge", "rest"))
        lab[fin[1:]] = l
        lab[fin[0]] = l[0]
    elif len(fin) == 1:
        lab[fin[0]] = "rest"
    run = np.r_[0, np.cumsum(lab[1:] != lab[:-1])] if n else np.zeros(0, int)
    return lab, run
