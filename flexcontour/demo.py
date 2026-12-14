"""Synthetic demo recording: a pressure hotspot moving along the strip, one missing channel (R08C2, blank),
a noisy strip meant to be masked inactive (column 3), plus a charge/discharge SOC file."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .importer import canon

DEMO_INACTIVE_COL = 3
DEMO_MISSING = "R08C2"


def demo_frames(n=600, rows=15, cols=3, dt=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    centre = 1 + (rows - 1) * t / t[-1]                 # hotspot row position, row 1 -> last row
    data = {}
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            base = 200 + 20 * c
            hot = 1500 * np.exp(-0.5 * ((r - centre) / 1.2) ** 2) * (1.0 if c == 2 else 0.6)
            y = np.round(base + hot + rng.normal(0, 5, n)).clip(0)
            if c == DEMO_INACTIVE_COL:
                y = np.round(rng.uniform(0, 3000, n))     # disconnected strip: garbage, to be masked
            data[canon(r, c).replace("R0", "R")] = y
    return t, data


def write_demo(folder) -> tuple[str, str]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t, data = demo_frames()
    df = pd.DataFrame(data)
    avg = df.mean(axis=1).round(2)
    df = df.astype("Int64").astype(str)
    df[DEMO_MISSING.replace("R0", "R")] = ""
    stamps = (pd.Timestamp("2026-01-01 08:00:00") + pd.to_timedelta(t, unit="s")).strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    df.insert(0, "Average", avg)
    df.insert(0, "Time", stamps)
    df.insert(0, "Frame", np.arange(1, len(t) + 1))
    p = folder / "demo_pressure.csv"
    df.to_csv(p, index=False)
    ts = np.arange(0, t[-1] + 1, 10.0)
    soc = np.interp(ts, [0, 250, 300, 550, t[-1]], [10, 90, 90, 20, 20])
    q = folder / "demo_soc.csv"
    pd.DataFrame(dict(Time=(pd.Timestamp("2026-01-01 08:00:00") + pd.to_timedelta(ts, unit="s")).strftime(
        "%Y-%m-%d %H:%M:%S"), SOC_percent=soc.round(3))).to_csv(q, index=False)
    return str(p), str(q)
