"""The one calculation/mapping pipeline shared by Dashboard, Outputs and every export.

    Recording --mapping--> cell matrix --process--> Series --mask/stats--> frame state

`cfg` is a plain JSON-serialisable dict (it is the saved project).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import processing as P
from . import soc as S
from .geometry import DRAWING_DEFAULTS, MANUAL_DEFAULTS, Geometry, build_geometry
from .importer import DEFAULT_IMPORT, Recording, canon, parse_id

FIG3_MASK = ([canon(r, 1) for r in range(3, 8)] + [canon(r, 2) for r in range(6, 10)]
             + [canon(r, 3) for r in range(11, 15)])

MAP_MODES = {
    "selected": "Selected time",
    "max": "Per-sensor maximum over the window",
    "mean": "Per-sensor time average over the window",
    "peak": "Snapshot at peak of active-sensor mean",
}


UNPROCESSED = "UNPROCESSED (processing settings invalid)"


def blockers(an: "Analysis", source: str = "processed") -> list[str]:
    """Reasons the analysis must not be exported or animated as it stands (user-facing)."""
    out = []
    if source != "raw" and an.proc_error:
        out.append("Processing settings are invalid, so there is no processed data: " + an.proc_error)
    if len(an.rec.t) > 1 and np.any(np.diff(an.rec.t) < 0):
        out.append("Time steps backwards in this recording. Choose 'sort rows by time' or 'drop out-of-order rows' "
                   "on the Input tab; windows and playback need increasing time.")
    w0, w1 = an.cfg["view"]["window"]
    if w0 is not None and w1 is not None and w0 >= w1:
        out.append(f"Analysis start ({w0:g} s) must be before analysis end ({w1:g} s); the window is empty.")
    return out


def default_cfg() -> dict:
    return dict(
        version=1,
        source=None,                       # dict(path, size, mtime, sha256)
        imp=copy.deepcopy(DEFAULT_IMPORT),
        grid=dict(rows=15, cols=3, overrides={}),     # overrides: cell id -> channel id ('' = unmapped)
        mask=None,                         # list of active cell ids; None = all active
        geom=dict(mode="drawing", routing="bend90", drawing=copy.deepcopy(DRAWING_DEFAULTS),
                  manual=copy.deepcopy(MANUAL_DEFAULTS)),
        display=dict(rotation=0, mirror=False, label_first="ABB", label_last="CBB", zoom=7.0, exaggerate=1.0,
                     show_ids=False, show_tail=False),
        proc=copy.deepcopy(P.DEFAULT_PROC),
        view=dict(window=[None, None], map_mode="selected", smooth=False, source="processed",
                  fixed_limits=False, vmin=0.0, vmax=1.0, bands=12, selected=None, idx=0),
        soc=copy.deepcopy(S.DEFAULT_SOC),
        log=[],
    )


def grid_cells(rows: int, cols: int) -> list[str]:
    return [canon(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)]


def resolve_mapping(cells, channel_ids, overrides):
    """cell -> channel id (or None). Default is by header ID; overrides rewire explicitly."""
    have = set(channel_ids)
    mapping = {}
    for c in cells:
        if c in overrides:
            mapping[c] = overrides[c] if overrides[c] in have else None
        else:
            mapping[c] = c if c in have else None
    used = [v for v in mapping.values() if v]
    report = dict(
        missing_cells=[c for c, v in mapping.items() if v is None],
        unused_channels=[c for c in channel_ids if c not in used],
        shared_channels=sorted({v for v in used if used.count(v) > 1}),
        overridden={c: v for c, v in overrides.items() if c in mapping and v != c},
    )
    return mapping, report


def cell_matrix(rec: Recording, mapping: dict, cells) -> np.ndarray:
    V = np.full((len(rec.t), len(cells)), np.nan)
    pos = {cid: i for i, cid in enumerate(rec.ids)}
    for j, c in enumerate(cells):
        if mapping[c] is not None:
            V[:, j] = rec.data[:, pos[mapping[c]]]
    return V


@dataclass
class Analysis:
    rec: Recording
    cfg: dict
    cells: list[str]
    mapping: dict
    map_report: dict
    geom: Geometry
    active: np.ndarray
    raw: P.Series
    proc: P.Series
    proc_error: str | None = None
    soc_src: tuple | None = None          # (soc_t, soc_percent) on the pressure clock
    _cache: dict = field(default_factory=dict)

    def series(self, source: str) -> P.Series:
        return self.raw if source == "raw" else self.proc

    def mean(self, source: str):
        key = ("mean", source)
        if key not in self._cache:
            self._cache[key] = P.active_mean(self.series(source).values, self.active)
        return self._cache[key]

    def window(self, source: str):
        s = self.series(source)
        w0, w1 = self.cfg["view"]["window"]
        lo, hi = (float(s.t[0]), float(s.t[-1])) if len(s.t) else (0.0, 0.0)
        return (lo if w0 is None else max(lo, float(w0)), hi if w1 is None else min(hi, float(w1)))

    def soc(self, source: str):
        """SOC (percent) aligned to the series' timestamps, or None."""
        if self.soc_src is None:
            return None
        key = ("soc", source)
        if key not in self._cache:
            self._cache[key] = S.align(self.series(source).t, *self.soc_src, self.cfg["soc"]["max_gap_s"])
        return self._cache[key]

    def frame_id(self, source: str, i: int):
        s = self.series(source)
        return int(self.rec.frame[s.src[i]]) if s.src[i] >= 0 else None

    def timestamp(self, source: str, i: int) -> str:
        return str(self.rec.timestamps(self.series(source).t[i:i + 1])[0])


def build(rec: Recording, cfg: dict, soc_src=None) -> Analysis:
    cells = grid_cells(cfg["grid"]["rows"], cfg["grid"]["cols"])
    mapping, report = resolve_mapping(cells, rec.ids, cfg["grid"].get("overrides", {}))
    V = cell_matrix(rec, mapping, cells)
    gap = cfg["proc"].get("gap_factor", P.DEFAULT_PROC["gap_factor"])
    raw = P.raw_series(rec.t, V, gap)
    err = None
    try:
        proc = P.process(rec.t, V, cfg["proc"])
    except P.ProcError as e:        # invalid setting: show the message, fall back to unprocessed data
        err = str(e)
        proc = P.raw_series(rec.t, V, gap)
        proc.label = UNPROCESSED            # never call these values "processed", on screen or in a file
        proc.steps = ["PROCESSING NOT APPLIED (invalid settings) - showing imported values"]
    mask = cfg.get("mask")
    active = np.ones(len(cells), bool) if mask is None else np.isin(cells, list(mask))
    return Analysis(rec, cfg, cells, mapping, report, build_geometry(cfg["grid"], cfg["geom"]),
                    active, raw, proc, err, soc_src)


# --- frame state (what a map shows) -------------------------------------------
def frame_state(an: Analysis, source: str, idx: int) -> dict:
    """State of one sample: the single source for dashboard, playback and exported frames."""
    s = an.series(source)
    mean, cnt, exp = an.mean(source)
    idx = int(np.clip(idx, 0, len(s.t) - 1))
    vals = np.where(an.active, s.values[idx], np.nan)
    return dict(idx=idx, t=float(s.t[idx]), timestamp=an.timestamp(source, idx), frame=an.frame_id(source, idx),
                values=vals, mean=float(mean[idx]), valid=int(cnt[idx]), expected=exp, unit=s.unit, source=s.label)


def map_state(an: Analysis, source: str, mode: str, idx: int) -> dict:
    """Values for a map mode. Inactive cells are NaN; every mode uses the same series and mask."""
    s = an.series(source)
    t0, t1 = an.window(source)
    if mode == "selected":
        st = frame_state(an, source, idx)
        st["title"] = f"{MAP_MODES[mode]}: t = {st['t']:.3f} s"
        return st
    mean, _, exp = an.mean(source)
    if mode == "peak":
        i = P.peak_index(s.t, mean, t0, t1)
        if i is None:
            return dict(values=np.full(len(an.cells), np.nan), title=f"{MAP_MODES[mode]}: no valid data in window",
                        unit=s.unit, source=s.label, mean=np.nan, valid=0, expected=exp, idx=None)
        st = frame_state(an, source, i)
        st["title"] = f"{MAP_MODES[mode]}: t = {st['t']:.3f} s"
        return st
    ws = P.window_stats(s.t, s.values, t0, t1)
    vals = np.where(an.active, ws[mode], np.nan)
    fin = np.isfinite(vals)
    extra = " (each sensor's own maximum; times differ)" if mode == "max" else " (arithmetic mean of valid samples)"
    return dict(values=vals, title=f"{MAP_MODES[mode]}{extra}: {t0:.1f}-{t1:.1f} s", unit=s.unit, source=s.label,
                mean=float(vals[fin].mean()) if fin.any() else np.nan, valid=int(fin.sum()), expected=exp,
                idx=None, stats=ws)


def color_limits(an: Analysis, source: str) -> tuple[float, float]:
    """Fixed limits when configured, else min/max of active valid values over the analysis window."""
    v = an.cfg["view"]
    if v["fixed_limits"] and v["vmax"] > v["vmin"]:
        return float(v["vmin"]), float(v["vmax"])
    s = an.series(source)
    t0, t1 = an.window(source)
    W = s.values[P.window_mask(s.t, t0, t1)][:, an.active]
    if not np.isfinite(W).any():
        return 0.0, 1.0
    lo, hi = float(np.nanmin(W)), float(np.nanmax(W))
    return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)


def hotspots(an: Analysis, source: str, top: int = 10) -> list[dict]:
    """Highest per-sensor maxima in the window among active cells."""
    s = an.series(source)
    ws = P.window_stats(s.t, s.values, *an.window(source))
    mx = np.where(an.active, ws["max"], np.nan)
    order = [i for i in np.argsort(-np.nan_to_num(mx, nan=-np.inf)) if np.isfinite(mx[i])][:top]
    ts = an.rec.timestamps(ws["t_max"][order]) if order else []
    return [dict(cell=an.cells[i], pressure=float(mx[i]), unit=s.unit, time_s=float(ws["t_max"][i]),
                 timestamp=str(ts[k])) for k, i in enumerate(order)]
