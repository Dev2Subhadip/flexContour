"""Wide-CSV import: Frame, Time, Average, R1C1 ... RnCm.

Nothing here knows about geometry, masks or filtering. The imported values are
never modified: blanks/invalid text become NaN, exact zeros stay zero.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ID_RE = re.compile(r"^\s*R0*(\d+)\s*C0*(\d+)\s*$", re.I)
UNIT_S = {"ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0}

DEFAULT_IMPORT = dict(
    time_col=None,          # None -> guessed
    frame_col=None,
    average_col=None,
    time_mode=None,         # 'datetime' | 'elapsed'; None -> suggested, shown in the UI
    datetime_format="",     # optional strptime format
    elapsed_unit="s",
    dup_id_policy="exclude",    # 'exclude' | 'first' | 'last'
    dup_time_policy="keep",     # 'keep' | 'first' | 'last'
    order_policy="keep",        # 'keep' | 'sort' | 'drop'
)


def canon(row: int, col: int) -> str:
    return f"R{row:02d}C{col}"


def parse_id(text) -> tuple[int, int] | None:
    m = ID_RE.match(str(text))
    if not m:
        return None
    r, c = int(m[1]), int(m[2])
    return (r, c) if r >= 1 and c >= 1 else None


@dataclass
class Recording:
    path: str
    header: list[str]
    frame: np.ndarray            # source frame IDs (generated 1..n if absent)
    time_text: np.ndarray        # original time strings, untouched
    t0: pd.Timestamp | None      # first accepted timestamp (datetime mode)
    t: np.ndarray                # elapsed seconds from first accepted timestamp
    average: np.ndarray | None   # source Average column, kept for comparison only
    ids: list[str]               # canonical channel IDs, CSV order
    columns: dict[str, str]      # canonical ID -> source header text
    data: np.ndarray             # (n, len(ids)) float, NaN = missing
    report: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)  # normalization actions

    def timestamps(self, t=None) -> np.ndarray:
        """ISO timestamps for elapsed seconds t (default: the recording's own rows)."""
        t = self.t if t is None else np.asarray(t, float)
        if self.t0 is None:
            return np.array([""] * len(t), dtype=object)
        ts = self.t0 + pd.to_timedelta(np.round(t * 1000), unit="ms")
        return np.asarray(pd.DatetimeIndex(ts).strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3], dtype=object)


def read_header(path: str) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f))


def _guess(header, names):
    low = [h.strip().lower() for h in header]
    for n in names:
        if n in low:
            return header[low.index(n)]
    return None


def suggest_time_mode(path: str, time_col: str) -> str:
    head = pd.read_csv(path, dtype=str, nrows=50, keep_default_na=False, encoding="utf-8-sig")
    vals = pd.to_numeric(head.iloc[:, list(head.columns).index(time_col)], errors="coerce")
    return "elapsed" if vals.notna().all() and len(vals) else "datetime"


def read_wide_csv(path: str, options: dict | None = None) -> Recording:
    o = {**DEFAULT_IMPORT, **(options or {})}
    header = read_header(path)
    raw = pd.read_csv(path, dtype=str, header=None, skiprows=1, keep_default_na=False,
                      encoding="utf-8-sig", names=range(len(header)))
    log: list[str] = []
    warnings: list[str] = []

    time_col = o["time_col"] or _guess(header, ["time", "timestamp", "datetime", "elapsed", "elapsed time"])
    frame_col = o["frame_col"] or _guess(header, ["frame", "frame id", "index"])
    avg_col = o["average_col"] or _guess(header, ["average", "avg", "mean"])
    if time_col is None or time_col not in header:
        raise ValueError("No time column found; choose one explicitly.")
    special = {c for c in (time_col, frame_col, avg_col) if c}

    # --- channel columns -------------------------------------------------
    groups: dict[str, list[int]] = {}
    unmatched: list[str] = []
    for i, h in enumerate(header):
        if h in special:
            continue
        rc = parse_id(h)
        if rc is None:
            unmatched.append(h)
        else:
            groups.setdefault(canon(*rc), []).append(i)
    collisions = {k: [header[i] for i in v] for k, v in groups.items() if len(v) > 1}
    ids, col_idx = [], []
    for cid, idxs in groups.items():
        if len(idxs) > 1:
            if o["dup_id_policy"] == "exclude":
                warnings.append(f"Duplicate grid ID {cid} from columns {collisions[cid]}: excluded (unresolved).")
                continue
            keep = idxs[0] if o["dup_id_policy"] == "first" else idxs[-1]
            log.append(f"Duplicate grid ID {cid}: kept column #{keep + 1} '{header[keep]}' ({o['dup_id_policy']}).")
            idxs = [keep]
        ids.append(cid)
        col_idx.append(idxs[0])
    if unmatched:
        warnings.append(f"Unmatched columns ignored: {unmatched}")

    # --- time ------------------------------------------------------------
    time_text = raw[header.index(time_col)].to_numpy(dtype=object)
    mode = o["time_mode"] or suggest_time_mode(path, time_col)
    if mode == "datetime":
        ts = pd.to_datetime(pd.Series(time_text), format=o["datetime_format"] or None, errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_localize(None)
            log.append("Timezone information dropped from timestamps (wall-clock values kept).")
        ok = ts.notna().to_numpy()
        secs = (ts - ts[ok].iloc[0]).dt.total_seconds().to_numpy() if ok.any() else np.full(len(ts), np.nan)
    elif mode == "elapsed":
        num = pd.to_numeric(pd.Series(time_text), errors="coerce").to_numpy(float) * UNIT_S[o["elapsed_unit"]]
        ok = np.isfinite(num)
        secs = num
        ts = None
    else:
        raise ValueError(f"Unknown time mode {mode!r}")
    if not ok.any():
        raise ValueError(f"No valid times parsed from column '{time_col}' in {mode} mode.")

    keep = ok.copy()
    if (~ok).any():
        log.append(f"Dropped {int((~ok).sum())} row(s) with unparseable time.")
    rows = np.flatnonzero(keep)
    secs_k = secs[rows]

    d = np.diff(secs_k)
    n_dup = int(pd.Series(secs_k).duplicated().sum())
    n_back = int((d < 0).sum())
    if o["order_policy"] == "sort" and n_back:
        order = np.argsort(secs_k, kind="stable")
        rows, secs_k = rows[order], secs_k[order]
        log.append(f"Rows stably sorted by time ({n_back} backwards step(s)).")
    elif o["order_policy"] == "drop" and n_back:
        run_max = np.maximum.accumulate(secs_k)
        good = np.r_[True, secs_k[1:] >= run_max[:-1]]
        log.append(f"Dropped {int((~good).sum())} row(s) that step backwards in time.")
        rows, secs_k = rows[good], secs_k[good]
    if o["dup_time_policy"] in ("first", "last") and n_dup:
        s = pd.Series(secs_k)
        good = ~s.duplicated(keep=o["dup_time_policy"]).to_numpy()
        log.append(f"Dropped {int((~good).sum())} duplicate-timestamp row(s), kept {o['dup_time_policy']}.")
        rows, secs_k = rows[good], secs_k[good]
    if n_dup:
        warnings.append(f"{n_dup} duplicate timestamp(s) in source.")
    if n_back:
        warnings.append(f"{n_back} backwards time step(s) in source (nonmonotonic time).")

    t_first = secs_k[0]
    t = secs_k - t_first
    if mode == "elapsed" and t_first != 0:
        log.append(f"Elapsed time re-zeroed to first accepted sample (source started at {t_first:g} s).")
    t0 = ts.iloc[rows[0]] if ts is not None else None

    # --- values ----------------------------------------------------------
    block = raw.iloc[rows, col_idx] if col_idx else pd.DataFrame(index=rows)
    text = block.apply(lambda s: s.str.strip())
    num = np.array(text.apply(pd.to_numeric, errors="coerce"), dtype=float) if col_idx else np.empty((len(rows), 0))
    num[~np.isfinite(num)] = np.nan
    blank = (text == "").to_numpy() if col_idx else np.zeros_like(num, bool)
    invalid = np.isnan(num) & ~blank
    missing = {cid: int(n) for cid, n in zip(ids, np.isnan(num).sum(0)) if n}

    def numeric(colname):
        if not colname:
            return None
        return pd.to_numeric(raw.iloc[rows, header.index(colname)], errors="coerce").to_numpy(float)

    fr = numeric(frame_col)
    if fr is None or np.isnan(fr).any():
        if frame_col:
            log.append("Frame column has invalid entries; frame IDs regenerated as 1..n.")
        frame = np.arange(1, len(rows) + 1)
    else:
        frame = fr.astype(np.int64)

    dt = np.diff(t)
    pos = dt[dt > 0]
    report = dict(
        n_frames=len(rows), n_channels=len(ids), time_col=time_col, time_mode=mode,
        elapsed_unit=o["elapsed_unit"] if mode == "elapsed" else None,
        frame_col=frame_col, average_col=avg_col,
        first_time=str(time_text[rows[0]]), last_time=str(time_text[rows[-1]]),
        frame_first=int(frame[0]), frame_last=int(frame[-1]),
        frames_continuous=bool(np.all(np.diff(frame) == 1)) if len(frame) > 1 else True,
        dt_min=float(pos.min()) if len(pos) else np.nan,
        dt_median=float(np.median(pos)) if len(pos) else np.nan,
        dt_max=float(pos.max()) if len(pos) else np.nan,
        dt_mean=float(pos.mean()) if len(pos) else np.nan,
        dt_std=float(pos.std()) if len(pos) else np.nan,
        duplicate_timestamps=n_dup, backwards_steps=n_back,
        collisions=collisions, unmatched=unmatched,
        missing_by_channel=missing, n_blank=int(blank.sum()), n_invalid=int(invalid.sum()),
        warnings=warnings,
    )
    return Recording(path=str(path), header=header, frame=frame, time_text=time_text[rows], t0=t0, t=t,
                     average=numeric(avg_col), ids=ids,
                     columns={cid: header[i] for cid, i in zip(ids, col_idx)},
                     data=num, report=report, log=log)
