"""Numerical processing: segments, resampling, filtering, downsampling, statistics.

Everything operates on (t, V) with V shaped (samples, cells) and NaN = missing.
The imported data is never altered; each function returns new arrays.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

DEFAULT_PROC = dict(
    gap_factor=2.5,      # dt > gap_factor x median dt is a gap (segment break), never filled
    jitter_tol=0.01,     # relative dt deviation above which time is treated as non-uniform
    resample=dict(mode="auto", rate_hz=None),      # 'auto' | 'on' | 'off'; None -> 1 / median dt
    filter=dict(kind="none", cutoff_hz=0.05, order=4, ripple_db=1.0, zero_phase=True),
    down=dict(kind="none", factor=2, rate_hz=None),  # 'none' | 'factor' | 'rate'
    cal=dict(unit="", scale=1.0, offset=0.0),        # value = raw * scale + offset; unit '' -> raw units
    order="calibrate_first",                         # or 'filter_first'
    baseline=None,                                   # [t0, t1] seconds, subtract per-cell window mean
)

RAW_UNITS = "raw units"


class ProcError(ValueError):
    """A processing setting is invalid for this recording (message is user-facing)."""


@dataclass
class Series:
    t: np.ndarray            # elapsed seconds
    values: np.ndarray       # (m, cells)
    seg: np.ndarray          # segment index per sample
    src: np.ndarray          # index of the source row, or -1 when resampled
    unit: str = RAW_UNITS
    fs: float | None = None  # uniform sample rate when one applies
    steps: list[str] = field(default_factory=list)      # operations actually performed, in order
    warnings: list[str] = field(default_factory=list)
    label: str = "raw"


def unit_label(cal: dict) -> str:
    return cal.get("unit", "").strip() or RAW_UNITS


# --- time base ---------------------------------------------------------------
def segments(t: np.ndarray, gap_factor: float) -> np.ndarray:
    """Segment index per sample; a new segment starts after a gap or a non-increasing step."""
    if len(t) < 2:
        return np.zeros(len(t), int)
    dt = np.diff(t)
    pos = dt[dt > 0]
    med = np.median(pos) if len(pos) else np.inf
    return np.r_[0, np.cumsum((dt > gap_factor * med) | (dt <= 0))]


def sampling_stats(t: np.ndarray, gap_factor: float) -> dict:
    dt = np.diff(t)
    pos = dt[dt > 0]
    if not len(pos):
        return dict(n=len(t), dt_median=np.nan, dt_min=np.nan, dt_max=np.nan, dt_std=np.nan, jitter=np.nan,
                    n_gaps=0, n_nonincreasing=int((dt <= 0).sum()), gaps=[], n_segments=1, fs=np.nan)
    med = float(np.median(pos))
    gap = dt > gap_factor * med
    inside = dt[(dt > 0) & ~gap]
    gi = np.flatnonzero(gap)
    return dict(
        n=len(t), dt_median=med, dt_min=float(inside.min()) if len(inside) else np.nan,
        dt_max=float(inside.max()) if len(inside) else np.nan,
        dt_std=float(inside.std()) if len(inside) else np.nan,
        jitter=float(np.abs(inside - med).max() / med) if len(inside) else 0.0,
        n_gaps=int(gap.sum()), n_nonincreasing=int((dt <= 0).sum()),
        gaps=[dict(start_s=float(t[i]), end_s=float(t[i + 1]), duration_s=float(dt[i])) for i in gi],
        n_segments=int(gap.sum() + (dt <= 0).sum() + 1), fs=float(f"{1.0 / med:.9g}"),
    )


def interp_nan(xq, xp, fp):
    """Linear interpolation of fp (n[, k]) at xq. NaN endpoints give NaN except exactly on a valid sample.
    Outside [xp[0], xp[-1]] the result is NaN (no extrapolation)."""
    xq, xp, fp = np.asarray(xq, float), np.asarray(xp, float), np.asarray(fp, float)
    if len(xp) == 1:
        hit = xq == xp[0]
        out = np.full((len(xq),) + fp.shape[1:], np.nan)
        out[hit] = fp[0]
        return out
    j = np.clip(np.searchsorted(xp, xq, side="right") - 1, 0, len(xp) - 2)
    w = (xq - xp[j]) / (xp[j + 1] - xp[j])
    wb = w.reshape((-1,) + (1,) * (fp.ndim - 1))
    a, b = fp[j], fp[j + 1]
    out = np.where(wb == 0, a, np.where(wb == 1, b, a * (1 - wb) + b * wb))
    out[(w < 0) | (w > 1)] = np.nan
    return out


def resample_uniform(t, V, seg, fs):
    """Linear resampling onto t_start + k/fs inside each segment. Gaps stay gaps."""
    T, O, S = [], [], []
    for s in np.unique(seg):
        m = seg == s
        ts = t[m]
        n = int(np.floor((ts[-1] - ts[0]) * fs + 1e-9)) + 1
        grid = np.minimum(ts[0] + np.arange(n) / fs, ts[-1])   # guard float round-off at the segment end
        T.append(grid)
        O.append(interp_nan(grid, ts, V[m]))
        S.append(np.full(n, s))
    return np.concatenate(T), np.vstack(O), np.concatenate(S)


# --- filters -----------------------------------------------------------------
def design_lowpass(kind: str, cutoff_hz: float, order: int, ripple_db: float, fs: float):
    nyq = fs / 2
    if not np.isfinite(cutoff_hz) or cutoff_hz <= 0 or cutoff_hz >= nyq:
        raise ProcError(f"Cutoff {cutoff_hz:g} Hz must be above 0 and below the Nyquist frequency "
                        f"{nyq:g} Hz (sample rate {fs:g} Hz).")
    if int(order) != order or not 1 <= order <= 12:
        raise ProcError("Filter order must be an integer from 1 to 12.")
    if kind == "butter":
        return signal.butter(int(order), cutoff_hz, btype="low", fs=fs, output="sos")
    if kind == "cheby1":
        if not ripple_db > 0:
            raise ProcError("Chebyshev ripple must be greater than 0 dB.")
        return signal.cheby1(int(order), ripple_db, cutoff_hz, btype="low", fs=fs, output="sos")
    raise ProcError(f"Unsupported filter type {kind!r}.")


def min_len_zero_phase(sos) -> int:
    """Shortest run sosfiltfilt accepts with its default padding (len must exceed padlen)."""
    ntaps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * ntaps + 1


def filter_runs(V, seg, sos, zero_phase=True):
    """Filter each contiguous finite run of each cell inside each segment.
    Runs too short for zero-phase filtering become NaN. Returns (out, n_short_runs)."""
    minlen = min_len_zero_phase(sos) if zero_phase else 1
    zi = None if zero_phase else signal.sosfilt_zi(sos)

    def f(x):
        if zero_phase:
            return signal.sosfiltfilt(sos, x, axis=0)
        z = zi[:, :, None] * x[0][None, None, :] if x.ndim == 2 else zi * x[0]
        return signal.sosfilt(sos, x, axis=0, zi=z)[0]

    out = np.full(V.shape, np.nan)
    short = 0
    bounds = np.flatnonzero(np.diff(seg)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(seg)]):
        blk = V[a:b]
        fin = np.isfinite(blk)
        full = fin.all(0)
        if full.any():
            if b - a >= minlen:
                out[a:b, full] = f(blk[:, full])
            else:
                short += int(full.sum())
        for c in np.flatnonzero(~full & fin.any(0)):
            edges = np.flatnonzero(np.diff(np.r_[0, fin[:, c].astype(int), 0]))
            for i, j in zip(edges[::2], edges[1::2]):
                if j - i >= minlen:
                    out[a + i:a + j, c] = f(blk[i:j, c])
                else:
                    short += 1
    return out, short


def downsample(t, V, seg, src, fs, q: int):
    """Anti-alias (8th-order Chebyshev I at 0.8 x new Nyquist, zero-phase) then keep every q-th sample."""
    sos = signal.cheby1(8, 0.05, 0.8 * (fs / 2) / q, btype="low", fs=fs, output="sos")
    F, short = filter_runs(V, seg, sos, zero_phase=True)
    keep = np.zeros(len(t), bool)
    bounds = np.flatnonzero(np.diff(seg)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(seg)]):
        keep[a:b:q] = True
    return t[keep], F[keep], seg[keep], src[keep], short


# --- pipeline ----------------------------------------------------------------
def raw_series(t, V, gap_factor) -> Series:
    return Series(t=t, values=V, seg=segments(t, gap_factor), src=np.arange(len(t)), label="raw",
                  steps=["imported values, no processing"])


def process(t, V, settings: dict) -> Series:
    p = copy.deepcopy(DEFAULT_PROC)
    for k, v in (settings or {}).items():
        p[k] = {**p[k], **v} if isinstance(p[k], dict) and isinstance(v, dict) else v
    steps, warns = [], []
    seg = segments(t, p["gap_factor"])
    st = sampling_stats(t, p["gap_factor"])
    src = np.arange(len(t))
    V = np.array(V, float)
    t = np.array(t, float)
    cal, flt, dwn = p["cal"], p["filter"], p["down"]
    unit = unit_label(cal)
    if (cal["scale"] != 1 or cal["offset"] != 0) and unit == RAW_UNITS:
        raise ProcError("A conversion (scale/offset) is configured without a unit name; declare the pressure unit.")
    needs_uniform = flt["kind"] != "none" or dwn["kind"] != "none"
    nonuniform = st["jitter"] > p["jitter_tol"]
    fs = st["fs"]
    if st["n_gaps"]:
        steps.append(f"{st['n_gaps']} gap(s) longer than {p['gap_factor']:g} x median dt kept as gaps "
                     f"({st['n_segments']} segments)")

    mode = p["resample"]["mode"]
    if mode == "on" or (mode == "auto" and needs_uniform and nonuniform):
        fs = float(p["resample"]["rate_hz"] or st["fs"])
        if not fs > 0:
            raise ProcError("Resampling rate must be positive.")
        t, V, seg = resample_uniform(t, V, seg, fs)
        src = np.full(len(t), -1)
        steps.append(f"resampled to uniform {fs:g} Hz by linear interpolation inside each segment "
                     f"(gap rule: dt > {p['gap_factor']:g} x median {st['dt_median']:.4g} s is not bridged; "
                     f"source jitter {st['jitter'] * 100:.2g}%)")
    elif needs_uniform and nonuniform:
        raise ProcError(f"Time base is non-uniform (jitter {st['jitter'] * 100:.3g}% > tolerance "
                        f"{p['jitter_tol'] * 100:g}%); enable resampling before filtering or downsampling.")

    def calibrate(X):
        if cal["scale"] != 1 or cal["offset"] != 0:
            steps.append(f"calibrated: value = raw x {cal['scale']:g} + {cal['offset']:g} [{unit}]")
            return X * cal["scale"] + cal["offset"]
        if unit != RAW_UNITS:
            steps.append(f"units declared as {unit} (no conversion)")
        return X

    if p["order"] == "calibrate_first":
        V = calibrate(V)
    if flt["kind"] != "none":
        sos = design_lowpass(flt["kind"], flt["cutoff_hz"], flt["order"], flt["ripple_db"], fs)
        V, short = filter_runs(V, seg, sos, flt["zero_phase"])
        name = "Butterworth" if flt["kind"] == "butter" else f"Chebyshev I ({flt['ripple_db']:g} dB ripple)"
        steps.append(f"{name} low-pass, cutoff {flt['cutoff_hz']:g} Hz, order {int(flt['order'])}, "
                     + ("zero-phase (sosfiltfilt)" if flt["zero_phase"] else "causal (sosfilt)")
                     + f" at {fs:g} Hz")
        if short:
            warns.append(f"{short} run(s) shorter than {min_len_zero_phase(sos)} samples could not be "
                         "zero-phase filtered and are missing in the processed data.")
    if dwn["kind"] != "none":
        if dwn["kind"] == "factor":
            q = dwn["factor"]
        else:
            if not dwn["rate_hz"] or dwn["rate_hz"] <= 0:
                raise ProcError("Downsampling output rate must be positive.")
            q = fs / dwn["rate_hz"]
            if abs(q - round(q)) > 1e-6 * max(q, 1):
                raise ProcError(f"Output rate {dwn['rate_hz']:g} Hz is not an integer division of {fs:g} Hz; "
                                f"nearest options: {fs / max(np.floor(q), 1):g} or {fs / np.ceil(q):g} Hz.")
            q = round(q)
        if int(q) != q or q < 1:
            raise ProcError("Downsampling factor must be a positive integer.")
        q = int(q)
        if q > 1:
            t, V, seg, src, short = downsample(t, V, seg, src, fs, q)
            steps.append(f"anti-alias low-pass (Chebyshev I order 8, {0.8 * fs / 2 / q:g} Hz, zero-phase) "
                         f"then every {q}th sample kept: {fs:g} -> {fs / q:g} Hz")
            fs = fs / q
            if short:
                warns.append(f"{short} run(s) too short for the anti-alias filter are missing after downsampling.")
    if p["order"] != "calibrate_first":
        V = calibrate(V)
    if p["baseline"]:
        b0, b1 = p["baseline"]
        sel = (t >= b0) & (t <= b1)
        n = np.isfinite(V[sel]).sum(0)
        base = np.where(n > 0, np.nansum(V[sel], 0) / np.maximum(n, 1), np.nan)
        V = V - base
        steps.append(f"baseline subtracted: per-cell mean of valid samples in {b0:g}-{b1:g} s")
        if (n == 0).any():
            warns.append(f"{int((n == 0).sum())} cell(s) have no valid baseline samples and are missing.")
    if not steps:
        steps.append("no processing (identical to imported values)")
    return Series(t=t, values=V, seg=seg, src=src, unit=unit, fs=fs if np.isfinite(fs) else None,
                  steps=steps, warnings=warns, label="processed")


def mode_summary(s: Series) -> str:
    return "; ".join(s.steps)


# --- statistics ----------------------------------------------------------------
def active_mean(V, active):
    """Per-sample arithmetic mean of finite values among active cells.
    Returns (mean, valid_count, expected_active). No valid cell -> NaN."""
    A = V[:, np.asarray(active, bool)]
    cnt = np.isfinite(A).sum(1)
    mean = np.where(cnt > 0, np.nansum(A, 1) / np.maximum(cnt, 1), np.nan)
    return mean, cnt, int(np.sum(active))


def window_mask(t, t0, t1):
    return (t >= t0) & (t <= t1)


def window_stats(t, V, t0, t1) -> dict:
    """Per-cell statistics over valid samples in [t0, t1]."""
    sel = window_mask(t, t0, t1)
    W, tw = V[sel], t[sel]
    k = V.shape[1]
    cnt = np.isfinite(W).sum(0)
    mean = np.where(cnt > 0, np.nansum(W, 0) / np.maximum(cnt, 1), np.nan)
    mx = np.full(k, np.nan)
    tmax = np.full(k, np.nan)
    if len(W):
        idx = np.argmax(np.where(np.isfinite(W), W, -np.inf), 0)
        ok = cnt > 0
        mx[ok] = W[idx[ok], np.flatnonzero(ok)]
        tmax[ok] = tw[idx[ok]]
    return dict(count=cnt, mean=mean, max=mx, t_max=tmax, n_window=int(sel.sum()))


def peak_index(t, mean, t0, t1) -> int | None:
    """Sample index at which the active-sensor mean peaks inside the window."""
    m = np.where(window_mask(t, t0, t1) & np.isfinite(mean), mean, -np.inf)
    return int(np.argmax(m)) if np.isfinite(m).any() else None


def quality(t, V, seg, flat_samples=30) -> list[dict]:
    """Per-cell missing count and longest run of identical consecutive values."""
    rows = []
    n = len(t)
    for c in range(V.shape[1]):
        x = V[:, c]
        fin = np.isfinite(x)
        longest, start = 0, np.nan
        if fin.any():
            same = np.r_[False, (np.diff(x) == 0) & (np.diff(seg) == 0)]
            edges = np.flatnonzero(np.diff(np.r_[0, same.astype(int), 0]))
            if len(edges):
                lens = edges[1::2] - edges[::2]
                i = int(np.argmax(lens))
                longest, start = int(lens[i]) + 1, float(t[edges[::2][i] - 1])
            else:
                longest, start = 1, float(t[np.flatnonzero(fin)[0]])
        rows.append(dict(n_missing=int(n - fin.sum()), pct_missing=100 * (n - fin.sum()) / max(n, 1),
                         longest_flat=longest, flat_start_s=start,
                         flatlined=bool(longest >= flat_samples)))
    return rows


def display_trace(t, y, seg, max_pts=3000):
    """Min/max point reduction FOR DISPLAY ONLY; gaps become NaN breaks. Never used for analysis or export."""
    T, Y = [], []
    b = max(1, int(np.ceil(2 * len(t) / max_pts)))
    bounds = np.flatnonzero(np.diff(seg)) + 1
    for a, e in zip(np.r_[0, bounds], np.r_[bounds, len(seg)]):
        ts, ys = t[a:e], y[a:e]
        if b > 1 and len(ts) > 2 * b:
            m = len(ts) // b * b
            yy, tt = ys[:m].reshape(-1, b), ts[:m].reshape(-1, b)
            fin = np.isfinite(yy)
            lo = np.argmin(np.where(fin, yy, np.inf), 1)
            hi = np.argmax(np.where(fin, yy, -np.inf), 1)
            first, second = np.minimum(lo, hi), np.maximum(lo, hi)
            r = np.arange(len(yy))
            tt2 = np.c_[tt[r, first], tt[r, second]].ravel()
            yy2 = np.c_[yy[r, first], yy[r, second]].ravel()
            ts, ys = np.r_[tt2, ts[m:]], np.r_[yy2, ys[m:]]
        T += [ts, [ts[-1]]]
        Y += [ys, [np.nan]]
    return np.concatenate(T), np.concatenate(Y)
