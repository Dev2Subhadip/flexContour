"""Exports: animation (MP4/GIF through a streamed ffmpeg pipe), PNG, CSV, settings.

All values come from pipeline.frame_state / map_state, the same functions the
dashboard uses, so an exported frame and the on-screen frame cannot diverge.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import textwrap
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline as PL
from . import processing as P
from .render import MplMap, fmt
from .soc import direction

DEFAULT_ANIM = dict(layout="side", xy="time", fps=10, width=1280, height=720, timing="realtime", speed=60.0,
                    step=1, format="mp4", t0=None, t1=None, max_frames=6000)


def frame_indices(t, t0, t1, timing="realtime", fps=10, speed=60.0, step=1) -> np.ndarray:
    """Sample index shown by each video frame.
    realtime: video time is proportional to data time (speed = data seconds per video second), sample-and-hold.
    step: every `step`-th sample is one frame (NOT proportional to time when sampling is irregular)."""
    win = np.flatnonzero(P.window_mask(t, t0, t1))
    if not len(win):
        return win
    if timing == "step":
        return win[:: max(int(step), 1)]
    n = int(np.floor((t[win[-1]] - t[win[0]]) / speed * fps + 1e-9)) + 1
    times = t[win[0]] + np.arange(n) * speed / fps
    return np.clip(np.searchsorted(t, times + 1e-9, side="right") - 1, win[0], win[-1])


class ExportError(RuntimeError):
    """The analysis is not in a state that may be written to a file (message is user-facing)."""


def check(an: PL.Analysis, source: str):
    problems = PL.blockers(an, source)
    if problems:
        raise ExportError(" ".join(problems))


class FrameFigure:
    """Contour (+ XY) figure. `show(state)` redraws only what changes between frames."""

    def __init__(self, an: PL.Analysis, source="processed", layout="side", xy="time", size=(1280, 720),
                 limits=None, window=None, selected=None, dpi=100):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.an, self.source = an, source
        s = an.series(source)
        v = an.cfg["view"]
        limits = limits or PL.color_limits(an, source)
        t0, t1 = window or an.window(source)
        self.fig = Figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
        self.canvas = FigureCanvasAgg(self.fig)
        sc_w, sc_h = an.geom.width, an.geom.length
        tall = (an.cfg["display"]["rotation"] // 90) % 2 == 0 and sc_h >= sc_w or \
               (an.cfg["display"]["rotation"] // 90) % 2 == 1 and sc_w > sc_h
        if layout == "side":
            gs = self.fig.add_gridspec(1, 2, width_ratios=[1, 2.2]) if tall else \
                self.fig.add_gridspec(2, 1, height_ratios=[1, 1.4])
            ax_map, self.ax_xy = self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1])
        else:
            ax_map, self.ax_xy = self.fig.add_subplot(111), None
        mapped = np.array([an.mapping[c] is not None for c in an.cells])
        self.map = MplMap(ax_map, an.geom, an.cfg["display"], an.cells, an.active, mapped, limits, v["bands"],
                          s.unit, v["smooth"])
        self.ax_map = ax_map
        name = Path(an.rec.path).name
        mode = "\n".join(textwrap.wrap(f"{name} | {s.label} data [{s.unit}] | " + P.mode_summary(s), 150)[:3])
        self.fig.suptitle(mode, fontsize=8, x=0.01, ha="left", y=0.995, va="top")
        self.text = self.fig.text(0.01, 0.01, "", fontsize=9, family="monospace", va="bottom")
        self.cursor = self.marker = None
        self.xy = xy
        if self.ax_xy is not None:
            mean, _, _ = an.mean(source)
            sel = P.window_mask(s.t, t0, t1)
            soc = an.soc(source) if xy == "soc" else None
            self.soc = soc
            ax = self.ax_xy
            chosen = [c for c in (selected or []) if c in an.cells]
            if soc is None:
                self.xy = "time"
                tt = s.t[sel]
                seg = s.seg[sel]
                brk = np.r_[False, np.diff(seg) != 0]

                def gap(y):                      # show gaps as gaps
                    y = np.array(y[sel], float)
                    y[brk] = np.nan
                    return y
                for c in chosen:
                    ax.plot(tt, gap(s.values[:, an.cells.index(c)]), lw=0.8, label=c)
                ax.plot(tt, gap(mean), color="k", lw=1.4, label="active-sensor mean")
                ax.set_xlabel("elapsed time [s]")
                self.cursor = ax.axvline(t0, color="#FF00FF", lw=1)
            else:
                lab, run = direction(soc, an.cfg["soc"].get("rest_eps", 0.0))
                colors = {"charge": "#D62728", "discharge": "#1F77B4", "rest": "#7F7F7F"}
                idx = np.flatnonzero(sel)
                seen = set()
                for r in np.unique(run[idx]):
                    i = idx[run[idx] == r]
                    if lab[i[0]] == "":
                        continue
                    i = np.r_[max(i[0] - 1, idx[0]), i] if np.isfinite(soc[max(i[0] - 1, 0)]) else i
                    ax.plot(soc[i], mean[i], color=colors[lab[i[-1]]], lw=1.1,
                            label=None if lab[i[-1]] in seen else f"mean, {lab[i[-1]]}")
                    seen.add(lab[i[-1]])
                ax.set_xlabel("SOC [%]")
            (self.marker,) = ax.plot([], [], "o", color="#FF00FF", ms=7, zorder=5)
            ax.set_ylabel(f"pressure [{s.unit}]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="best")
        self.fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.2, wspace=0.25, hspace=0.45)

    def show(self, state: dict):
        self.map.update(state["values"])
        self.ax_map.set_title(state.get("title", ""), fontsize=8)
        i = state.get("idx")
        mean = state["mean"]
        line = (f"mean of active sensors = {fmt(mean) if np.isfinite(mean) else 'missing'} {state['unit']}   "
                f"valid {state['valid']}/{state['expected']} active")
        if i is not None:
            line = (f"t = {state['t']:10.3f} s   {state['timestamp']}   "
                    f"frame {state['frame'] if state['frame'] is not None else '(resampled)'}   " + line)
            if self.cursor is not None:
                self.cursor.set_xdata([state["t"], state["t"]])
            if self.marker is not None:
                x = state["t"] if self.xy == "time" else self.soc[i]
                ok = np.isfinite(x) and np.isfinite(mean)
                self.marker.set_data([x] if ok else [], [mean] if ok else [])
        self.text.set_text(line)
        return state

    def rgb(self) -> np.ndarray:
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[..., :3]

    def save_png(self, path):
        self.fig.savefig(path, dpi=self.fig.dpi)


# --- animation ------------------------------------------------------------------
class ExportJob:
    def __init__(self):
        self.cancel = threading.Event()
        self.done, self.total = 0, 0
        self.status, self.message, self.path = "running", "", None
        self.thread = None


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_animation(an: PL.Analysis, opts: dict, path: str, job: ExportJob | None = None) -> ExportJob:
    """Render the selected window frame by frame into ffmpeg (no frame list is held in memory)."""
    job = job or ExportJob()
    o = {**DEFAULT_ANIM, **opts}
    src = an.cfg["view"]["source"]
    s = an.series(src)
    w0, w1 = an.window(src)
    t0 = w0 if o["t0"] is None else max(w0, o["t0"])
    t1 = w1 if o["t1"] is None else min(w1, o["t1"])
    idx = frame_indices(s.t, t0, t1, o["timing"], o["fps"], o["speed"], o["step"])
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    errlog = tempfile.NamedTemporaryFile(delete=False, suffix=".log")
    proc = None
    try:
        check(an, src)
        if not len(idx):
            raise RuntimeError("No samples in the selected time window.")
        if len(idx) > o["max_frames"]:
            raise RuntimeError(f"{len(idx)} frames exceeds the limit of {o['max_frames']}; shorten the window, "
                               "raise the speed/step, or raise the limit.")
        W, H = int(o["width"]) // 2 * 2, int(o["height"]) // 2 * 2
        job.total = len(idx)
        sel = an.cfg["view"].get("selected")
        ff = FrameFigure(an, src, o["layout"], o["xy"], (W, H), window=(t0, t1), selected=[sel] if sel else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(o["fps"]), "-i", "-", "-an"]
        if o["format"] == "gif":
            cmd += ["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse", "-f", "gif"]
        else:
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", "-f", "mp4"]
        proc = subprocess.Popen(cmd + [str(tmp)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errlog,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for i in idx:
            if job.cancel.is_set():
                raise InterruptedError
            ff.show(PL.map_state(an, src, "selected", int(i)))
            proc.stdin.write(ff.rgb().tobytes())
            job.done += 1
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("encoder failed")
        os.replace(tmp, path)
        job.status, job.path = "done", str(path)
        job.message = f"{len(idx)} frames, {len(idx) / o['fps']:.1f} s at {o['fps']} fps"
    except InterruptedError:
        job.status, job.message = "cancelled", "Export cancelled; partial file removed."
    except Exception as e:      # encoder and rendering errors are reported, not swallowed
        errlog.flush()
        detail = Path(errlog.name).read_text(errors="replace").strip()[-600:]
        job.status = "error"
        job.message = f"{type(e).__name__}: {e}" + (f" | ffmpeg: {detail}" if detail else "")
    finally:
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        errlog.close()
        for f in (tmp, Path(errlog.name)):
            try:
                f.unlink()
            except OSError:
                pass
    return job


def start_animation(an, opts, path) -> ExportJob:
    job = ExportJob()
    job.thread = threading.Thread(target=run_animation, args=(an, opts, path, job), daemon=True)
    job.thread.start()
    return job


# --- tables / files -------------------------------------------------------------
def series_frame(an: PL.Analysis, source: str) -> pd.DataFrame:
    """Full-resolution table of a series (never the display-reduced data)."""
    s = an.series(source)
    mean, cnt, exp = an.mean(source)
    fr = pd.array([an.rec.frame[i] if i >= 0 else pd.NA for i in s.src], dtype="Int64")
    df = pd.DataFrame(dict(
        sample_index=np.arange(len(s.t)), source_frame=fr, timestamp=an.rec.timestamps(s.t), elapsed_s=s.t,
        segment=s.seg, data_source=s.label, pressure_units=s.unit, active_mean=mean, valid_active_count=cnt,
        expected_active_count=exp))
    if an.rec.average is not None:
        df["source_average_raw_units"] = [an.rec.average[i] if i >= 0 else np.nan for i in s.src]
    soc = an.soc(source)
    if soc is not None:
        lab, run = direction(soc, an.cfg["soc"].get("rest_eps", 0.0))
        df["soc_percent"], df["soc_direction"], df["soc_run"] = soc, lab, run
    return pd.concat([df, pd.DataFrame(s.values, columns=an.cells)], axis=1)


def settings_dict(an: PL.Analysis) -> dict:
    cfg = an.cfg
    src = cfg["view"]["source"]
    s = an.series(src)
    return dict(
        flexcontour_settings=1, project=cfg,
        derived=dict(
            pressure_units=an.proc.unit, processing_steps=an.proc.steps, processing_warnings=an.proc.warnings,
            processing_error=an.proc_error, analysis_window_s=list(an.window(src)), map_data_source=s.label,
            active_cells=[c for c, a in zip(an.cells, an.active) if a],
            channel_mapping=an.mapping, mapping_report=an.map_report,
            geometry=dict(provisional=an.geom.provisional, footprint=an.geom.footprint_label, notes=an.geom.notes,
                          centres_mm={c: [float(x), float(y)] for c, x, y in zip(an.cells, an.geom.cx, an.geom.cy)},
                          footprint_mm={c: [float(l), float(w)] for c, l, w in zip(an.cells, an.geom.fl, an.geom.fw)},
                          footprint_is_physical=bool(an.geom.physical.all())),
            import_report=an.rec.report, import_log=an.rec.log,
        ))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def export_csv(an, source, path):
    check(an, source)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    series_frame(an, source).to_csv(path, index=False)


def export_snapshot_png(an, path, mode=None, idx=None, size=(1280, 720), layout="side", xy="time"):
    v = an.cfg["view"]
    check(an, v["source"])
    sel = v.get("selected")
    ff = FrameFigure(an, v["source"], layout, xy, size, selected=[sel] if sel else None)
    ff.show(PL.map_state(an, v["source"], mode or v["map_mode"], v["idx"] if idx is None else idx))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ff.save_png(path)


def export_summary_png(an, path, source="processed", show_inactive=False, size=(1400, 700)):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    check(an, source)
    s = an.series(source)
    mean, _, _ = an.mean(source)
    fig = Figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    brk = np.r_[False, np.diff(s.seg) != 0]
    for j, c in enumerate(an.cells):
        if an.active[j] or show_inactive:
            y = s.values[:, j].copy()
            y[brk] = np.nan
            ax.plot(s.t, y, lw=0.5, alpha=0.7, ls="-" if an.active[j] else ":")
    m = mean.copy()
    m[brk] = np.nan
    ax.plot(s.t, m, color="k", lw=1.6, label="active-sensor mean")
    t0, t1 = an.window(source)
    ax.axvspan(t0, t1, color="#FFD54F", alpha=0.15, label="analysis window")
    ax.set_xlabel("elapsed time [s]")
    ax.set_ylabel(f"pressure [{s.unit}]")
    ax.set_title(f"{Path(an.rec.path).name} | {s.label} | {int(an.active.sum())} active of {len(an.cells)} cells\n"
                 + "\n".join(textwrap.wrap(P.mode_summary(s), 160)[:2]), fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
