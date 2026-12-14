"""flexContour UI (Streamlit). Presentation only: every number shown here comes from
flexcontour.pipeline / processing, the same code the exports use."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from flexcontour import export as E
from flexcontour import pipeline as PL
from flexcontour import processing as P
from flexcontour import project as PJ
from flexcontour import render as R
from flexcontour import soc as S
from flexcontour.demo import write_demo
from flexcontour.geometry import DRAWING_DEFAULTS, build_geometry
from flexcontour.importer import read_header, read_wide_csv, suggest_time_mode

st.set_page_config(page_title="flexContour", layout="wide")
ss = st.session_state


# --- sign-in (hosted copy) -------------------------------------------------------------
def auth_settings():
    """(sign-in configured?, allowed e-mail addresses). Configured in the host's secrets, never in the repo."""
    try:
        if "auth" not in st.secrets:
            return False, []
        return True, [str(e).strip().lower() for e in st.secrets.get("allowed_emails", [])]
    except Exception:              # no secrets at all (plain local run)
        return False, []


AUTH_ON, ALLOWED = auth_settings()
if AUTH_ON:
    if not getattr(st.user, "is_logged_in", False):      # anything but a confirmed sign-in is treated as signed out
        st.title("flexContour")
        st.write("Sign in to continue.")
        if st.button("Sign in", type="primary"):
            st.login()
        st.stop()
    if ALLOWED and str(st.user.get("email", "")).lower() not in ALLOWED:
        st.error("This account is not on the access list for this app.")
        if st.button("Sign out"):
            st.logout()
        st.stop()

# Uploaded files and exports live in a private temporary folder for this browser session only.
if "work" not in ss:
    ss.work = tempfile.mkdtemp(prefix="flexcontour_")
WORK = Path(ss.work)
if "cfg" not in ss:
    ss.cfg, ss.nonce, ss.playing, ss.job, ss.mask_n, ss.page = PL.default_cfg(), 0, False, None, 0, "Dashboard"  # noqa
cfg = ss.cfg
TICK = 0.6   # seconds between playback updates


# --- small helpers ----------------------------------------------------------------
def K(name):                      # widget key; the nonce changes when a project/recording is loaded
    return f"w{ss.nonce}_{name}"


def init(name, value, options=None):
    """Seed a widget's state from the project once; afterwards the widget owns it (stable identity)."""
    k = K(name)
    if k not in ss or (options is not None and ss[k] not in options):
        ss[k] = value
    return k


def num(label, d, k, name, **kw):
    d[k] = st.number_input(label, key=init(name, d[k]), **kw)
    return d[k]


def sel(label, d, k, name, options, fmt=str, **kw):
    d[k] = st.selectbox(label, options, key=init(name, d[k] if d[k] in options else options[0], options),
                        format_func=fmt, **kw)
    return d[k]


def chk(label, d, k, name, **kw):
    d[k] = st.checkbox(label, key=init(name, bool(d[k])), **kw)
    return d[k]


def txt(label, d, k, name, **kw):
    d[k] = st.text_input(label, key=init(name, d[k] or ""), **kw)
    return d[k]


def optnum(label, d, k, name, **kw):
    """Blank = not set (None)."""
    raw = st.text_input(label, key=init(name, "" if d[k] is None else f"{d[k]:g}"), **kw).strip()
    try:
        d[k] = float(raw) if raw else None
    except ValueError:
        st.error(f"'{raw}' is not a number.")
    return d[k]


def new_upload(up, tag):
    """Save an uploaded file into the session folder once; returns its path only when it is a new upload."""
    if up is None or ss.get("up_" + tag) == up.file_id:
        return None
    ss["up_" + tag] = up.file_id
    path = WORK / Path(up.name).name
    path.write_bytes(up.getbuffer())
    return str(path)


def relink(d):
    """File references in an opened project are only ever resolved inside this session's own folder, by file
    name. A project file is user input: it must not be able to point the server at any other path."""
    if d and d.get("path"):
        d["path"] = str(WORK / Path(str(d["path"]).replace("\\", "/")).name)


def download(label, path, **kw):
    p = Path(path)
    st.download_button(label, p.read_bytes(), file_name=p.name, on_click="ignore", **kw)


def reset_widgets():
    ss.nonce += 1
    ss.playing = False


def set_source(path):
    path = path.strip().strip('"')
    if not os.path.isfile(path):
        st.sidebar.error(f"File not found: {path}")
        return
    cfg["source"] = PJ.fingerprint(path)
    cfg["imp"].update(time_col=None, frame_col=None, average_col=None, time_mode=None)
    cfg["view"].update(idx=0, window=[None, None], selected=None)
    cfg["view"].pop("t_sel", None)
    carried = []
    if cfg["soc"]["path"]:
        cfg["soc"] = copy.deepcopy(S.DEFAULT_SOC)      # SOC belongs to one recording: never carry it over
        carried.append("the SOC file was cleared")
    if cfg["mask"] is not None:
        carried.append(f"the active mask ({len(cfg['mask'])} cells) was kept")
    if cfg["grid"]["overrides"]:
        carried.append(f"{len(cfg['grid']['overrides'])} wiring override(s) were kept")
    ss.carried = "New recording loaded: " + "; ".join(carried) + "." if carried else ""
    reset_widgets()


@st.cache_resource(max_entries=3, show_spinner="Importing recording...")
def load_rec(path, mtime, size, imp_json):
    return read_wide_csv(path, json.loads(imp_json))


@st.cache_resource(max_entries=6, show_spinner="Processing...")
def core_analysis(path, mtime, size, key_json):
    k = json.loads(key_json)
    c = PL.default_cfg()
    c.update(imp=k["imp"], grid=k["grid"], proc=k["proc"])
    return PL.build(load_rec(path, mtime, size, json.dumps(k["imp"], sort_keys=True)), c)


@st.cache_resource(max_entries=3)
def load_soc(soc_json, mtime, t0):
    return S.read_soc(json.loads(soc_json), pd.Timestamp(t0) if t0 else None)


def get_analysis():
    src = cfg["source"]
    stt = os.stat(src["path"])
    key = json.dumps(dict(imp=cfg["imp"], grid=cfg["grid"], proc=cfg["proc"]), sort_keys=True)
    core = core_analysis(src["path"], stt.st_mtime, stt.st_size, key)
    mask = cfg["mask"]
    active = np.ones(len(core.cells), bool) if mask is None else np.isin(core.cells, list(mask))
    soc_src, sc = None, cfg["soc"]
    if sc["path"] and sc["time_col"] and sc["soc_col"] and os.path.isfile(sc["path"]):
        try:
            soc_src = load_soc(json.dumps({k: sc[k] for k in ("path", "time_col", "soc_col", "time_mode",
                                                                "elapsed_unit", "scale", "offset_s")}, sort_keys=True),
                               os.stat(sc["path"]).st_mtime, str(core.rec.t0) if core.rec.t0 is not None else "")
        except Exception as e:
            ss.soc_error = str(e)
    return dataclasses.replace(core, cfg=cfg, active=active, geom=build_geometry(cfg["grid"], cfg["geom"]),
                               soc_src=soc_src, _cache={})


def mapped(an):
    return np.array([an.mapping[c] is not None for c in an.cells])


def gapped(s, y):
    return P.display_trace(s.t, y, s.seg)


def history_fig(an, sources, cells, show_mean=True, src_avg=False, cursor=None, window=None, height=430):
    fig = go.Figure()
    both = len(sources) > 1
    for source in sources:
        s = an.series(source)
        dash = "dot" if (both and source == "raw") else "solid"
        for c in cells:
            j = an.cells.index(c)
            x, y = gapped(s, s.values[:, j])
            fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", name=f"{c}{'' if an.active[j] else ' (inactive)'} · {s.label}",
                                       line=dict(width=1, dash=dash if an.active[j] else "dash"), connectgaps=False))
        if show_mean:
            x, y = gapped(s, an.mean(source)[0])
            fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", name=f"active-sensor mean · {s.label} [{s.unit}]",
                                       line=dict(width=2.5, color="black" if source != "raw" or not both else "#888",
                                                 dash=dash), connectgaps=False))
    if src_avg and an.rec.average is not None:
        x, y = gapped(an.raw, an.rec.average)
        fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", name="source 'Average' column (as imported, raw units)",
                                   line=dict(width=1.5, color="#E377C2")))
    if window:
        fig.add_vrect(x0=window[0], x1=window[1], fillcolor="#FFD54F", opacity=0.15, line_width=0)
    if cursor is not None:
        fig.add_vline(x=cursor, line=dict(color=R.SELECT_COLOR, width=2))
    units = sorted({an.series(x).unit for x in sources})
    fig.update_layout(height=height, margin=dict(l=60, r=10, t=30, b=40), xaxis_title="elapsed time [s]",
                      yaxis_title=f"pressure [{' | '.join(units)}]", legend=dict(font=dict(size=10)),
                      title=dict(text="display-reduced (min/max) for speed; statistics and exports use full data",
                                 font=dict(size=10)))
    return fig


def soc_fig(an, source, cells, show_mean=True, cursor_idx=None, height=430):
    s, soc = an.series(source), an.soc(source)
    lab, _ = S.direction(soc, cfg["soc"]["rest_eps"])
    fig = go.Figure()
    series = [(c, s.values[:, an.cells.index(c)]) for c in cells] + ([("active-sensor mean", an.mean(source)[0])] if show_mean else [])
    sel_w = P.window_mask(s.t, *an.window(source))
    for name, y in series:
        for L, col in (("charge", "#D62728"), ("discharge", "#1F77B4"), ("rest", "#7F7F7F")):
            m = (lab == L) & sel_w
            m = m | np.r_[m[1:], False]            # include the point before each run so paths connect
            fig.add_trace(go.Scattergl(x=np.where(m, soc, np.nan), y=np.where(m, y, np.nan), mode="lines",
                                       name=f"{name} · {L}", line=dict(color=col, width=2.5 if "mean" in name else 1),
                                       connectgaps=False))
    if cursor_idx is not None and np.isfinite(soc[cursor_idx]):
        fig.add_trace(go.Scatter(x=[soc[cursor_idx]], y=[an.mean(source)[0][cursor_idx]], mode="markers",
                                 marker=dict(color=R.SELECT_COLOR, size=11), name="selected time"))
    fig.update_layout(height=height, margin=dict(l=60, r=10, t=30, b=40), xaxis_title="SOC [%]",
                      yaxis_title=f"pressure [{s.unit}]",
                      title=dict(text=f"{s.label} data, analysis window, acquisition order preserved (colour = direction)",
                                 font=dict(size=10)))
    return fig


def map_fig(an, state, selected=None, show_values=True):
    src = cfg["view"]["source"]
    return R.plotly_map(an.geom, cfg["display"], an.cells, state["values"], an.active, mapped(an),
                        PL.color_limits(an, src), cfg["view"]["bands"], state["unit"],
                        title=state.get("title", ""), smooth=cfg["view"]["smooth"], selected=selected,
                        show_values=show_values)


def clicked_cell(event, cells):
    try:
        for p in event["selection"]["points"]:
            cd = p.get("customdata")
            cd = cd[0] if isinstance(cd, (list, tuple)) else cd
            if cd in cells:
                return cd
    except (KeyError, TypeError, AttributeError):
        pass
    return None


# --- sidebar: project ----------------------------------------------------------------
with st.sidebar:
    st.title("flexContour")
    st.caption("Hosted copy · uploads are kept only for this browser session")
    if AUTH_ON:
        st.caption(f"Signed in as {st.user.get('email') or st.user.get('name') or 'user'}")
        if st.button("Sign out", width="stretch"):
            st.logout()
    st.subheader("Recording")
    awaited = cfg["source"]["path"] if cfg["source"] and not os.path.isfile(cfg["source"]["path"]) else None
    p = new_upload(st.file_uploader("Upload recording (CSV)", type=["csv"], key="up_rec_w"), "rec")
    if p:
        if awaited and Path(awaited) == Path(p):   # a project was opened first and this is the recording it names
            reset_widgets()
        else:
            set_source(p)
        st.rerun()
    if st.button("Load demo", width="stretch", help="Synthetic recording: moving hotspot, missing channel R08C2, "
                                                    "noisy column 3 masked inactive, SOC file"):
        dp, dq = write_demo(WORK / "demo")
        ss.cfg = cfg = PL.default_cfg()
        set_source(dp)
        cfg["mask"] = [c for c in PL.grid_cells(15, 3) if not c.endswith("C3")]
        cfg["soc"].update(path=dq, time_col="Time", soc_col="SOC_percent")
        st.rerun()
    st.subheader("Project")
    st.download_button("Save project (download .json)",
                       json.dumps(dict(cfg, log=list(ss.get("import_log", []))), indent=2, default=E._json_default),
                       file_name="flexcontour_project.json", mime="application/json", on_click="ignore", width="stretch")
    p = new_upload(st.file_uploader("Open project (.json)", type=["json"], key="up_proj_w"), "proj")
    if p:
        try:
            ss.cfg = cfg = PJ.load_project(p)
            relink(cfg["source"])
            relink(cfg["soc"])
            reset_widgets()
            st.rerun()
        except (ValueError, KeyError, TypeError) as e:
            st.error(f"Cannot open project: {e}")
    status, msg = PJ.check_source(cfg["source"])
    if status == "missing":
        msg = f"Upload the recording '{Path(cfg['source']['path'].replace(chr(92), '/')).name}' this project refers to."
    {"ok": st.success, "none": st.info, "missing": st.error, "changed": st.warning}[status](msg)
    if cfg["soc"]["path"] and not os.path.isfile(cfg["soc"]["path"]):
        st.error(f"SOC file '{Path(cfg['soc']['path'].replace(chr(92), '/')).name}' is not uploaded in this session — "
                 "upload it on the Data Processing tab; SOC plots and SOC columns in exports are unavailable.")
    if ss.get("carried"):
        st.warning(ss.carried)

PAGES = ["Dashboard", "Input", "Data Processing", "Outputs"]
st.radio("View", PAGES, key="page", horizontal=True, label_visibility="collapsed")

an = None
if status in ("ok", "changed"):
    try:
        an = get_analysis()
        ss.import_log = an.rec.log
    except Exception as e:
        st.error(f"Import failed: {e} — fix the import settings below.")
BLOCKED = PL.blockers(an, cfg["view"]["source"]) if an is not None else []
TIME_BLOCK = an is not None and len(an.rec.t) > 1 and bool(np.any(np.diff(an.rec.t) < 0))
for _msg in BLOCKED:
    st.error(_msg)


# --- Dashboard --------------------------------------------------------------------------
def dash_live(an):
    v = cfg["view"]
    src = v["source"]
    s = an.series(src)
    n = len(s.t)
    t0, t1 = an.window(src)
    i0 = int(np.searchsorted(s.t, t0, "left"))
    i1 = max(int(np.searchsorted(s.t, t1, "right")) - 1, i0)
    key = K("idx")
    if key in ss:
        v["idx"] = int(ss[key])
    v["idx"] = int(np.clip(v["idx"], 0, n - 1))
    dt = float(np.median(np.diff(s.t))) if n > 1 else 1.0
    if ss.playing:
        if v["idx"] >= i1 or v["idx"] < i0:
            v["idx"] = i0 if v["idx"] < i0 else i1
            ss.playing = v["idx"] < i1
            if not ss.playing:
                ss[key] = v["idx"]
                st.rerun()
        else:
            v["idx"] = min(v["idx"] + max(1, round(v.get("speed", 60) * TICK / dt)), i1)
    ss[key] = v["idx"]
    c = st.columns([1, 1.3, 6])
    if c[0].button("⏸ Pause" if ss.playing else "▶ Play", width="stretch"):
        ss.playing = not ss.playing
        if ss.playing and v["idx"] >= i1:
            ss[key] = v["idx"] = i0
        st.rerun()
    v.setdefault("speed", 60)
    with c[1]:
        sel("Playback speed", v, "speed", "speed", [1, 10, 30, 60, 120, 300, 600, 1800],
            lambda x: f"{x}× real time", label_visibility="collapsed")
    c[2].slider("Time scrubber (sample index)", 0, max(n - 1, 1), key=key, label_visibility="collapsed")
    idx = v["idx"]
    live = PL.frame_state(an, src, idx)
    v["t_sel"] = live["t"]              # remembered so the scrubber keeps its TIME when the series changes
    state = PL.map_state(an, src, v["map_mode"], idx)

    left, right = st.columns([1, 2.2])
    with left:
        ev = st.plotly_chart(map_fig(an, state, v["selected"]), width="content", key=K("dashmap"),
                             on_select="rerun", selection_mode="points", config=dict(displayModeBar=False))
        cell = clicked_cell(ev, an.cells)
        if cell and cell != ss.get("last_click"):
            ss.last_click = cell
            v["selected"] = cell
            ss[K("selcell")] = cell
    with right:
        m = st.columns(3)
        m[0].metric(f"Mean of active sensors at selected time [{live['unit']}]",
                    "missing" if not np.isfinite(live["mean"]) else f"{live['mean']:.7g}")
        m[1].metric("Usable active sensors at selected time", f"{live['valid']} / {live['expected']}")
        m[2].metric("Elapsed time [s]", f"{live['t']:.3f}")
        st.caption(f"Timestamp **{live['timestamp'] or '— (elapsed-time recording)'}** · source frame "
                   f"**{live['frame'] if live['frame'] is not None else '(resampled sample)'}** · "
                   f"sample {idx + 1} of {n} · {live['source']} data")
        if live["expected"] == 0 or live["valid"] == 0:
            st.warning("No valid active sensor at this time: the mean is missing (empty-data state).")
        if v["map_mode"] != "selected":
            st.info(f"Map shows **{state['title']}** — not the scrubber time. "
                    + ("Spatial mean of the mapped values: " + R.fmt(state["mean"]) + f" {state['unit']}"
                       if np.isfinite(state["mean"]) else ""))
        opts = [None] + an.cells
        if ss.get(K("selcell"), "?") not in opts:
            ss[K("selcell")] = v["selected"] if v["selected"] in opts else None
        v["selected"] = st.selectbox("Highlighted sensor (or click a point on the map)", opts,
                                     format_func=lambda x: x or "(none)", key=K("selcell"))
        chosen = [v["selected"]] if v["selected"] else []
        st.plotly_chart(history_fig(an, [src], chosen, cursor=live["t"], window=(t0, t1), height=360),
                        width="stretch", key=K("dashhist"))
        if v["selected"]:
            j = an.cells.index(v["selected"])
            sc = R.scene(an.geom, cfg["display"])
            g = an.geom
            st.markdown(
                f"**{v['selected']}** · {R.cell_status(live['values'], an.active, mapped(an))[j]} · source column "
                f"`{an.rec.columns.get(an.mapping[v['selected']], '—') if an.mapping[v['selected']] else '—'}` · "
                f"centre ({sc['cx'][j]:.2f}, {sc['cy'][j]:.2f}) mm display, ({g.cx[j]:.2f}, {g.cy[j]:.2f}) mm strip · "
                f"footprint {g.fl[j]:.3g} × {g.fw[j]:.3g} mm "
                + (f"= {g.area[j]:.3g} mm² (physical)" if g.physical[j] else "(visualization tile; physical area unknown)")
                + f" · value at selected time: **{R.fmt(s.values[idx, j]) if np.isfinite(s.values[idx, j]) else 'missing'} {s.unit}**")


def page_dashboard(an):
    v = cfg["view"]
    s = an.series(v["source"])
    rec = an.rec
    g = cfg["geom"]
    st.markdown(
        f"**{Path(rec.path).name}** · {rec.report['first_time']} → {rec.report['last_time']} "
        f"({s.t[-1]:.0f} s, {len(s.t)} samples) · routing **{'90° bend' if g['routing'] == 'bend90' else 'straight'}** · "
        f"grid **{cfg['grid']['rows']} × {cfg['grid']['cols']}** · active **{int(an.active.sum())} / {len(an.cells)}** · "
        f"units **{s.unit}** · data **{s.label}**")
    st.caption("Processing mode: " + P.mode_summary(an.proc))
    if an.proc_error:
        st.error("Processing settings invalid — showing unprocessed data. " + an.proc_error)
    c = st.columns([1, 1, 2, 1, 2])
    with c[0]:
        optnum("Analysis start [s]", v["window"], 0, "w0", placeholder="recording start")
    with c[1]:
        optnum("Analysis end [s]", v["window"], 1, "w1", placeholder="recording end")
    with c[2]:
        sel("Map mode", v, "map_mode", "mapmode", list(PL.MAP_MODES), PL.MAP_MODES.get)
    with c[3]:
        sel("Data", v, "source", "vsrc", ["processed", "raw"])
    s = an.series(v["source"])          # the Data control above may just have changed the series
    t0, t1 = an.window(v["source"])
    mean = an.mean(v["source"])[0]
    w = mean[P.window_mask(s.t, t0, t1)]
    wm = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
    c[4].metric(f"Window mean of the active-sensor mean [{s.unit}]", "missing" if not np.isfinite(wm) else R.fmt(wm),
                help="Arithmetic mean, over valid samples in the analysis window, of the per-sample mean of active sensors.")
    sig = [v["source"], len(s.t), float(s.t[-1])]      # raw/processed switch or resample/downsample change
    if ss.get("idx_sig") not in (None, sig) and "t_sel" in v:
        v["idx"] = int(np.argmin(np.abs(s.t - v["t_sel"])))
        ss[K("idx")] = v["idx"]
    ss.idx_sig = sig
    st.fragment(run_every=TICK if ss.playing else None)(dash_live)(an)


# --- Input ---------------------------------------------------------------------------------
def page_input(an):
    if cfg["source"] is None:
        st.info("Upload a recording in the sidebar, or press **Load demo**.")
        return
    imp = cfg["imp"]
    with st.expander("1 · Source file, time parsing and data checks", expanded=an is None):
        try:
            header = read_header(cfg["source"]["path"])
        except Exception as e:
            st.error(f"Cannot read header: {e}")
            return
        c = st.columns(4)
        with c[0]:
            guess = an.rec.report["time_col"] if an else next(
                (h for h in header if h.strip().lower() in ("time", "timestamp", "datetime")), header[0])
            imp["time_col"] = imp["time_col"] or guess
            sel("Time column", imp, "time_col", "tcol", header)
        with c[1]:
            if imp["time_mode"] is None:
                imp["time_mode"] = suggest_time_mode(cfg["source"]["path"], imp["time_col"])
            sel("Time values are", imp, "time_mode", "tmode", ["datetime", "elapsed"],
                {"datetime": "timestamps (date-time)", "elapsed": "elapsed-time numbers"}.get)
        with c[2]:
            if imp["time_mode"] == "elapsed":
                sel("Elapsed-time unit", imp, "elapsed_unit", "tunit", ["ms", "s", "min", "h"])
            else:
                txt("Timestamp format (blank = auto)", imp, "datetime_format", "tfmt", placeholder="%Y-%m-%d %H:%M:%S.%f")
        with c[3]:
            sel("Duplicate grid IDs", imp, "dup_id_policy", "dupid", ["exclude", "first", "last"],
                {"exclude": "unresolved: exclude (missing)", "first": "keep first column", "last": "keep last column"}.get)
        c = st.columns(4)
        with c[0]:
            sel("Backwards time steps", imp, "order_policy", "ordpol", ["keep", "sort", "drop"],
                {"keep": "keep order (flag only; analysis blocked)", "sort": "sort rows by time",
                 "drop": "drop out-of-order rows"}.get)
        with c[1]:
            sel("Duplicate timestamps", imp, "dup_time_policy", "duppol", ["keep", "first", "last"],
                {"keep": "keep all (segment break)", "first": "keep first", "last": "keep last"}.get)
        if an is None:
            return
        r = an.rec.report
        st.markdown(
            f"**{r['n_frames']} frames**, frame IDs {r['frame_first']}–{r['frame_last']} "
            f"({'continuous' if r['frames_continuous'] else '**NOT continuous**'}) · **{r['n_channels']} channel columns** · "
            f"time column `{r['time_col']}` parsed as **{r['time_mode']}"
            f"{' [' + r['elapsed_unit'] + ']' if r['elapsed_unit'] else ''}**, analysis uses elapsed seconds from the first accepted time  \n"
            f"first `{r['first_time']}` · last `{r['last_time']}` · interval min / median / max = "
            f"**{r['dt_min']:.3f} / {r['dt_median']:.3f} / {r['dt_max']:.3f} s** (mean {r['dt_mean']:.4f}, std {r['dt_std']:.4f})  \n"
            f"missing values: {r['n_blank']} blank, {r['n_invalid']} invalid text · duplicate timestamps: {r['duplicate_timestamps']} · "
            f"backwards steps: {r['backwards_steps']}  \n"
            f"frame column `{r['frame_col']}` · source average column `{r['average_col']}` (kept for comparison only)")
        for wmsg in r["warnings"]:
            st.warning(wmsg)
        if r["collisions"]:
            st.error(f"Grid-ID collisions after normalisation (e.g. R1C1 = R01C1): {r['collisions']} — choose a resolution above.")
        if r["missing_by_channel"]:
            st.write("Missing samples by channel:", r["missing_by_channel"])
        if an.rec.log:
            st.write("Normalisation actions (saved with the project):", an.rec.log)
        nprev = min(5, len(an.rec.t))
        prev = pd.DataFrame(dict(frame=an.rec.frame[:nprev], time_text=an.rec.time_text[:nprev], elapsed_s=an.rec.t[:nprev]))
        if an.rec.average is not None:
            prev["source Average"] = an.rec.average[:nprev]
        prev["computed mean (all mapped active)"] = an.mean("raw")[0][:nprev]
        st.dataframe(pd.concat([prev, pd.DataFrame(an.rec.data[:nprev, :8], columns=an.rec.ids[:8])], axis=1), hide_index=True)

    grid = cfg["grid"]
    with st.expander("2 · Array size and channel-to-grid mapping"):
        presets = {"15 × 3": (15, 3), "16 × 3": (16, 3)}
        cur = next((k for k, v in presets.items() if v == (grid["rows"], grid["cols"])), "Custom")
        c = st.columns([2, 1, 1, 2])
        choice = c[0].radio("Array preset", list(presets) + ["Custom"], horizontal=True, key=init("preset", cur))
        if choice in presets and presets[choice] != (grid["rows"], grid["cols"]):
            grid["rows"], grid["cols"] = presets[choice]
            st.rerun()
        if choice == "Custom":
            with c[1]:
                num("Rows", grid, "rows", "rows", min_value=1, max_value=200, step=1)
            with c[2]:
                num("Columns", grid, "cols", "cols", min_value=1, max_value=50, step=1)
        mr = an.map_report
        if mr["missing_cells"]:
            st.warning(f"{len(mr['missing_cells'])} grid cell(s) have no data and show as missing: {mr['missing_cells'][:12]}")
        if mr["unused_channels"]:
            st.warning(f"{len(mr['unused_channels'])} CSV channel(s) are outside the grid or unmapped: {mr['unused_channels'][:12]}")
        if mr["shared_channels"]:
            st.warning(f"Channel(s) mapped to more than one cell: {mr['shared_channels']}")
        st.caption("Preview: source CSV column feeding each grid cell (mapped by header ID, independent of column order).")
        pv = pd.DataFrame([[an.rec.columns.get(an.mapping[PL.canon(r, cc)], "—") if an.mapping[PL.canon(r, cc)] else "—"
                            for cc in range(1, grid["cols"] + 1)] for r in range(1, grid["rows"] + 1)],
                          index=[f"R{r:02d}" for r in range(1, grid["rows"] + 1)],
                          columns=[f"C{cc}" for cc in range(1, grid["cols"] + 1)])
        c = st.columns([1, 2])
        c[0].dataframe(pv, height=min(38 * (grid["rows"] + 1), 420))
        with c[1]:
            st.caption("Mapping editor — explicit overrides for alternate wiring (changes which data belongs to a physical cell).")
            UN = "(unmapped)"
            base = pd.DataFrame(dict(cell=an.cells, channel=[an.mapping[x] or UN for x in an.cells]))
            ed = st.data_editor(base, hide_index=True, height=300, key=K(f"mapedit{grid['rows']}x{grid['cols']}"),
                                column_config=dict(cell=st.column_config.TextColumn("Grid cell", disabled=True),
                                                   channel=st.column_config.SelectboxColumn("Source channel", options=[UN] + an.rec.ids, required=True)))
            new = {}
            for cell, ch in zip(ed["cell"], ed["channel"]):
                default = cell if cell in an.rec.ids else UN
                if ch != default:
                    new[cell] = "" if ch == UN else ch
            b = st.columns(3)
            if b[0].button("Reverse row order (wiring remap)"):
                new = {PL.canon(r, cc): PL.canon(grid["rows"] + 1 - r, cc) for r in range(1, grid["rows"] + 1)
                       for cc in range(1, grid["cols"] + 1) if grid["rows"] + 1 - r != r}
            if b[1].button("Reset to header mapping"):
                new = {}
            if new != grid["overrides"]:
                grid["overrides"] = new
                cfg["log"].append(f"channel mapping overrides set: {len(new)} cell(s)")
                ss.nonce += 1
                st.rerun()

    gm, disp = cfg["geom"], cfg["display"]
    g = an.geom
    with st.expander("3 · Geometry (mm), cable routing, orientation and end labels", expanded=bool(g.errors)):
        c = st.columns(4)
        with c[0]:
            sel("Geometry source", gm, "mode", "gmode", ["drawing", "manual"],
                {"drawing": "drawing-based", "manual": "manual rectangular"}.get)
        with c[1]:
            sel("Cable routing (tail only)", gm, "routing", "routing", ["bend90", "straight"],
                {"bend90": "90° bend", "straight": "straight"}.get)
        with c[2]:
            sel("Display rotation (coordinate transform)", disp, "rotation", "rot", [0, 90, 180, 270], lambda x: f"{x}° CCW")
        with c[3]:
            chk("Mirror display", disp, "mirror", "mirror")
            if st.button("Use drawing view for this routing", help="0° for the bend drawing, 90° for the straight drawing"):
                disp["rotation"], disp["mirror"] = (0 if gm["routing"] == "bend90" else 90), False
                ss.nonce += 1
                st.rerun()
        c = st.columns(4)
        with c[0]:
            txt("Label at row-1 end", disp, "label_first", "lab1")
        with c[1]:
            txt("Label at last-row end", disp, "label_last", "lab2")
        with c[2]:
            st.write("")
            if st.button("Swap ABB / CBB labels (text only)"):
                disp["label_first"], disp["label_last"] = disp["label_last"], disp["label_first"]
                ss.nonce += 1
                st.rerun()
        with c[3]:
            num("Zoom [px per mm]", disp, "zoom", "zoom", min_value=1.0, max_value=40.0, step=1.0)
        st.caption("Three independent controls: **label swap** changes text only · **rotation/mirror** moves drawing and "
                   "markers together · **wiring remap** (section 2) changes which data belongs to a location.")
        if gm["mode"] == "drawing":
            d = gm["drawing"]
            c = st.columns(5)
            for i, (k, lab) in enumerate([("body_length", "Body (film) length"), ("film_width", "Film width"),
                                          ("row_pitch", "Row pitch (centres)"), ("col_pitch", "Column pitch (centres)"),
                                          ("first_row_offset", "Film end → first row centre")]):
                with c[i]:
                    num(lab + " [mm]", d, k, "d_" + k, min_value=0.0, format="%.4f")
            c = st.columns(5)
            with c[0]:
                optnum("Physical element length [mm]", d, "elem_len", "d_el", placeholder="unknown")
            with c[1]:
                optnum("Physical element width [mm]", d, "elem_wid", "d_ew", placeholder="unknown")
            with c[2]:
                num("Tail length [mm]", d, "tail_length", "d_tl", min_value=0.0)
            with c[3]:
                num("Tail width [mm]", d, "tail_width", "d_tw", min_value=0.0)
            with c[4]:
                st.write("")
                if st.button("Reset to drawing values"):
                    gm["drawing"] = copy.deepcopy(DRAWING_DEFAULTS)
                    ss.nonce += 1
                    st.rerun()
        else:
            m = gm["manual"]
            c = st.columns(5)
            with c[0]:
                num("Overall length (along rows) [mm]", m, "length", "m_len", min_value=0.0)
            with c[1]:
                num("Overall width (across columns) [mm]", m, "width", "m_wid", min_value=0.0)
            with c[2]:
                sel("Centre spacing", m, "spacing", "m_sp", ["tiled", "explicit"],
                    {"tiled": "evenly spaced (rectangle tiled)", "explicit": "explicit pitch and offsets"}.get)
            with c[3]:
                optnum("Element length (along) [mm]", m, "elem_len", "m_el", placeholder="unknown")
            with c[4]:
                optnum("Element width (across) [mm]", m, "elem_wid", "m_ew", placeholder="unknown")
            if m["spacing"] == "explicit":
                c = st.columns(4)
                for i, (k, lab) in enumerate([("row_pitch", "Row pitch"), ("col_pitch", "Column pitch"),
                                              ("row_offset", "First row centre offset"), ("col_offset", "First column centre offset")]):
                    with c[i]:
                        num(lab + " [mm]", m, k, "m_" + k, min_value=0.0)
            st.caption("Individual footprint overrides (length along × width across, mm):")
            ov = pd.DataFrame([dict(cell=k, length=v[0], width=v[1]) for k, v in m["overrides"].items()],
                              columns=["cell", "length", "width"])
            ed = st.data_editor(ov, num_rows="dynamic", hide_index=True, key=K("m_ov"),
                                column_config=dict(cell=st.column_config.SelectboxColumn("Cell", options=an.cells)))
            m["overrides"] = {r.cell: [float(r.length), float(r.width)] for r in ed.itertuples()
                              if isinstance(r.cell, str) and pd.notna(r.length) and pd.notna(r.width)}
        g = build_geometry(cfg["grid"], gm)
        for e in g.errors:
            st.error(e)
        if g.provisional:
            st.warning("**Provisional preset** — some drawing dimensions are interpretations (marked ASSUMPTION below). "
                       "Verify against the sensor datasheet before using coordinates quantitatively.")
        st.markdown(f"Footprint used for maps: **{g.footprint_label}**. "
                    + (f"Physical sensing area: **{np.nanmin(g.area):.4g}"
                       + (f"–{np.nanmax(g.area):.4g}" if np.nanmax(g.area) != np.nanmin(g.area) else "") + " mm²** per element."
                       if g.physical.any() else "Physical sensing area: **unknown** (not shown)."))
        c = st.columns([1.2, 2])
        with c[0]:
            num("Across-strip exaggeration (1 = physical aspect)", disp, "exaggerate", "exag", min_value=1.0,
                max_value=20.0, step=1.0, help="Widens the narrow direction for readability; axes are then "
                                               "labelled 'not to scale'. Coordinates and values are unchanged.")
            chk("Show cell IDs", disp, "show_ids", "showids")
            chk("Draw full-length connector tail", disp, "show_tail", "showtail")
            blank = dict(values=np.full(len(an.cells), np.nan), unit=an.proc.unit, title="Geometry preview [mm]")
            an_g = dataclasses.replace(an, geom=g)
            st.plotly_chart(map_fig(an_g, blank, show_values=False), width="content", key=K("geoprev"))
        with c[1]:
            st.dataframe(pd.DataFrame(g.notes).astype(str), hide_index=True, height=460,
                         column_config=dict(source=st.column_config.TextColumn("source dimension / assumption", width="large")))

    with st.expander("4 · Active sensors (mask)", expanded=False):
        cells = an.cells
        act = set(cells if cfg["mask"] is None else cfg["mask"]) & set(cells)
        mp = mapped(an)
        rows, cols = grid["rows"], grid["cols"]
        rr = np.repeat(np.arange(1, rows + 1), cols)
        cc = np.tile(np.arange(1, cols + 1), rows)
        state = ["unmapped" if not mp[i] else "active" if c_ in act else "inactive" for i, c_ in enumerate(cells)]
        mark = {"active": "🟩", "inactive": "🟨", "unmapped": "⬜"}
        tag = {"active": "ACTIVE", "inactive": "inactive", "unmapped": "no data"}
        c = st.columns([1.3, 2])
        with c[0]:
            st.caption("Click a cell to toggle. 🟩 ACTIVE · 🟨 inactive · ⬜ no data (unmapped). "
                       "Row 1 is the end labelled '" + disp["label_first"] + "'.")
            if len(cells) <= 360:
                head = st.columns([0.6] + [1] * cols)
                for j in range(cols):
                    head[j + 1].markdown(f"**C{j + 1}**")
                for r in range(rows):
                    line = st.columns([0.6] + [1] * cols)
                    line[0].markdown(f"**R{r + 1:02d}**")
                    for j in range(cols):
                        x = cells[r * cols + j]
                        if line[j + 1].button(f"{mark[state[r * cols + j]]} {x} {tag[state[r * cols + j]]}",
                                              key=f"mk_{x}", width="stretch"):
                            cfg["mask"] = [y for y in cells if (y in act) != (y == x)]
                            st.rerun()
            else:
                st.info("Grid too large for per-cell buttons; use the row/column tools.")
        with c[1]:
            st.metric("Active / total", f"{len(act)} / {len(cells)}",
                      f"{sum(1 for x in cells if x not in act)} inactive · {int((~mp).sum())} without data", delta_color="off")
            b = st.columns(3)
            if b[0].button("Select all", width="stretch"):
                cfg["mask"] = None
                st.rerun()
            if b[1].button("Clear", width="stretch"):
                cfg["mask"] = []
                st.rerun()
            if b[2].button("Figure 3 example (13 cells)", width="stretch"):
                cfg["mask"] = [x for x in PL.FIG3_MASK if x in cells]
                st.rerun()
            b = st.columns([2, 2, 1, 1])
            rsel = b[0].multiselect("Rows", list(range(1, rows + 1)), key=K("mrows"))
            csel = b[1].multiselect("Columns", list(range(1, cols + 1)), key=K("mcols"))
            hit = {x for x, r_, c_ in zip(cells, rr, cc) if r_ in rsel or c_ in csel}
            b[2].write("")
            b[3].write("")
            if b[2].button("Activate", disabled=not hit):
                cfg["mask"] = [x for x in cells if x in act or x in hit]
                st.rerun()
            if b[3].button("Deactivate", disabled=not hit):
                cfg["mask"] = [x for x in cells if x in act and x not in hit]
                st.rerun()
            st.download_button("Save mask (download .json)",
                               json.dumps(dict(flexcontour_mask=1, rows=rows, cols=cols, active=sorted(act)), indent=2),
                               file_name="flexcontour_mask.json", mime="application/json", on_click="ignore")
            mpath = new_upload(st.file_uploader("Load mask (.json)", type=["json"], key=K("maskup")), "mask")
            if mpath:
                try:
                    cfg["mask"] = [x for x in json.loads(Path(mpath).read_text())["active"] if x in cells]
                    st.rerun()
                except (OSError, KeyError, ValueError, TypeError) as e:
                    st.error(f"Cannot load mask: {e}")

    with st.expander("5 · Pressure units"):
        cal = cfg["proc"]["cal"]
        c = st.columns(4)
        with c[0]:
            txt("Verified pressure unit (blank = raw units)", cal, "unit", "unit", placeholder="e.g. kPa")
        with c[1]:
            num("Scale (value = raw × scale + offset)", cal, "scale", "calscale", format="%.6g")
        with c[2]:
            num("Offset", cal, "offset", "caloff", format="%.6g")
        with c[3]:
            sel("Order", cfg["proc"], "order", "calorder", ["calibrate_first", "filter_first"],
                {"calibrate_first": "convert, then filter", "filter_first": "filter raw units, then convert"}.get)
        st.info(f"All plots, statistics and exports are labelled **{P.unit_label(cal)}**. "
                "The sample CSV does not state a pressure unit; values stay *raw units* until you declare one.")


# --- Data Processing --------------------------------------------------------------------------
def page_processing(an):
    p = cfg["proc"]
    st.markdown("**Processing order:** imported values → gap detection → *(uniform resampling if needed)* → "
                + ("unit conversion → low-pass filter → downsampling" if p["order"] == "calibrate_first"
                   else "low-pass filter → downsampling → unit conversion") + " → baseline subtraction → statistics. "
                "The imported measurements are never modified.")
    stt = P.sampling_stats(an.rec.t, p["gap_factor"])
    c = st.columns(5)
    c[0].metric("Median interval", f"{stt['dt_median']:.4g} s", f"{stt['fs']:.4g} Hz effective", delta_color="off")
    c[1].metric("Interval min / max", f"{stt['dt_min']:.3f} / {stt['dt_max']:.3f} s")
    c[2].metric("Jitter (max deviation)", f"{stt['jitter'] * 100:.2f} %",
                "non-uniform" if stt["jitter"] > p["jitter_tol"] else "uniform", delta_color="off")
    c[3].metric("Gaps / segments", f"{stt['n_gaps']} / {stt['n_segments']}")
    c[4].metric("Nyquist (at effective rate)", f"{stt['fs'] / 2:.4g} Hz")
    with st.expander("Time base: gaps and resampling", expanded=False):
        c = st.columns(4)
        with c[0]:
            num("Gap rule: dt > N × median is a gap", p, "gap_factor", "gapf", min_value=1.1, step=0.5)
        with c[1]:
            num("Uniformity tolerance (relative jitter)", p, "jitter_tol", "jtol", min_value=0.0, step=0.01, format="%.3f")
        with c[2]:
            sel("Resample to uniform grid", p["resample"], "mode", "rsmode", ["auto", "on", "off"],
                {"auto": "auto (only when a filter/downsample needs it)", "on": "always", "off": "never"}.get)
        with c[3]:
            optnum("Target rate [Hz]", p["resample"], "rate_hz", "rsrate", placeholder=f"1/median dt = {stt['fs']:.4g}")
        st.caption("Resampling is linear interpolation inside each segment. Gaps are never filled; an isolated missing "
                   "sample stays missing and splits the filter run.")
    c = st.columns(5)
    f = p["filter"]
    with c[0]:
        sel("Low-pass filter", f, "kind", "fkind", ["none", "butter", "cheby1"],
            {"none": "None", "butter": "Butterworth", "cheby1": "Chebyshev Type I"}.get)
    if f["kind"] != "none":
        with c[1]:
            num("Cutoff [Hz]", f, "cutoff_hz", "fcut", min_value=0.0, format="%.5f", step=0.01)
        with c[2]:
            num("Order", f, "order", "ford", min_value=1, max_value=12, step=1)
        with c[3]:
            if f["kind"] == "cheby1":
                num("Ripple [dB]", f, "ripple_db", "frip", min_value=0.0, step=0.1)
        with c[4]:
            chk("Zero-phase (offline, forward-backward)", f, "zero_phase", "fzp")
    c = st.columns(5)
    d = p["down"]
    with c[0]:
        sel("Downsampling (anti-aliased)", d, "kind", "dkind", ["none", "factor", "rate"],
            {"none": "None", "factor": "by integer factor", "rate": "to output rate"}.get)
    if d["kind"] == "factor":
        with c[1]:
            num("Factor", d, "factor", "dfac", min_value=1, step=1)
    elif d["kind"] == "rate":
        with c[1]:
            optnum("Output rate [Hz]", d, "rate_hz", "drate")
    with c[3]:
        base_on = st.checkbox("Baseline-window subtraction", key=init("bon", p["baseline"] is not None),
                              help="Subtracts each cell's mean over the window. Untick to reset.")
    if base_on:
        if p["baseline"] is None:
            p["baseline"] = [0.0, min(60.0, float(an.rec.t[-1]))]
        with c[4]:
            b0 = st.number_input("Baseline start [s]", key=init("b0", float(p["baseline"][0])))
            b1 = st.number_input("Baseline end [s]", key=init("b1", float(p["baseline"][1])))
            p["baseline"] = [b0, b1]
    elif p["baseline"] is not None:
        p["baseline"] = None
    an = get_analysis()   # reflect edits made above in this same run
    st.subheader("Settings summary (reproduces this run)")
    if an.proc_error:
        st.error(an.proc_error + "  — processed data below is the unprocessed import.")
    for i, step in enumerate(an.proc.steps, 1):
        st.markdown(f"{i}. {step}")
    for wmsg in an.proc.warnings:
        st.warning(wmsg)
    st.caption(f"Output: {len(an.proc.t)} samples"
               + (f" at {an.proc.fs:g} Hz" if an.proc.fs else "") + f", units {an.proc.unit}. "
               f"Active mean = arithmetic mean of finite values among mapped active cells "
               f"({int(an.active.sum())} expected); zeros count, missing and inactive do not.")

    st.subheader("Raw vs processed preview")
    opts = ["active-sensor mean"] + an.cells
    pick = st.multiselect("Traces", opts, default=["active-sensor mean"], key=K("prevpick"))
    st.plotly_chart(history_fig(an, ["raw", "processed"], [x for x in pick if x in an.cells],
                                show_mean="active-sensor mean" in pick, src_avg=True), width="stretch", key=K("prevfig"))
    mr, cr, ex = an.mean("raw")
    mp_, cp, _ = an.mean("processed")
    st.dataframe(pd.DataFrame([
        dict(series="raw", unit=an.raw.unit, samples=len(mr), first_mean=mr[0] if len(mr) else np.nan,
             min_valid=int(cr.min()), max_valid=int(cr.max()), expected_active=ex, samples_all_missing=int((cr == 0).sum())),
        dict(series="processed", unit=an.proc.unit, samples=len(mp_), first_mean=mp_[0] if len(mp_) else np.nan,
             min_valid=int(cp.min()), max_valid=int(cp.max()), expected_active=ex, samples_all_missing=int((cp == 0).sum())),
        dict(series="source Average column", unit="raw units (as imported)", samples=len(an.rec.t),
             first_mean=an.rec.average[0] if an.rec.average is not None else np.nan)]), hide_index=True)

    st.subheader("Data quality")
    c = st.columns([1, 2])
    with c[0]:
        flat_n = st.number_input("Flatline threshold [consecutive identical samples]", value=30, min_value=2, key=K("flatn"))
        st.write(f"Timestamp gaps (> {p['gap_factor']:g} × median):")
        st.dataframe(pd.DataFrame(stt["gaps"], columns=["start_s", "end_s", "duration_s"]), hide_index=True)
    with c[1]:
        q = pd.DataFrame(P.quality(an.raw.t, an.raw.values, an.raw.seg, int(flat_n)))
        q.insert(0, "cell", an.cells)
        q.insert(1, "state", np.where(~mapped(an), "unmapped", np.where(an.active, "active", "inactive")))
        st.caption("Raw data, per cell. Isolated missing samples, gaps and short runs are reported separately above.")
        st.dataframe(q, hide_index=True, height=300)

    st.subheader("Cell SOC (optional)")
    sc = cfg["soc"]
    pth = new_upload(st.file_uploader("Upload SOC file (CSV)", type=["csv"], key=K("socup")), "soc")
    if pth:
        sc["path"] = pth
        ss.nonce += 1
        st.rerun()
    if sc["path"] and os.path.isfile(sc["path"]):
        st.caption(f"SOC file: {Path(sc['path']).name}")
        hdr = read_header(sc["path"])
        c = st.columns(6)
        with c[0]:
            sel("Time column", sc, "time_col", "soctc", hdr)
        with c[1]:
            if sc["soc_col"] not in hdr:
                sc["soc_col"] = hdr[min(1, len(hdr) - 1)]
            sel("SOC column", sc, "soc_col", "socvc", hdr)
        with c[2]:
            sel("Time values are", sc, "time_mode", "soctm", ["datetime", "elapsed"],
                {"datetime": "timestamps", "elapsed": "elapsed time"}.get)
            if sc["time_mode"] == "elapsed":
                sel("Unit", sc, "elapsed_unit", "soctu", ["ms", "s", "min", "h"])
        with c[3]:
            sel("SOC values are", sc, "scale", "socsc", ["percent", "fraction"],
                {"percent": "percent (0–100)", "fraction": "fraction (0–1)"}.get)
        with c[4]:
            num("Time offset [s] (added to SOC time)", sc, "offset_s", "socoff", step=1.0)
        with c[5]:
            num("Max SOC interpolation gap [s]", sc, "max_gap_s", "socgap", min_value=0.0, step=1.0)
            num("Rest threshold: |ΔSOC| per sample [%]", sc, "rest_eps", "soceps", min_value=0.0, step=0.01,
                format="%.4f", help="SOC changes at or below this between consecutive samples are labelled 'rest' "
                                    "instead of charge/discharge. Raise it if a plateau fragments into many paths.")
        an = get_analysis()
        if an.soc_src is None:
            st.error("SOC could not be read: " + ss.get("soc_error", "check the column and time-mode choices."))
        else:
            src = cfg["view"]["source"]
            s, soc = an.series(src), an.soc(src)
            st.caption(f"Alignment preview: {len(an.soc_src[0])} SOC points spanning {an.soc_src[0][0]:.1f} → {an.soc_src[0][-1]:.1f} s "
                       f"on the pressure clock; {int(np.isfinite(soc).sum())} of {len(soc)} pressure samples have SOC "
                       f"(missing outside overlap or across SOC gaps > {sc['max_gap_s']:g} s).")
            c = st.columns(2)
            fig = go.Figure()
            x, y = gapped(s, an.mean(src)[0])
            fig.add_trace(go.Scattergl(x=x, y=y, name=f"active mean [{s.unit}]", line=dict(color="black")))
            fig.add_trace(go.Scattergl(x=an.soc_src[0], y=an.soc_src[1], name="SOC source points [%]", yaxis="y2",
                                       mode="markers", marker=dict(size=4, color="#FF7F0E")))
            fig.add_trace(go.Scattergl(x=s.t, y=soc, name="SOC aligned to pressure times [%]", yaxis="y2",
                                       line=dict(color="#1F77B4"), connectgaps=False))
            fig.update_layout(height=400, margin=dict(l=60, r=60, t=30, b=40), xaxis_title="elapsed time [s] (pressure clock)",
                              yaxis_title=f"pressure [{s.unit}]", yaxis2=dict(title="SOC [%]", overlaying="y", side="right"),
                              legend=dict(orientation="h", y=1.12))
            c[0].plotly_chart(fig, width="stretch", key=K("socalign"))
            pick = c[1].multiselect("Sensors for pressure vs SOC", an.cells, key=K("socpick"))
            c[1].plotly_chart(soc_fig(an, src, pick, cursor_idx=cfg["view"]["idx"] if cfg["view"]["idx"] < len(soc) else None,
                                      height=350), width="stretch", key=K("socxy"))
    elif sc["path"]:
        st.error("The SOC file this project refers to is not uploaded in this session; upload it above.")


# --- Outputs ------------------------------------------------------------------------------------
@st.fragment(run_every=0.7)
def export_progress():
    job = ss.job
    if job is None:
        return
    if job.status == "running":
        st.progress(job.done / max(job.total, 1), text=f"Rendering frame {job.done} / {job.total}")
        if st.button("Cancel export"):
            job.cancel.set()
    elif job.status == "done":
        st.success(f"{Path(job.path).name} is ready — {job.message}")
        download(f"Download {Path(job.path).name}", job.path, type="primary", key="dl_anim")
        if job.path.endswith(".mp4"):
            st.video(job.path)
        else:
            st.image(job.path)
    elif job.status == "cancelled":
        st.warning(job.message)
    else:
        st.error("Export failed: " + job.message)


def page_outputs(an):
    v = cfg["view"]
    src = v["source"]
    s = an.series(src)
    out = WORK / "outputs" / Path(an.rec.path).stem      # session-private; files are offered as downloads below

    st.subheader("Time histories")
    c = st.columns([1, 1, 1, 1, 3])
    which = c[0].radio("Data", ["processed", "raw", "both"], horizontal=True, key=K("thsrc"))
    inact = c[1].checkbox("Show inactive traces", value=False, key=K("thinact"))
    showmean = c[2].checkbox("Overlay active-sensor mean", value=True, key=K("thmean"))
    srcavg = c[3].checkbox("Overlay source 'Average'", value=False, key=K("thavg"))
    iso = c[4].multiselect("Isolate channels (blank = all shown)", an.cells, key=K("thiso"))
    cells = iso or [x for x, a in zip(an.cells, an.active) if a or inact]
    st.plotly_chart(history_fig(an, ["raw", "processed"] if which == "both" else [which], cells, showmean, srcavg,
                                window=an.window(src), height=480), width="stretch", key=K("thfig"))

    st.subheader("Pressure map")
    c = st.columns([2, 1, 1, 1, 1, 1, 1])
    with c[0]:
        sel("Map mode", v, "map_mode", "o_mapmode", list(PL.MAP_MODES), PL.MAP_MODES.get)
    with c[1]:
        v["smooth"] = c[1].radio("Style", ["footprint", "smooth"], key=init("style", "smooth" if v["smooth"] else "footprint"),
                                 help="Smooth: banded bilinear contour only between four adjacent valid active cells; "
                                      "elsewhere measured footprints. Never bridges inactive or missing cells.") == "smooth"
    with c[2]:
        num("Bands", v, "bands", "bands", min_value=2, max_value=24, step=1)
    with c[3]:
        chk("Fixed colour limits (shared)", v, "fixed_limits", "fixlim",
            help="Keep the same range to compare recordings or time windows; saved in the project.")
    with c[4]:
        num("Min", v, "vmin", "vmin", format="%.6g")
    with c[5]:
        num("Max", v, "vmax", "vmax", format="%.6g")
    with c[6]:
        st.write("")
        if st.button("Copy auto limits"):
            v["fixed_limits"] = False
            v["vmin"], v["vmax"] = PL.color_limits(an, src)
            v["fixed_limits"] = True
            ss.nonce += 1
            st.rerun()
    if v["fixed_limits"] and v["vmax"] <= v["vmin"]:
        st.error("Fixed limits need Max > Min; automatic limits are used instead.")
    state = PL.map_state(an, src, v["map_mode"], v["idx"])
    lo, hi = PL.color_limits(an, src)
    c = st.columns([1, 2])
    with c[0]:
        st.plotly_chart(map_fig(an, state, v["selected"]), width="content", key=K("outmap"))
    with c[1]:
        st.caption(f"{state['source']} data · [{state['unit']}] · colour range {R.fmt(lo)} – {R.fmt(hi)} "
                   f"({'fixed' if v['fixed_limits'] else 'auto over the analysis window'}); values beyond the range take the end colours. "
                   f"Scrubber sample index {v['idx']} (set on the Dashboard).")
        st.markdown("**Hotspots** — highest per-sensor maxima among active cells in the analysis window")
        st.dataframe(pd.DataFrame(PL.hotspots(an, src, 10)), hide_index=True)
        if state.get("stats"):
            ws = state["stats"]
            st.markdown("**Per-sensor window statistics** (valid samples only)")
            st.dataframe(pd.DataFrame(dict(cell=an.cells, active=an.active, valid_samples=ws["count"], time_average=ws["mean"],
                                           maximum=ws["max"], time_of_max_s=ws["t_max"])), hide_index=True, height=240)

    st.subheader("Animation")
    a = ss.setdefault("anim", copy.deepcopy(E.DEFAULT_ANIM))
    w0, w1 = an.window(src)
    c = st.columns(6)
    a["layout"] = c[0].selectbox("Layout", ["side", "contour"], format_func={"side": "contour + XY", "contour": "contour only"}.get, key=K("alay"))
    xy_opts = ["time"] + (["soc"] if an.soc_src is not None else [])
    a["xy"] = c[1].selectbox("XY pane", xy_opts, format_func={"time": "pressure vs time", "soc": "pressure vs SOC"}.get, key=K("axy"))
    a["t0"] = c[2].number_input("Start [s]", min_value=float(s.t[0]), max_value=float(s.t[-1]), key=init("at0", float(w0)))
    a["t1"] = c[3].number_input("End [s]", min_value=float(s.t[0]), max_value=float(s.t[-1]), key=init("at1", float(min(w1, w0 + 600))))
    a["fps"] = c[4].number_input("Frame rate [fps]", value=10, min_value=1, max_value=60, key=K("afps"))
    res = c[5].selectbox("Resolution", ["1280x720", "1920x1080", "854x480"], key=K("ares"))
    a["width"], a["height"] = map(int, res.split("x"))
    c = st.columns(6)
    a["timing"] = c[0].selectbox("Timing", ["realtime", "step"], key=K("atim"),
                                 format_func={"realtime": "proportional to real time", "step": "sample-step (NOT time-proportional)"}.get)
    if a["timing"] == "realtime":
        a["speed"] = c[1].number_input("Speed [data s per video s]", value=60.0, min_value=0.01, key=K("aspd"))
    else:
        a["step"] = c[1].number_input("One frame every N samples", value=1, min_value=1, key=K("astep"))
    a["format"] = c[2].selectbox("Format", ["mp4", "gif"], key=K("afmt"))
    nfr = len(E.frame_indices(s.t, a["t0"], a["t1"], a["timing"], a["fps"], a["speed"], a["step"]))
    c[3].metric("Frames / duration", f"{nfr} / {nfr / a['fps']:.1f} s")
    name = c[4].text_input("File name", value=f"animation_{a['layout']}.{a['format']}", key=K(f"aname{a['layout']}{a['format']}"))
    c[5].write("")
    running = ss.job is not None and ss.job.status == "running"
    if c[5].button("Export animation", type="primary", disabled=running or nfr == 0):
        ss.job = E.start_animation(dataclasses.replace(an, cfg=copy.deepcopy(cfg), _cache={}), dict(a), str(out / name))
    st.caption(f"Animation shows {s.label} data, selected-time map, colour scale fixed at {R.fmt(lo)} – {R.fmt(hi)} {s.unit}; "
               "the highlighted sensor (Dashboard) is added to the XY pane. Frames are streamed to the encoder.")
    export_progress()

    st.subheader("Files")
    c = st.columns(5)
    done = []
    try:
        if c[0].button("Export CSV (raw)", width="stretch"):
            E.export_csv(an, "raw", out / "data_raw.csv")
            done.append("data_raw.csv")
        if c[1].button("Export CSV (processed" + (" + SOC)" if an.soc_src is not None else ")"), width="stretch"):
            nm = "data_processed_soc_aligned.csv" if an.soc_src is not None else "data_processed.csv"
            E.export_csv(an, "processed", out / nm)
            done.append(nm)
        if c[2].button("Export snapshot PNG", width="stretch"):
            E.export_snapshot_png(an, out / f"snapshot_{v['map_mode']}.png", xy=a["xy"])
            done.append(f"snapshot_{v['map_mode']}.png")
        if c[3].button("Export summary PNG", width="stretch"):
            E.export_summary_png(an, out / "summary_time_history.png", src, inact)
            done.append("summary_time_history.png")
        if c[4].button("Export settings JSON", width="stretch"):
            E.write_json(E.settings_dict(an), out / "settings.json")
            done.append("settings.json")
    except E.ExportError as e:
        st.error(f"Nothing written: {e}")
    for f in done:
        if f.endswith(".png"):
            st.image(str(out / f))
    ready = sorted(p for p in out.glob("*") if p.is_file() and p.suffix in (".csv", ".png", ".json")) if out.is_dir() else []
    if ready:
        st.caption("Files created in this session (each reflects the settings at the time it was exported):")
        for p in ready:
            download(f"Download {p.name}", p, key=f"dl_{p.name}")


def cfg_key():      # everything that feeds the analysis; the scrubber position is handled by the live fragment
    c = copy.deepcopy(cfg)
    c["view"].pop("idx", None)
    c["view"].pop("t_sel", None)
    c.pop("log", None)
    return json.dumps(c, sort_keys=True, default=str)


_before = cfg_key()
if an is None:
    page_input(None)
elif TIME_BLOCK:        # time order must be resolved before any window, playback or export is meaningful
    page_input(an)
elif ss.page == "Dashboard":
    page_dashboard(an)
elif ss.page == "Input":
    page_input(an)
elif ss.page == "Data Processing":
    page_processing(an)
else:
    page_outputs(an)

if cfg_key() != _before:      # a control changed a setting during this run: redraw everything from the new state
    st.rerun()
