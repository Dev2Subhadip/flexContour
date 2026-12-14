"""Regression tests on synthetic fixtures. Each one guards a place where an error would silently
change an engineering result."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flexcontour import export as E
from flexcontour import geometry as G
from flexcontour import pipeline as PL
from flexcontour import processing as P
from flexcontour import project as PJ
from flexcontour import render as R
from flexcontour import soc as S
from flexcontour.demo import write_demo
from flexcontour.importer import parse_id, read_wide_csv


def write_csv(tmp_path, cols: dict, times=None, name="x.csv", time_header="Time"):
    n = len(next(iter(cols.values())))
    if times is None:
        times = (pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n), unit="s")).strftime("%Y-%m-%d %H:%M:%S.%f")
    df = pd.DataFrame({"Frame": np.arange(1, n + 1), time_header: times, **cols})
    p = tmp_path / name
    df.to_csv(p, index=False)
    return str(p)


def make(tmp_path, cols, rows, ncols, mask=None, **kw):
    cfg = PL.default_cfg()
    cfg["grid"].update(rows=rows, cols=ncols)
    cfg["mask"] = mask
    for k, v in kw.items():
        cfg[k].update(v)
    return PL.build(read_wide_csv(write_csv(tmp_path, cols), cfg["imp"]), cfg)


# --- import / mapping ---------------------------------------------------------
def test_ids_normalise():
    assert parse_id("R1C1") == parse_id("R01C1") == parse_id(" r001c01 ") == (1, 1)
    assert parse_id("R0C1") is None and parse_id("Average") is None


def test_shuffled_zero_padded_headers_map_by_id(tmp_path):
    an = make(tmp_path, {"R02C1": [3, 4], "R1C2": [5, 6], "R01C1": [1, 2], "R2C2": [7, 8]}, 2, 2)
    assert an.cells == ["R01C1", "R01C2", "R02C1", "R02C2"]
    assert an.raw.values.tolist() == [[1, 5, 3, 7], [2, 6, 4, 8]]


def test_duplicate_normalised_id_is_surfaced(tmp_path):
    p = write_csv(tmp_path, {"R1C1": [1, 2], "R01C1": [9, 9], "R1C2": [5, 6]})
    rec = read_wide_csv(p)
    assert rec.report["collisions"] == {"R01C1": ["R1C1", "R01C1"]}
    assert "R01C1" not in rec.ids                      # unresolved -> excluded, shown missing
    assert read_wide_csv(p, dict(dup_id_policy="last")).data[:, 0].tolist() == [9, 9]


def test_zero_kept_blank_and_text_missing(tmp_path):
    rec = read_wide_csv(write_csv(tmp_path, {"R1C1": ["0", "", "abc", "7"]}))
    assert rec.data[0, 0] == 0 and np.isnan(rec.data[1:3, 0]).all() and rec.data[3, 0] == 7
    assert rec.report["n_blank"] == 1 and rec.report["n_invalid"] == 1


def test_time_issues_flagged_and_resolved(tmp_path):
    times = ["2026-01-01 00:00:00", "2026-01-01 00:00:02", "2026-01-01 00:00:01", "2026-01-01 00:00:02"]
    p = write_csv(tmp_path, {"R1C1": [1, 2, 3, 4]}, times)
    rec = read_wide_csv(p)
    assert rec.report["backwards_steps"] == 1 and rec.t.tolist() == [0, 2, 1, 2]
    rec = read_wide_csv(p, dict(order_policy="sort", dup_time_policy="first"))
    assert rec.t.tolist() == [0, 1, 2] and rec.data[:, 0].tolist() == [1, 3, 2] and len(rec.log) == 2


def test_elapsed_time_units(tmp_path):
    rec = read_wide_csv(write_csv(tmp_path, {"R1C1": [1, 2, 3]}, [500, 1500, 2500]),
                        dict(time_mode="elapsed", elapsed_unit="ms"))
    assert rec.t.tolist() == [0, 1, 2] and rec.t0 is None


def test_unmapped_cell_and_override(tmp_path):
    an = make(tmp_path, {"R1C1": [1], "R1C2": [2]}, 2, 2, grid=dict(overrides={"R02C1": "R01C2", "R01C2": ""}))
    assert an.raw.values[0].tolist()[0] == 1 and np.isnan(an.raw.values[0, 1]) and an.raw.values[0, 2] == 2
    assert an.map_report["missing_cells"] == ["R01C2", "R02C2"]


# --- active means and map modes (Prompt 3, check 3) ------------------------------
def abc(tmp_path):
    return make(tmp_path, {"R1C1": ["0", "10", ""], "R1C2": ["6", "", "12"], "R1C3": ["100", "100", "100"]},
                1, 3, mask=["R01C1", "R01C2"])


def test_active_mean_counts_and_modes(tmp_path):
    an = abc(tmp_path)
    mean, cnt, exp = an.mean("processed")
    assert mean.tolist() == [3, 10, 12] and cnt.tolist() == [2, 1, 1] and exp == 2
    mx = PL.map_state(an, "processed", "max", 0)["values"]
    av = PL.map_state(an, "processed", "mean", 0)
    assert mx[:2].tolist() == [10, 12] and av["values"][:2].tolist() == [5, 9]
    assert np.isnan(mx[2]) and np.isnan(av["values"][2])            # inactive C never shown
    assert av["stats"]["count"].tolist() == [2, 2, 3]
    pk = PL.map_state(an, "processed", "peak", 0)
    assert pk["idx"] == 2 and np.isnan(pk["values"][0]) and pk["values"][1] == 12


def test_empty_selection_is_missing(tmp_path):
    an = make(tmp_path, {"R1C1": [1, 2]}, 1, 1, mask=[])
    mean, cnt, exp = an.mean("processed")
    assert np.isnan(mean).all() and cnt.tolist() == [0, 0] and exp == 0
    assert PL.map_state(an, "processed", "peak", 0)["idx"] is None


def test_fig3_mask():
    assert len(PL.FIG3_MASK) == 13 and len(set(PL.FIG3_MASK)) == 13
    assert {"R03C1", "R07C1", "R06C2", "R09C2", "R11C3", "R14C3"} <= set(PL.FIG3_MASK)


# --- geometry ---------------------------------------------------------------------
def test_manual_footprint_area():
    g = G.manual_geometry(4, 2, "straight", dict(length=40, width=10, elem_len=3, elem_wid=2))
    assert np.allclose(g.area, 6.0) and not g.errors
    x0, y0, x1, y1 = g.bounds()
    assert np.allclose(x1 - x0, 2) and np.allclose(y1 - y0, 3)
    assert np.allclose(g.cy[::2], [5, 15, 25, 35]) and np.allclose(g.cx[:2], [2.5, 7.5])


def test_pitch_never_becomes_physical_area():
    for g in (G.drawing_geometry(15, 3, "bend90"), G.manual_geometry(3, 3, "straight", dict(length=30, width=9))):
        assert np.isnan(g.area).all() and not g.physical.any() and "visualization" in g.footprint_label
    assert G.drawing_geometry(16, 3, "bend90").provisional


def test_drawing_dimensions():
    g = G.drawing_geometry(16, 3, "bend90")
    assert not g.errors
    assert g.cy[-1] - g.cy[0] == pytest.approx(75.18) and g.cy[0] == pytest.approx(2.4)
    assert g.cx[2] - g.cx[0] == pytest.approx(2.1) and g.cx[1] == pytest.approx(3.0)
    g15 = G.drawing_geometry(15, 3, "straight")
    assert g15.cy[-1] - g15.cy[0] == pytest.approx(14 * 75.18 / 15) and not g15.errors


def test_bounds_validation():
    assert G.manual_geometry(2, 2, "straight", dict(length=10, width=10, elem_len=6, elem_wid=2)).errors
    assert G.manual_geometry(2, 2, "straight", dict(length=10, width=10, spacing="explicit", row_pitch=5,
                                                    col_pitch=5, row_offset=8, col_offset=2)).errors


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
def test_display_transform_roundtrip_and_raster_agree(rot, mirror):
    g = G.manual_geometry(3, 2, "bend90", dict(length=30, width=8, elem_len=4, elem_wid=2))
    d = dict(rotation=rot, mirror=mirror)
    X, Y = G.to_display(g, g.cx, g.cy, d)
    x, y = G.to_local(g, X, Y, d)
    assert np.allclose(x, g.cx) and np.allclose(y, g.cy)
    vals = np.arange(1.0, 7.0)
    Z, res = R.raster(g, d, vals)
    assert [Z[int(Yi / res), int(Xi / res)] for Xi, Yi in zip(X, Y)] == vals.tolist()   # data moves with marker


def test_label_swap_changes_text_only():
    g = G.drawing_geometry(15, 3, "bend90")
    a = R.scene(g, dict(rotation=0, mirror=False, label_first="ABB", label_last="CBB"))
    b = R.scene(g, dict(rotation=0, mirror=False, label_first="CBB", label_last="ABB"))
    assert np.array_equal(a["rects"], b["rects"]) and [e[:2] for e in a["ends"]] == [e[:2] for e in b["ends"]]
    assert [e[2] for e in a["ends"]] == ["ABB", "CBB"] and [e[2] for e in b["ends"]] == ["CBB", "ABB"]
    assert a["ends"][0][1] > a["ends"][1][1]            # row-1 end drawn at the top for rotation 0


def test_masked_strip_not_coloured_by_smooth_contour():
    g = G.drawing_geometry(15, 3, "bend90")
    d = dict(rotation=0, mirror=False)
    vals = np.full(45, 100.0)
    vals[1::3] = np.nan                                  # column 2 inactive/missing
    Z, res = R.raster(g, d, vals, smooth=True)
    X, Y = G.to_display(g, g.cx, g.cy, d)
    for i in range(45):
        v = Z[int(Y[i] / res), int(X[i] / res)]
        assert np.isnan(v) if i % 3 == 1 else v == 100
    full, _ = R.raster(g, d, np.arange(45.0), smooth=True)   # complete grid -> interpolated between centres
    mid = full[int((Y[0] + Y[3]) / 2 / res), int((X[0] + X[1]) / 2 / res)]
    assert mid == pytest.approx((0 + 1 + 3 + 4) / 4, abs=0.2)
    col, _ = R.raster(g, d, np.where(np.arange(45) % 3 == 0, 5.0, np.nan), smooth=True)   # collinear -> footprints
    assert set(np.unique(col[np.isfinite(col)])) == {5.0}


# --- filters / resampling / downsampling ---------------------------------------------
def test_filter_matches_scipy_and_invalid_cutoff():
    fs, n = 10.0, 500
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 0.2 * t) + 0.5 * np.sin(2 * np.pi * 3 * t)
    for kind, ref in (("butter", signal.butter(4, 1.0, fs=fs, output="sos")),
                      ("cheby1", signal.cheby1(4, 1.0, 1.0, fs=fs, output="sos"))):
        s = P.process(t, x[:, None], dict(filter=dict(kind=kind, cutoff_hz=1.0, order=4, ripple_db=1.0)))
        assert np.allclose(s.values[:, 0], signal.sosfiltfilt(ref, x), atol=1e-12) and s.src[5] == 5
    with pytest.raises(P.ProcError, match="Nyquist"):
        P.process(t, x[:, None], dict(filter=dict(kind="butter", cutoff_hz=5.0)))      # exactly Nyquist
    P.process(t, x[:, None], dict(filter=dict(kind="butter", cutoff_hz=4.999)))        # just below: accepted
    with pytest.raises(P.ProcError):
        P.process(t, x[:, None], dict(filter=dict(kind="butter", cutoff_hz=0)))


def test_short_segment_boundary():
    sos = signal.butter(4, 1.0, fs=10.0, output="sos")
    m = P.min_len_zero_phase(sos)
    for n, ok in ((m - 1, False), (m, True)):
        out, short = P.filter_runs(np.ones((n, 1)), np.zeros(n, int), sos)
        assert np.isfinite(out).all() == ok and short == (0 if ok else 1)


def test_missing_sample_splits_run_and_gap_not_bridged():
    t = np.r_[np.arange(100.0), 500 + np.arange(100.0)]
    x = np.ones((200, 1))
    x[50, 0] = np.nan
    s = P.process(t, x, dict(filter=dict(kind="butter", cutoff_hz=0.1, order=2)))
    assert s.seg[99] == 0 and s.seg[100] == 1 and len(s.t) == 200       # gap preserved, nothing inserted
    assert np.isnan(s.values[50, 0]) and np.isfinite(s.values[[49, 51, 150], 0]).all()
    assert np.allclose(s.values[np.isfinite(s.values)], 1.0)


def test_irregular_time_resampled_or_refused():
    rng = np.random.default_rng(1)
    t = np.cumsum(np.r_[0, 1 + rng.uniform(-0.09, 0.02, 399)])
    x = (2 * t + 1)[:, None]
    f = dict(filter=dict(kind="butter", cutoff_hz=0.05, order=2))
    with pytest.raises(P.ProcError, match="non-uniform"):
        P.process(t, x, dict(resample=dict(mode="off"), **f))
    s = P.process(t, x, f)
    assert (s.src == -1).all() and np.allclose(np.diff(s.t), np.diff(s.t)[0]) and "resampled" in s.steps[0]
    r = P.process(t, x, dict(resample=dict(mode="on", rate_hz=2.0)))
    assert np.allclose(r.values[:, 0], 2 * r.t + 1, atol=1e-9) and r.fs == 2.0   # linear signal survives exactly
    same = P.process(t, x, {})                                         # no filter -> untouched, not resampled
    assert np.array_equal(same.values, x) and np.array_equal(same.t, t)


def test_antialias_before_downsampling():
    fs, q = 10.0, 5                                    # output Nyquist 1 Hz
    t = np.arange(4000) / fs
    low, high = np.sin(2 * np.pi * 0.1 * t), np.sin(2 * np.pi * 2.2 * t)   # 2.2 Hz would alias to 0.2 Hz
    s = P.process(t, (low + high)[:, None], dict(down=dict(kind="factor", factor=q)))
    assert len(s.t) == 800 and s.fs == 2.0
    core = slice(50, -50)
    assert np.abs(s.values[core, 0] - low[::q][core]).max() < 0.02
    assert np.abs((low + high)[::q][core] - low[::q][core]).max() > 0.5   # naive decimation would alias
    r = P.process(t, low[:, None], dict(down=dict(kind="rate", rate_hz=2.0)))
    assert len(r.t) == 800
    with pytest.raises(P.ProcError, match="integer"):
        P.process(t, low[:, None], dict(down=dict(kind="rate", rate_hz=3.0)))


def test_display_reduction_does_not_touch_analysis(tmp_path):
    n = 20000
    y = np.sin(np.arange(n) / 50.0) * 100
    an = make(tmp_path, {"R1C1": y}, 1, 1)
    before = an.proc.values.copy()
    td, yd = P.display_trace(an.proc.t, an.proc.values[:, 0], an.proc.seg, 2000)
    assert len(td) < 2200 and np.nanmax(yd) == y.max() and np.nanmin(yd) == y.min()
    assert np.array_equal(an.proc.values, before)
    df = E.series_frame(an, "processed")
    assert len(df) == n and np.allclose(df["R01C1"], y)


def test_calibration_units_and_order(tmp_path):
    an = make(tmp_path, {"R1C1": [0, 10]}, 1, 1)
    assert an.proc.unit == "raw units"
    an = make(tmp_path, {"R1C1": [0, 10]}, 1, 1, proc=dict(cal=dict(unit="kPa", scale=0.5, offset=1.0)))
    assert an.proc.unit == "kPa" and an.proc.values[:, 0].tolist() == [1, 6] and an.raw.values[:, 0].tolist() == [0, 10]
    an = make(tmp_path, {"R1C1": [0, 10]}, 1, 1, proc=dict(cal=dict(unit="", scale=2.0, offset=0.0)))
    assert an.proc_error and an.proc.values[:, 0].tolist() == [0, 10]


def test_baseline(tmp_path):
    an = make(tmp_path, {"R1C1": [2, 4, 10], "R1C2": ["", "", 5]}, 1, 2, proc=dict(baseline=[0, 1]))
    assert an.proc.values[:, 0].tolist() == [-1, 1, 7] and np.isnan(an.proc.values[:, 1]).all()


# --- SOC (Prompt 3, check 5) ------------------------------------------------------------
def test_soc_alignment():
    st, sv = np.array([1.0, 2.0, 3.0]), np.array([10.0, 30.0, 10.0])
    a = S.align(np.arange(5.0), st, sv, 60)
    assert np.isnan(a[[0, 4]]).all() and a[1:4].tolist() == [10, 30, 10]          # overlap limits, repeated SOC
    t = np.array([0, 1, 1.5, 2, 3, 4.0])
    assert S.align(t, st, sv, 1.0)[2] == 20                                         # gap == limit: permitted
    b = S.align(t, st, sv, 0.999)
    assert np.isnan(b[2]) and b[[1, 3, 4]].tolist() == [10, 30, 10]                 # just below: missing
    assert S.align(t, st + 0.5, sv, 60)[[2, 3]].tolist() == [10, 20]                # +0.5 s offset
    lab, run = S.direction(S.align(t, st, sv, 60))
    assert lab.tolist() == ["", "charge", "charge", "charge", "discharge", ""]
    assert run[1] == run[3] != run[4]                                               # two passes, separate paths


def test_soc_uses_pipeline_mask(tmp_path):
    an = abc(tmp_path)
    p = tmp_path / "soc.csv"
    pd.DataFrame(dict(t=[0, 1, 2], soc=[0.1, 0.3, 0.1])).to_csv(p, index=False)
    an.cfg["soc"].update(path=str(p), time_col="t", soc_col="soc", time_mode="elapsed", scale="fraction")
    an.soc_src = S.read_soc(an.cfg["soc"], an.rec.t0)
    df = E.series_frame(an, "processed")
    assert np.allclose(df["soc_percent"], [10, 30, 10]) and df["active_mean"].tolist() == [3, 10, 12]
    assert df["soc_direction"].tolist() == ["charge", "charge", "discharge"] and "timestamp" in df


# --- animation / exports / project -------------------------------------------------------
def test_frame_indices():
    t = np.arange(0, 100.0)
    assert E.frame_indices(t, 10, 20, "step", step=5).tolist() == [10, 15, 20]
    i = E.frame_indices(t, 0, 99, "realtime", fps=10, speed=100)
    assert i[0] == 0 and i[-1] == 90 and len(i) == 10
    tj = np.array([0, 1, 5, 6.0])                       # irregular: proportional time holds the last sample
    assert E.frame_indices(tj, 0, 6, "realtime", fps=1, speed=1).tolist() == [0, 1, 1, 1, 1, 2, 3]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    p, q = write_demo(d)
    cfg = PL.default_cfg()
    cfg["mask"] = [c for c in PL.grid_cells(15, 3) if not c.endswith("C3")]
    return PL.build(read_wide_csv(p), cfg), d


def test_demo_has_missing_inactive_and_moving_hotspot(demo):
    an, _ = demo
    assert an.rec.report["missing_by_channel"] == {"R08C2": 600}
    hs = PL.hotspots(an, "processed", 3)
    assert all(h["cell"].endswith("C2") for h in hs)
    first, last = PL.frame_state(an, "processed", 0), PL.frame_state(an, "processed", 599)
    assert an.cells[int(np.nanargmax(first["values"]))] == "R01C2"
    assert an.cells[int(np.nanargmax(last["values"]))] == "R15C2"
    assert first["valid"] == 29 and first["expected"] == 30


def test_mp4_export_cancel_and_cleanup(demo):
    an, d = demo
    out = d / "clip.mp4"
    opts = dict(fps=5, speed=30, width=640, height=360, t1=120)
    job = E.ExportJob()
    job.cancel.set()
    assert E.run_animation(an, opts, out, job).status == "cancelled"
    assert not out.exists() and not list(d.glob("*.partial*"))
    job = E.run_animation(an, opts, out)
    assert job.status == "done", job.message
    assert out.stat().st_size > 5000 and job.done == job.total == 21 and not list(d.glob("*.partial*"))
    job = E.run_animation(an, dict(opts, layout="contour", format="gif", t1=30), d / "clip.gif")
    assert job.status == "done", job.message
    bad = E.run_animation(an, dict(opts, width=0), d / "bad.mp4")
    assert bad.status == "error" and not (d / "bad.mp4").exists() and not list(d.glob("*.partial*"))


def test_exported_frame_equals_dashboard_state(demo):
    an, _ = demo
    ff = E.FrameFigure(an, size=(640, 360))
    st = ff.show(PL.map_state(an, "processed", "selected", 300))
    dash = PL.frame_state(an, "processed", 300)
    assert np.array_equal(st["values"], dash["values"], equal_nan=True) and st["mean"] == dash["mean"]
    assert ff.cursor.get_xdata()[0] == dash["t"] and ff.marker.get_ydata()[0] == dash["mean"]
    assert "ABB" in [t.get_text() for t in ff.ax_map.texts] and ff.rgb().shape == (360, 640, 3)


def test_csv_png_settings_project_roundtrip(demo, tmp_path):
    an, _ = demo
    E.export_csv(an, "raw", tmp_path / "raw.csv")
    back = pd.read_csv(tmp_path / "raw.csv")
    assert len(back) == 600 and back["source_frame"].iloc[-1] == 600 and back["R08C2"].isna().all()
    assert np.allclose(back["active_mean"], an.mean("raw")[0]) and back["pressure_units"].iloc[0] == "raw units"
    E.export_snapshot_png(an, tmp_path / "snap.png", mode="max")
    E.export_summary_png(an, tmp_path / "sum.png")
    assert (tmp_path / "snap.png").stat().st_size > 2000 and (tmp_path / "sum.png").stat().st_size > 2000
    E.write_json(E.settings_dict(an), tmp_path / "settings.json")
    assert len(json.loads((tmp_path / "settings.json").read_text())["derived"]["active_cells"]) == 30
    an.cfg["source"] = PJ.fingerprint(an.rec.path)
    PJ.save_project(an.cfg, tmp_path / "p.json")
    cfg2 = PJ.load_project(tmp_path / "p.json")
    assert cfg2 == json.loads(json.dumps(an.cfg))
    assert PJ.check_source(cfg2["source"])[0] == "ok"
    an2 = PL.build(read_wide_csv(cfg2["source"]["path"], cfg2["imp"]), cfg2)
    assert np.array_equal(an2.mean("processed")[0], an.mean("processed")[0], equal_nan=True)
    with open(an.rec.path, "a") as f:
        f.write("\n")
    assert PJ.check_source(cfg2["source"])[0] == "changed"
    assert PJ.check_source(dict(path=str(tmp_path / "gone.csv")))[0] == "missing"


# --- review findings (regressions) -----------------------------------------------------------
def test_invalid_processing_is_never_exported_as_processed(tmp_path):
    an = make(tmp_path, {"R1C1": np.arange(50.0)}, 1, 1, proc=dict(filter=dict(kind="butter", cutoff_hz=0.5)))
    assert an.proc_error and an.proc.label == PL.UNPROCESSED
    assert PL.frame_state(an, "processed", 0)["source"] == PL.UNPROCESSED
    assert E.series_frame(an, "processed")["data_source"].iloc[0] == PL.UNPROCESSED
    with pytest.raises(E.ExportError, match="invalid"):
        E.export_csv(an, "processed", tmp_path / "p.csv")
    with pytest.raises(E.ExportError):
        E.export_snapshot_png(an, tmp_path / "s.png")
    job = E.run_animation(an, dict(width=320, height=240), tmp_path / "a.mp4")
    assert job.status == "error" and "invalid" in job.message
    E.export_csv(an, "raw", tmp_path / "r.csv")                     # raw data is still exportable
    assert sorted(p.name for p in tmp_path.glob("*.*")) == ["r.csv", "x.csv"]


def test_backwards_time_blocks_analysis_until_resolved(tmp_path):
    times = ["2026-01-01 00:00:0%d" % s for s in (0, 1, 2, 3, 1, 2, 3, 4)]
    p = write_csv(tmp_path, {"R1C1": [10, 11, 12, 13, 21, 22, 23, 24]}, times)
    cfg = PL.default_cfg()
    cfg["grid"].update(rows=1, cols=1)
    an = PL.build(read_wide_csv(p, cfg["imp"]), cfg)
    assert any("backwards" in b for b in PL.blockers(an, "raw"))
    with pytest.raises(E.ExportError, match="backwards"):
        E.export_csv(an, "raw", tmp_path / "r.csv")
    assert E.run_animation(an, dict(width=320, height=240), tmp_path / "a.mp4").status == "error"
    cfg["imp"].update(order_policy="sort", dup_time_policy="first")
    an = PL.build(read_wide_csv(p, cfg["imp"]), cfg)
    assert PL.blockers(an, "raw") == [] and an.raw.t.tolist() == [0, 1, 2, 3, 4]
    cfg["view"]["window"] = [2.5, 4.0]
    win = np.flatnonzero(P.window_mask(an.raw.t, *an.window("raw"))).tolist()
    assert E.frame_indices(an.raw.t, 2.5, 4.0, "step").tolist() == win == [3, 4]


def test_reversed_window_is_reported(tmp_path):
    an = make(tmp_path, {"R1C1": np.arange(50.0)}, 1, 1, view=dict(window=[30.0, 10.0]))
    assert any("must be before" in b for b in PL.blockers(an))
    an.cfg["view"]["window"] = [10.0, 30.0]
    assert PL.blockers(an) == []


def test_soc_rest_threshold():
    noisy = np.array([50, 50.001, 49.999, 50.002, 50.0, 55, 60])
    lab, run = S.direction(noisy, 0.01)
    assert lab.tolist() == ["rest"] * 5 + ["charge"] * 2 and run.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert len(set(S.direction(noisy, 0.0)[1])) > 3                  # without a threshold the plateau fragments


def test_gap_and_jitter_boundaries_and_operation_order():
    for gap, nseg in ((2.5, 1), (2.5000001, 2)):
        t = np.r_[np.arange(10.0), 9 + gap + np.arange(10.0)]
        assert P.segments(t, 2.5).max() + 1 == nseg
    for jit, resampled in ((0.0099, False), (0.0101, True)):
        t = np.cumsum(np.r_[0, np.ones(200)])
        t[100:] += jit
        s = P.process(t, np.ones((201, 1)), dict(filter=dict(kind="butter", cutoff_hz=0.1)))
        assert bool((s.src == -1).all()) == resampled
    t = np.arange(300.0)
    x = (np.sin(t / 7) * 50 + 200)[:, None]
    base = dict(filter=dict(kind="butter", cutoff_hz=0.1), cal=dict(unit="kPa", scale=0.5, offset=3.0))
    a = P.process(t, x, dict(order="calibrate_first", **base))
    b = P.process(t, x, dict(order="filter_first", **base))
    assert np.allclose(a.values, b.values, atol=1e-9)
    assert a.steps[0].startswith("calibrated") and b.steps[-1].startswith("calibrated")   # actual order recorded
