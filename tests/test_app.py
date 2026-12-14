"""Headless run of the real Streamlit script: every tab renders for the demo (and, when
FLEXCONTOUR_REAL_CSV points at a recording, for that file) without an exception."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Dashboard", "Input", "Data Processing", "Outputs"]


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def text_of(at):
    return "\n".join(str(e.value) for e in list(at.markdown) + list(at.caption) + list(at.metric)
                     + list(at.warning) + list(at.error) + list(at.info))


def goto(at, page):
    at.radio[0].set_value(page)
    at.run()
    assert not at.exception, at.exception
    return at


def test_demo_all_tabs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    click(at, "Load demo")
    assert not at.exception, at.exception
    cfg = at.session_state.cfg
    assert len(cfg["mask"]) == 30
    assert "active **30 / 45**" in text_of(at) and "raw units" in text_of(at)
    for p in PAGES:
        goto(at, p)
    goto(at, "Input")
    click(at, "Figure 3 example (13 cells)")
    assert len(at.session_state.cfg["mask"]) == 13
    click(at, "Clear")
    goto(at, "Dashboard")
    assert "empty-data state" in text_of(at)            # zero active sensors -> missing mean, no crash
    goto(at, "Input")
    click(at, "Swap ABB / CBB labels (text only)")
    d = at.session_state.cfg["display"]
    assert (d["label_first"], d["label_last"], d["rotation"], d["mirror"]) == ("CBB", "ABB", 0, False)
    assert at.session_state.cfg["grid"]["overrides"] == {}


def test_invalid_filter_reports_and_falls_back():
    at = AppTest.from_file(APP, default_timeout=120).run()
    click(at, "Load demo")
    at.session_state.cfg["proc"]["filter"].update(kind="butter", cutoff_hz=0.5)     # Nyquist of 1 Hz data
    at.session_state.nonce += 1
    goto(at, "Data Processing")
    assert any("Nyquist" in str(e.value) for e in at.error)


@pytest.mark.skipif(not os.environ.get("FLEXCONTOUR_REAL_CSV"), reason="set FLEXCONTOUR_REAL_CSV to run")
def test_real_csv_through_ui():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="src_path").set_value(os.environ["FLEXCONTOUR_REAL_CSV"]).run()
    click(at, "Load")
    assert not at.exception, at.exception
    for p in PAGES:
        goto(at, p)
    goto(at, "Input")
    t = text_of(at)
    assert "17124 frames" in t and "frame IDs 1–17124 (continuous)" in t and "45 channel columns" in t
    assert "0.907 / 1.000 / 1.023 s" in t
    goto(at, "Dashboard")
    m = {x.label: x.value for x in at.metric}
    assert m["Mean of active sensors at selected time [raw units]"] == "453.6667"
    assert m["Usable active sensors at selected time"] == "45 / 45"


def test_mask_toggle_project_roundtrip_and_file_exports(tmp_path):
    at = AppTest.from_file(APP, default_timeout=120).run()
    click(at, "Load demo")
    goto(at, "Input")
    b = next(x for x in at.button if x.key == "mk_R01C1")
    assert "ACTIVE" in b.label
    b.click()
    at.run()
    assert "R01C1" not in at.session_state.cfg["mask"] and len(at.session_state.cfg["mask"]) == 29
    assert "inactive" in next(x for x in at.button if x.key == "mk_R01C1").label
    at.session_state.cfg["proc"]["filter"].update(kind="butter", cutoff_hz=0.05)
    at.session_state.cfg["view"]["window"] = [100.0, 400.0]
    at.text_input(key="proj_path").set_value(str(tmp_path / "p.json")).run()
    click(at, "Save project")
    click(at, "Select all")
    at.session_state.cfg["proc"]["filter"]["kind"] = "none"
    click(at, "Open project")
    cfg = at.session_state.cfg
    assert len(cfg["mask"]) == 29 and cfg["proc"]["filter"]["kind"] == "butter" and cfg["view"]["window"] == [100.0, 400.0]
    goto(at, "Outputs")
    at.text_input(key=f"w{at.session_state.nonce}_out_dir").set_value(str(tmp_path / "out")).run()
    for label in ("Export CSV (raw)", "Export CSV (processed + SOC)", "Export snapshot PNG", "Export summary PNG",
                  "Export settings JSON"):
        click(at, label)
        assert not at.exception, at.exception
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["data_processed_soc_aligned.csv", "data_raw.csv", "settings.json", "snapshot_selected.png",
                     "summary_time_history.png"]
    head = (tmp_path / "out" / "data_processed_soc_aligned.csv").read_text().splitlines()[0]
    assert "soc_percent" in head and "elapsed_s" in head and "timestamp" in head and "active_mean" in head


def test_scrubber_keeps_time_when_series_changes():
    at = AppTest.from_file(APP, default_timeout=120).run()
    click(at, "Load demo")
    at.session_state.cfg["proc"]["down"].update(kind="factor", factor=5)
    at.session_state.nonce += 1
    at.run()
    n = at.session_state.nonce
    at.slider(key=f"w{n}_idx").set_value(60).run()
    assert at.session_state.cfg["view"]["t_sel"] == 300.0
    at.selectbox(key=f"w{n}_vsrc").set_value("raw").run()
    assert not at.exception, at.exception
    v = at.session_state.cfg["view"]
    assert v["source"] == "raw" and v["idx"] == 300 and v["t_sel"] == 300.0


def test_new_recording_clears_soc_and_missing_soc_is_flagged(tmp_path):
    from flexcontour.demo import write_demo
    other, _ = write_demo(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120).run()
    click(at, "Load demo")
    assert at.session_state.cfg["soc"]["path"]
    at.session_state.cfg["soc"]["path"] = str(tmp_path / "gone.csv")
    at.run()
    assert any("SOC file not found" in str(e.value) for e in at.error)
    at.text_input(key="src_path").set_value(other).run()
    click(at, "Load")
    assert at.session_state.cfg["soc"]["path"] is None
    assert any("SOC file was cleared" in str(w.value) and "mask (30 cells) was kept" in str(w.value) for w in at.warning)


def test_backwards_time_forces_input_tab(tmp_path):
    p = tmp_path / "back.csv"
    p.write_text("Frame,Time,R1C1\n1,2026-01-01 00:00:00,1\n2,2026-01-01 00:00:02,2\n3,2026-01-01 00:00:01,3\n")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input(key="src_path").set_value(str(p)).run()
    click(at, "Load")
    assert not at.exception, at.exception
    assert any("backwards" in str(e.value) for e in at.error)
    assert any("Source file, time parsing" in e.label for e in at.expander)      # Input tab shown, not Dashboard
    assert not any("Mean of active sensors" in m.label for m in at.metric)
