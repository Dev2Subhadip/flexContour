"""Headless run of the hosted Streamlit script: every tab renders for the demo, exports become
downloads, and nothing is written outside the session's temporary folder."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = ["Dashboard", "Input", "Data Processing", "Outputs"]


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def goto(at, page):
    at.radio[0].set_value(page)
    at.run()
    assert not at.exception, at.exception
    return at


def test_demo_all_tabs_and_downloads():
    before = {p.name for p in ROOT.iterdir()}
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    click(at, "Load demo")
    assert not at.exception, at.exception
    work = Path(at.session_state.work)
    assert ROOT not in work.parents and (work / "demo").is_dir()
    assert len(at.session_state.cfg["mask"]) == 30
    for p in PAGES:
        goto(at, p)
    click(at, "Export CSV (raw)")
    click(at, "Export settings JSON")
    assert not at.exception, at.exception
    made = {p.name for p in (work / "outputs").rglob("*") if p.is_file()}
    assert {"data_raw.csv", "settings.json"} <= made
    labels = [d.label for d in at.get("download_button")]
    assert "Download data_raw.csv" in labels and "Download settings.json" in labels
    assert {p.name for p in ROOT.iterdir()} - before <= {"__pycache__", ".pytest_cache"}


def uploader(at, label):
    return next(u for u in at.get("file_uploader") if u.label == label)


def test_upload_recording_then_reopen_project_in_new_session(tmp_path):
    import json

    from flexcontour.demo import write_demo
    from flexcontour.export import _json_default
    rec, _ = write_demo(tmp_path)
    data = Path(rec).read_bytes()
    at = AppTest.from_file(APP, default_timeout=120).run()
    uploader(at, "Upload recording (CSV)").upload(Path(rec).name, data, "text/csv").run()
    assert not at.exception, at.exception
    cfg = at.session_state.cfg
    assert Path(cfg["source"]["path"]).parent == Path(at.session_state.work)
    goto(at, "Outputs")
    cfg["mask"] = ["R01C1", "R02C1"]
    project = json.dumps(cfg, default=_json_default).encode()

    new = AppTest.from_file(APP, default_timeout=120).run()      # another day, another session folder
    uploader(new, "Open project (.json)").upload("p.json", project, "application/json").run()
    assert not new.exception, new.exception
    assert any("Upload the recording" in str(e.value) for e in new.error)
    uploader(new, "Upload recording (CSV)").upload(Path(rec).name, data, "text/csv").run()
    assert not new.exception, new.exception
    assert new.session_state.cfg["mask"] == ["R01C1", "R02C1"]          # project settings survive the re-upload
    assert Path(new.session_state.cfg["source"]["path"]).parent == Path(new.session_state.work)
    assert any("content matches" in str(e.value) for e in new.success)
    goto(new, "Dashboard")


def test_project_file_cannot_point_at_other_server_paths(tmp_path):
    import json

    from flexcontour.demo import write_demo
    rec, soc = write_demo(tmp_path)                      # a file that exists on the server, outside the session
    at = AppTest.from_file(APP, default_timeout=120).run()
    crafted = json.dumps(dict(source=dict(path=rec), soc=dict(path=soc))).encode()
    uploader(at, "Open project (.json)").upload("p.json", crafted, "application/json").run()
    assert not at.exception, at.exception
    work = Path(at.session_state.work)
    assert Path(at.session_state.cfg["source"]["path"]).parent == work
    assert Path(at.session_state.cfg["soc"]["path"]).parent == work
    assert any("Upload the recording" in str(e.value) for e in at.error)


def test_no_sign_in_configured_runs_open():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert not any(b.label == "Sign in" for b in at.button)


def test_sign_in_required_when_configured():
    at = AppTest.from_file(APP, default_timeout=120)
    at.secrets["auth"] = dict(redirect_uri="http://localhost:8501/oauth2callback", cookie_secret="x" * 32,
                              client_id="id", client_secret="secret",
                              server_metadata_url="https://example.invalid/.well-known/openid-configuration")
    at.run()
    assert not at.exception, at.exception
    assert [b.label for b in at.button] == ["Sign in"]      # nothing else of the app is rendered
    assert len(at.radio) == 0 and len(at.sidebar) == 0
