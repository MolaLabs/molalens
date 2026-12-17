import json
import stat
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from molalens import inspect, report
from molalens.cli import main
from molalens.schema import validate_report
from molalens.server import Workspace, application


def source(root):
    path = root / "table.csv"
    path.write_text("id,name\n1,</script>\n")
    return path


def test_workspace_detects_changes_before_save(tmp_path):
    path = source(tmp_path)
    ws = Workspace([path], tmp_path, tmp_path / ".index")
    path.write_text("id,name\n1,something else\n")
    ws.save({"name": "table", "token": "private"})
    assert not stat.S_IMODE(ws.saved.stat().st_mode) & 0o077
    assert "private" not in ws.saved.read_text()
    assert str(tmp_path) not in ws.saved.read_text()
    reopened = Workspace([ws.saved], None, tmp_path / ".index2")
    assert reopened.state["name"] == "table"
    assert "Source changed" in reopened.reports[0]["warnings"][0]
    with pytest.raises(ValueError):
        reopened.resolve("../")
    (tmp_path / "escape").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        reopened.resolve("escape")


def test_server_scope(tmp_path):
    source(tmp_path)
    workspace = Workspace([], tmp_path, tmp_path / ".index")
    app, url = application(workspace)
    thread = Thread(target=app.serve_forever)
    thread.start()
    try:
        for req in [
            Request(url, headers={"Host": "invalid.local"}),
            Request(url, headers={"Origin": "https://invalid.local"}),
            Request(url + "browse", headers={"Sec-Fetch-Site": "cross-site"}),
            Request(url.rsplit("/", 2)[0] + "/browse"),
        ]:
            with pytest.raises(HTTPError) as err:
                urlopen(req, timeout=5)
            assert err.value.code == 404
        with urlopen(url + "browse", timeout=5) as response:
            assert json.load(response)["entries"][0]["name"] == "table.csv"
        with urlopen(
            Request(
                url + "open",
                data=b'{"path":"table.csv"}',
                headers={"Content-Type": "application/json"},
            ),
            timeout=10,
        ) as response:
            assert json.load(response)["reports"][0]["schema_version"] == 1
    finally:
        app.shutdown()
        thread.join()
        app.server_close()


def test_version_and_offline_scope(tmp_path):
    data = inspect(source(tmp_path))
    assert validate_report(data | {"unknown": 2})["unknown"] == 2
    for value in (True, 2, None):
        with pytest.raises(ValueError):
            validate_report(data | {"schema_version": value})
    html = report(
        data | {"warnings": ["</script><script>window.pwned=1</script>"]},
        output=tmp_path / "demo.html",
        examples=0,
    ).read_text()
    assert "<script>window.pwned" not in html
    assert str(tmp_path) not in html
    assert '"previews":[]' in html


def test_cli_and_invalid_selection(tmp_path, capsys):
    path = str(source(tmp_path))
    assert main(["inspect", path, "name", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["settings"]["column"] == "name"
    assert main(["inspect", path, "absent", "--json"]) == 2
    assert "absent" in json.loads(capsys.readouterr().err)["error"]


def test_pickle_and_discovery_are_inert(tmp_path):
    sentinel = tmp_path / "executed"
    pickle = tmp_path / "inert.pkl"
    pickle.write_bytes(b"cbuiltins\nprint\n(S'nothing'\ntR.")
    inspect(pickle)
    pickle.unlink()
    source(tmp_path)
    (tmp_path / "lens_adapter.py").write_text(f"open({str(sentinel)!r},'w').close()")
    inspect(tmp_path)
    assert not sentinel.exists()


def test_workspace_confirms_without_changing_inference(tmp_path):
    path = source(tmp_path)
    ws = Workspace([path], tmp_path, tmp_path / ".index")
    original = ws.reports[0]
    ws.post("confirm", {"active": 0, "values": {"label": "name"}})
    assert original["spec"]["confirmed"] == {}
    ws.save({})
    reopened = Workspace([ws.saved], None, tmp_path / ".index2")
    assert reopened.reports[0]["spec"]["confirmed"] == {"label": "name"}
    path.write_text("id,other\n1,new\n")
    changed = Workspace([ws.saved], None, tmp_path / ".index3")
    assert changed.reports[0]["spec"]["confirmed"] == {}


def test_workspace_reindexes_confirmed_columns(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("label,category,fold\n1,bus,train\n1,bus,test\n")
    ws = Workspace([path], tmp_path, tmp_path / ".index")
    before = ws.post("page", {"active": 0})
    roles = {"label": "category", "split": "fold"}
    report = ws.post("confirm", {"active": 0, "values": roles})
    assert report["spec"]["classes"] == ["bus"]
    assert report["spec"]["splits"] == ["test", "train"]
    leakage = next(c for c in report["checks"] if c["name"] == "split leakage")
    assert leakage["count"] == 2
    query = {"active": 0, "label": "bus", "split": "train"}
    assert ws.post("page", dict(query))["count"] == 1
    assert ws.post("page", dict(query, revision=before["revision"]))["count"] == 0
    ws.save({})
    reopened = Workspace([ws.saved], None, tmp_path / ".index2")
    assert reopened.post("page", dict(query))["count"] == 1
    path.write_text("label,category,fold\n2,car,test\n")
    with pytest.raises(ValueError, match="Source changed"):
        ws.confirm(0, {"label": "label"})
    assert ws.post("page", dict(query))["count"] == 1


def test_folder_edits_clear_confirmation(tmp_path):
    folder = tmp_path / "train"
    folder.mkdir()
    path = source(folder)
    ws = Workspace([folder], tmp_path, tmp_path / ".index")
    ws.post("confirm", {"active": 0, "values": {"label": "name"}})
    ws.save({})
    assert Workspace([ws.saved], None, tmp_path / ".reopen").reports[0]["spec"][
        "confirmed"
    ] == {"label": "name"}
    path.write_text(path.read_text().replace("1,", "2,"))
    reopened = Workspace([ws.saved], None, tmp_path / ".changed")
    assert not reopened.reports[0]["spec"]["confirmed"]
    assert "Source changed" in reopened.reports[0]["warnings"][0]


def test_browse_more_than_500_entries(tmp_path):
    for i in range(510):
        (tmp_path / f"part-{i:03}.csv").touch()
    ws = Workspace([], tmp_path, tmp_path / ".index")
    assert len(ws.browse("")["entries"]) == 50
    assert ws.browse("")["more"]
    last = ws.browse("", page=10)
    assert len(last["entries"]) == 10 and not last["more"]
    assert ws.browse("", q="PART-509")["entries"] == last["entries"][-1:]


def test_thumbnail_is_bounded_and_full_resolution_is_explicit(tmp_path):
    import io

    from PIL import Image

    folder = tmp_path / "frames"
    (folder / "test").mkdir(parents=True)
    file = folder / "test" / "frame.png"
    Image.new("RGB", (640, 480), "red").save(file)
    workspace = Workspace([folder], tmp_path, tmp_path / ".index")
    app, url = application(workspace)
    thread = Thread(target=app.serve_forever)
    thread.start()
    try:
        base = url + "image?active=0&path=test/frame.png&size="
        for size, dimensions in [
            ("thumb", (256, 192)),
            ("full", (640, 480)),
            ("thumb", (256, 192)),
        ]:
            with urlopen(base + size, timeout=5) as response:
                assert response.headers["Content-Type"] == "image/webp"
                with Image.open(io.BytesIO(response.read())) as im:
                    assert im.size == dimensions
        assert len(list((workspace.cache / "thumbnails").glob("*.webp"))) == 1
        with pytest.raises(HTTPError) as err:
            urlopen(base + "arbitrary", timeout=5)
        assert err.value.code == 400
    finally:
        app.shutdown()
        thread.join()
        app.server_close()
