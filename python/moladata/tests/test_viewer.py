from http.client import HTTPConnection
from urllib.parse import urlsplit

import numpy as np
import pytest
from moladata import Dataset
from moladata.cli import main
from moladata.viewer import Viewer


def test_inline_vision():
    x = np.arange(12, dtype="uint8").reshape(2, 2, 3)
    report = Dataset([{"id": f"name-{i}", "image": x, "mask": x[:, :, 0]} for i in range(7)]).profile(
        mask="mask", id="id", previews=7
    )
    cell = report._repr_html_()
    assert "name-3" in cell and "name-4" not in cell
    assert "data:image/png;base64" in cell
    assert "Overlay" in cell and "<script" not in cell and "127.0.0.1" not in cell
    page = report.inline(start=4, limit=1)._repr_html_()
    assert "name-4" in page and "name-5" not in page
    assert "data:image/" not in report.inline(limit=0)._repr_html_()
    assert "name-6" in report._html()
    assert "<script>" in report._html()
    with pytest.raises(ValueError):
        report.inline(start=-1)


def test_notebook_text_fallback(monkeypatch):
    monkeypatch.setattr("rich.console._is_jupyter", lambda: True)
    report = Dataset({"x": [1, 2]}, name="Sample table").profile()
    assert "Sample table" in repr(report)


def test_separate_instances():
    report = Dataset({"x": [1, 2]}).profile()
    assert "data:font/woff2" in report._repr_html_()
    assert "<script" not in report._repr_html_()
    assert "MolaGeist" in report._html()


def test_server_lifecycle():
    report = Dataset({"x": [1, 2]}, name="Offline sample").profile()
    with report.serve() as viewer:
        url = urlsplit(viewer.url)
        assert url.hostname == "127.0.0.1"

        def request(path, host=None):
            client = HTTPConnection(url.hostname, url.port, timeout=3)
            try:
                client.request("GET", path, headers={"Host": host} if host else {})
                r = client.getresponse()
                return r.status, r.read()
            finally:
                client.close()

        status, body = request("/")
        assert status == 200 and "Offline sample" in body.decode()
        assert request("/other.html")[0] == 404
        assert request("/", "other.invalid")[0] == 403
    viewer.close()
    with pytest.raises(OSError):
        request("/")


def test_view_cli(tmp_path, monkeypatch):
    visits = []

    def record(self):
        visits.append(self._http.report)

    monkeypatch.setattr(Viewer, "wait", record)
    source = tmp_path / "local.csv"
    source.write_text("x\n1\n2\n")
    saved = tmp_path / "local.html"
    main(["view", str(source), "-o", str(saved)])
    main(["view", str(saved)])
    assert len(visits) == 2 and visits[0] == visits[1] == saved.read_bytes()
