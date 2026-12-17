"""Serve a scoped local workspace on loopback."""

import hashlib
import json
import os
import secrets
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .api import inspect, render
from .checks import check
from .images import thumbnail
from .index import page
from .models import diff
from .privacy import portable
from .probe import probe


class Workspace:
    def __init__(self, sources, root, cache):
        self.cache = Path(cache)
        self.listing = None
        self.paths = []
        self.fingerprints = []
        self.reports = []
        self.state = {}
        self.lock = threading.Lock()
        sources = [Path(p).expanduser().resolve(strict=True) for p in sources]
        reopening = len(sources) == 1 and sources[0].suffix == ".lens"
        base = sources[0].parent if reopening else Path.cwd()
        self.root = Path(root or base).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Choose a directory for --root")
        self.saved = sources[0] if reopening else self.root / "workspace.lens"
        self.loaded = reopening
        if reopening:
            saved = self.read_saved()
            self.state = saved["state"]
            for item in saved["sources"]:
                path = self.resolve(item["path"])
                self.add(path)
                if self.fingerprint(path) != item["fingerprint"]:
                    self.reports[-1]["warnings"].insert(
                        0, "Source changed since this workspace was saved."
                    )
                elif item.get("confirmed"):
                    self.confirm(len(self.paths) - 1, item["confirmed"])
        else:
            for path in sources:
                self.add(path)

    def read_saved(self):
        if self.saved.is_symlink() or self.saved.stat().st_size > 262144:
            raise ValueError("Invalid workspace")
        saved = json.loads(self.saved.read_text())
        if (
            saved.get("version") != 1
            or len(saved["sources"]) > 32
            or not isinstance(saved["state"], dict)
        ):
            raise ValueError("Unsupported workspace")
        return saved

    def resolve(self, name):
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("Choose a path under the workspace root")
        path = (self.root / name).resolve(strict=True)
        if not path.is_relative_to(self.root) or any(
            p.startswith(".") for p in path.relative_to(self.root).parts
        ):
            raise ValueError("Outside workspace")
        return path

    def add(self, path):
        if len(self.paths) >= 32:
            raise ValueError("Open up to 32 sources")
        report = inspect(path, output=self.cache / str(len(self.paths)))
        self.paths.append(path)
        self.reports.append(report)
        self.fingerprints.append(self.fingerprint(path))

    def fingerprint(self, path):
        if path.is_dir():
            digest = hashlib.sha256()
            count = 0
            for root, dirs, names in os.walk(path):
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if not d.startswith(".") and not (Path(root) / d).is_symlink()
                )
                for name in sorted(names):
                    file = Path(root) / name
                    if (
                        name.startswith(".")
                        or file == self.saved
                        or file.is_symlink()
                        or not file.is_file()
                    ):
                        continue
                    count += 1
                    if count > 100000:
                        raise ValueError("Workspace fingerprint exceeds 100,000 files")
                    stat = file.stat()
                    key = [
                        file.relative_to(path).as_posix(),
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                    ]
                    digest.update(json.dumps(key).encode())
            return ["directory", count, digest.hexdigest()]
        stat = path.stat()
        return [
            stat.st_size,
            stat.st_mtime_ns,
            self.reports[self.paths.index(path)]["source"].get("probe_sha256"),
        ]

    def save(self, state):
        if not isinstance(state, dict):
            raise TypeError("Invalid view state")
        paths = []
        for path, fingerprint, report in zip(
            self.paths, self.fingerprints, self.reports, strict=True
        ):
            if not path.is_relative_to(self.root):
                raise ValueError("Start with --root containing all the selected paths")
            paths.append(
                {
                    "path": path.relative_to(self.root).as_posix(),
                    "fingerprint": fingerprint,
                    "confirmed": report["spec"].get("confirmed", {}),
                }
            )
        data = json.dumps(portable({"version": 1, "sources": paths, "state": state}))
        if len(data) > 262144:
            raise ValueError("Workspace exceeds 256 KiB")
        if not self.loaded:
            with os.fdopen(
                os.open(self.saved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
            ) as stream:
                stream.write(data)
        else:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.saved.parent, delete=False
            ) as stream:
                stream.write(data)
            os.replace(stream.name, self.saved)
        self.loaded = True
        return {"workspace": self.saved.name}

    def browse(self, path, q="", page=0):
        if not 0 <= page <= 2000 or len(q) > 512:
            raise ValueError("Invalid folder query")
        directory = self.resolve(path)
        key = directory, directory.stat().st_mtime_ns
        listing = self.listing
        if not listing or listing[0] != key:
            with os.scandir(directory) as children:
                ordered = sorted(
                    (not child.is_dir(follow_symlinks=False), child.name)
                    for child in islice(children, 100001)
                )
            if len(ordered) > 100000:
                raise ValueError("Choose a folder with at most 100,000 entries")
            listing = self.listing = (
                key,
                [name for _, name in ordered if not name.startswith(".")],
            )
        needle = q.casefold()
        names = [name for name in listing[1] if needle in name.casefold()]
        entries = []
        start = page * 50
        for name in names[start : start + 50]:
            p = directory / name
            if p.is_symlink() or not (p.is_dir() or p.is_file()):
                continue
            item = {
                "name": p.name,
                "path": p.relative_to(self.root).as_posix(),
                "directory": p.is_dir(),
                "size": p.stat().st_size,
            }
            if p.is_file() and len(entries) < 16:
                try:
                    item["format"] = probe(p)["structure"]["format"]
                except (ValueError, OSError):
                    pass
            entries.append(item)
        recent = [
            p.relative_to(self.root).as_posix()
            for p in self.paths
            if p.is_relative_to(self.root)
        ]
        if not recent and self.saved.is_file():
            try:
                recent = [
                    self.resolve(item["path"]).relative_to(self.root).as_posix()
                    for item in self.read_saved()["sources"]
                ]
            except (ValueError, OSError, KeyError, TypeError):
                pass
        return {
            "entries": sorted(entries, key=lambda r: (not r["directory"], r["name"])),
            "recent": recent,
            "more": start + 50 < len(names),
        }

    def index(self, value):
        if type(value) is not int or not 0 <= value < len(self.paths):
            raise ValueError("Unknown selection")
        return value

    def confirm(self, active, values):
        if (
            not isinstance(values, dict)
            or len(json.dumps(values, allow_nan=False)) > 65536
            or set(values) & {"__proto__", "prototype", "constructor"}
        ):
            raise ValueError("Invalid confirmation")
        report = self.reports[active]
        confirmed = portable(values)
        if report["kind"] == "dataset" and report["spec"].get("fields"):
            roles = {
                key: confirmed[key]
                for key in ("label", "split", "id")
                if isinstance(confirmed.get(key), str) and confirmed[key]
            }
            if roles != report["settings"].get("roles", {}):
                path = self.paths[active]
                if self.fingerprint(path) != self.fingerprints[active]:
                    raise ValueError(
                        "Source changed. Reopen it before confirming fields."
                    )
                report = inspect(path, output=self.cache / str(active), roles=roles)
        self.reports[active] = report | {
            "spec": report["spec"] | {"confirmed": confirmed}
        }
        return self.reports[active]

    def post(self, operation, data):
        if operation == "confirm":
            with self.lock:
                return self.confirm(self.index(data["active"]), data["values"])
        if operation == "open":
            with self.lock:
                self.add(self.resolve(data["path"]))
                return {"reports": self.reports}
        if operation == "save":
            with self.lock:
                return self.save(data["state"])
        if operation == "page":
            active = self.index(data.pop("active"))
            return page(self.cache / str(active), **data)
        if operation == "compare":
            a, b = self.index(data["left"]), self.index(data["right"])
            if data["action"] == "check":
                return check(self.reports[a], self.reports[b])
            if data["action"] == "diff":
                return diff(self.paths[a], self.paths[b])
        raise ValueError("Unknown operation")


def application(workspace, port=0):
    prefix = "/" + secrets.token_urlsafe(32) + "/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, value, status=200, mime="application/json"):
            data = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, allow_nan=False).encode()
            )
            self.send_response(status)
            for name, v in {
                "Content-Type": mime,
                "Content-Length": str(len(data)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Resource-Policy": "same-origin",
            }.items():
                self.send_header(name, v)
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self):
            url = urlsplit(self.path)
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin", origin) != origin
                or self.headers.get("Sec-Fetch-Site", "none")
                not in {"none", "same-origin"}
                or not url.path.startswith(prefix)
            ):
                return self.send({"error": "Not found"}, 404)
            op = url.path[len(prefix) :]
            try:
                if self.command == "POST":
                    length = int(self.headers.get("Content-Length", "0"))
                    if (
                        not 0 < length <= 65536
                        or self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError("Send up to 64 KiB of JSON")
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError("Expected an object")
                    return self.send(workspace.post(op, body))
                query = parse_qs(url.query, max_num_fields=4)
                path = query.get("path", [""])[0]
                if not op:
                    html = render(
                        {
                            "local": True,
                            "reports": workspace.reports,
                            "workspace": workspace.saved.stem,
                            "state": workspace.state,
                        }
                    )
                    return self.send(html.encode(), mime="text/html; charset=utf-8")
                if op == "browse":
                    return self.send(
                        workspace.browse(
                            path,
                            query.get("q", [""])[0],
                            int(query.get("page", ["0"])[0]),
                        )
                    )
                if op == "image":
                    active = workspace.index(int(query["active"][0]))
                    if "image" not in workspace.reports[active]["modalities"]:
                        raise ValueError("Select an image dataset")
                    size = query.get("size", ["full"])[0]
                    if size not in ("thumb", "full"):
                        raise ValueError("Choose thumb or full")
                    return self.send(
                        thumbnail(
                            workspace.paths[active],
                            path,
                            cache=workspace.cache / "thumbnails"
                            if size == "thumb"
                            else None,
                            full=size == "full",
                        ),
                        mime="image/webp",
                    )
                return self.send({"error": "Not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
                return self.send({"error": portable(str(exc))}, 400)

        do_GET = do_POST = dispatch

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = f"127.0.0.1:{server.server_port}"
    origin = f"http://{host}"
    return server, origin + prefix


def serve(sources, root, port, open_browser):
    with tempfile.TemporaryDirectory(prefix="lens-") as cache:
        workspace = Workspace(sources, root, cache)
        server, url = application(workspace, port)
        with server:
            if open_browser:
                webbrowser.open(url)
            else:
                print(url, flush=True)
            server.serve_forever()
