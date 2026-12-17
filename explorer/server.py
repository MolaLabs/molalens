"""Local MolaLens explorer. Run python server.py --library reports --port 4135."""

import argparse
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
LIMIT = 128 * 1024**2
REPORT_LIMIT = 16 * 1024**2
FORMATS = {
    ".csv",
    ".tsv",
    ".parquet",
    ".arrow",
    ".npz",
    ".xyz",
    ".wav",
    ".mp4",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".onnx",
    ".safetensors",
}
SLOT = threading.BoundedSemaphore(1)


def catalog(root):
    rows = []
    for path in root.glob("*/meta.json"):
        if not re.fullmatch(r"[a-z0-9-]+", path.parent.name):
            continue
        meta = json.loads(path.read_bytes())
        rows.append(dict(meta, id=path.parent.name))
    return sorted(rows, key=lambda x: x["created"], reverse=True)


def publish(root, tmp, name, filename, digest, kind, options, panels=None):
    rows = [r for r in catalog(root) if r["kind"] == kind and r["name"] == name]
    key = hashlib.sha256(
        json.dumps([name, digest, kind, options], sort_keys=True).encode()
    ).hexdigest()[:24]
    if (root / key / "meta.json").is_file():
        return key
    revision = max((x["version"] for x in rows), default=0) + 1
    meta = {
        "name": name,
        "kind": kind,
        "source": filename,
        "version": revision,
        "created": time.time(),
        "sha256": digest,
        "options": options,
        "files": ["mola.json"],
    }
    if panels:
        meta["panels"] = panels
        meta["files"].append("view.html")
    if (tmp / "heads.npz").is_file():
        meta["files"].append("heads.npz")
    (tmp / "meta.json").write_text(json.dumps(meta))
    tmp.rename(root / key)
    return key


def process(root, stream, length, args):
    filename = Path(args["file"]).name
    ext = Path(filename).suffix.lower()
    name = args.get("name", "").strip() or Path(filename).stem
    if ext not in FORMATS or not 1 <= len(name) <= 120 or len(filename) > 250:
        raise ValueError("Check the file type and entry name.")
    if not 0 < length <= (REPORT_LIMIT if ext == ".json" else LIMIT):
        raise ValueError(
            "Choose a nonempty file up to 128 MiB or a JSON report up to 16 MiB."
        )
    options = {
        k: v
        for k, v in args.items()
        if k in {"target", "positive", "split", "sample"} and v
    }
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder)
        src = tmp / ("input" + ext)
        checksum = hashlib.sha256()
        with src.open("wb") as out:
            while length:
                part = stream.read(min(length, 1024**2))
                if not part:
                    raise ValueError("The upload ended early.")
                checksum.update(part)
                out.write(part)
                length -= len(part)
        dest = tmp / "ready"
        dest.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "profile_file.py"),
                str(src),
                str(dest),
                json.dumps(options),
            ],
            check=False,
            capture_output=True,
            timeout=100,
            text=True,
        )
        if result.returncode or result.stdout.strip() not in ("models", "datasets"):
            raise ValueError(
                result.stderr.strip()[-260:] or "The profiler could not read this file."
            )
        panels = (
            ["Attention heads"]
            if ext == ".npz"
            else ["Graph"]
            if (dest / "view.html").is_file()
            else None
        )
        return publish(
            root,
            dest,
            name,
            filename,
            checksum.hexdigest(),
            result.stdout.strip(),
            options,
            panels,
        )


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, status=200, mime="application/json", download=None):
        if mime == "application/json" and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:; font-src 'self' data:; media-src data:; "
            "frame-src 'self'; frame-ancestors 'self'; form-action 'none'; base-uri 'none'",
        )
        if download:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{download}"'
            )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority:
            return self.reply({}, 403)
        url = urlsplit(self.path)
        if url.path == "/api/catalog":
            return self.reply(catalog(self.server.root))
        assets = {
            "/": "index.html",
            "/app.css": "app.css",
            "/app.js": "app.js",
            "/geist.woff2": "geist.woff2",
        }
        if url.path in assets:
            path = ROOT / "dist" / assets[url.path]
        else:
            match = re.fullmatch(
                r"/files/([a-z0-9-]+)/(mola\.json|view\.html|heads\.npz)", url.path
            )
            if not match:
                return self.reply({}, 404)
            path = self.server.root / match[1] / match[2]
        if not path.is_file():
            return self.reply({}, 404)
        return self.reply(
            path.read_bytes(),
            mime=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            download=path.name if url.query == "download" else None,
        )

    do_HEAD = do_GET

    def do_POST(self):
        url = urlsplit(self.path)
        if (
            self.headers.get("Host") != self.server.authority
            or self.headers.get("Origin") != "http://" + self.server.authority
            or self.headers.get("X-Mola-Import") != "1"
            or url.path != "/api/import"
        ):
            return self.reply({}, 403)
        if not SLOT.acquire(False):
            return self.reply(
                {"error": "Another profile is running. Try again when it finishes."},
                409,
            )
        try:
            self.connection.settimeout(45)
            args = {k: v[0] for k, v in parse_qs(url.query).items()}
            key = process(
                self.server.root,
                self.rfile,
                int(self.headers.get("Content-Length", "0")),
                args,
            )
            self.reply({"id": key}, 201)
        except (ValueError, KeyError) as exc:
            self.reply({"error": str(exc)}, 400)
        except (TimeoutError, subprocess.TimeoutExpired):
            self.reply({"error": "Profiling timed out. Try a smaller file."}, 408)
        except OSError:
            self.reply(
                {"error": "Could not save this report. Check the library directory."},
                500,
            )
        finally:
            SLOT.release()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library", type=Path, default=ROOT / "library")
    cli.add_argument("--port", type=int, default=4135)
    opts = cli.parse_args()
    os.umask(0o077)
    opts.library.mkdir(exist_ok=True, parents=True)
    with ThreadingHTTPServer(("127.0.0.1", opts.port), Handler) as http:
        http.root = opts.library.resolve()
        http.authority = f"127.0.0.1:{http.server_port}"
        print(f"http://{http.authority}", flush=True)
        http.serve_forever()
