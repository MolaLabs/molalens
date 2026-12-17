"""A single in-memory snapshot on the loopback interface."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit


class _Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(403)
            return False
        if urlsplit(self.path).path != "/":
            self.send_error(404)
            return False
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.server.report)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "img-src data:; media-src data:; font-src data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        return True

    def do_GET(self):
        if self.do_HEAD():
            self.wfile.write(self.server.report)

    def log_message(self, *args):
        pass


class Viewer:
    """A stoppable server for one HTML report."""

    def __init__(self, html, port=0):
        if not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError("Choose a port from 0 to 65535")
        self._http = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self._http.authority = f"127.0.0.1:{self._http.server_port}"
        self._http.report = html.encode("utf-8")
        self.url = f"http://{self._http.authority}/"
        self._thread = Thread(target=self._http.serve_forever, args=(0.1,), daemon=True, name="molamodel")
        self._thread.start()

    def close(self):
        if self._thread.is_alive():
            self._http.shutdown()
            self._thread.join()
        self._http.server_close()
        self._http.report = b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return self.url if self._thread.is_alive() else "Viewer closed"

    def _repr_html_(self):
        if not self._thread.is_alive():
            return "Viewer closed"
        return f'<a href="{self.url}" target="_blank" rel="noopener">Open local report</a>'

    def wait(self):
        while self._thread.is_alive():
            self._thread.join(0.25)
