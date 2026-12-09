"""Loopback-only HTTP console. No framework install or public robot endpoint."""
from __future__ import annotations

import argparse
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

from .errors import PlatformError
from .paths import WorkspacePaths
from .registry import ProjectRegistry
from .web_control import ControlError, WebController, read_results


class ConsoleServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, controller):
        self.controller = controller
        self.token = secrets.token_urlsafe(32)
        self._result_cache = (0.0, None)
        self._cache_lock = threading.Lock()
        super().__init__(address, ConsoleHandler)

    def results(self):
        with self._cache_lock:
            now = time.monotonic()
            if now - self._result_cache[0] > 3:
                self._result_cache = (now, read_results(self.controller.registry))
            return self._result_cache[1]


class ConsoleHandler(BaseHTTPRequestHandler):
    server_version = "ChenjiahuiWeb/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format, *args):
        pass  # Runtime logs are exposed through the controller; no access-log clutter.

    def _trusted_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _headers(self, status, mime, length, **extra):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; "
                         "style-src 'self'; connect-src 'self'; img-src 'self' data:; "
                         "media-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        for key, value in extra.items():
            self.send_header(key.replace("_", "-"), str(value))
        self.end_headers()

    def _json(self, value, status=200):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def do_GET(self):
        if not self._trusted_host():
            self._json({"error": "Invalid Host"}, 403)
            return
        route = urlsplit(self.path)
        try:
            if route.path == "/api/bootstrap":
                self._json({"token": self.server.token, "catalog": self.server.controller.catalog()})
            elif route.path == "/api/state":
                self._json(self.server.controller.snapshot())
            elif route.path == "/api/results":
                self._json(self.server.results())
            elif route.path == "/api/video":
                relative = parse_qs(route.query).get("path", [""])[0]
                allowed = {p for row in self.server.results()["rows"] for p in row["videos"]}
                if relative not in allowed:
                    raise ControlError("找不到该测评视频")
                paths = self.server.controller.registry.paths
                target = paths.contained(relative)
                paths.require_no_symlink_components(paths.root / relative)
                self._file(target, video=True)
            elif route.path in {"/", "/app.js", "/style.css"}:
                name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[route.path]
                self._file(Path(__file__).with_name("web") / name)
            else:
                self._json({"error": "Not found"}, 404)
        except (PlatformError, OSError, ValueError) as exc:
            self._json({"error": str(exc)}, 400)

    def _file(self, path, video=False):
        with path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            start, end, status = 0, size - 1, 200
            byte_range = self.headers.get("Range") if video else None
            if byte_range:
                import re
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range)
                if not match:
                    self._headers(416, "text/plain", 0, Content_Range=f"bytes */{size}")
                    return
                start = int(match[1])
                end = min(int(match[2]) if match[2] else size - 1, size - 1)
                if start > end:
                    self._headers(416, "text/plain", 0, Content_Range=f"bytes */{size}")
                    return
                status = 206
            extra = {"Accept_Ranges": "bytes"} if video else {}
            if status == 206:
                extra["Content_Range"] = f"bytes {start}-{end}/{size}"
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._headers(status, mime, max(0, end - start + 1), **extra)
            source.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = source.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if (not self._trusted_host()
            or origin is not None and origin != f"http://{self.headers.get('Host')}"
            or not secrets.compare_digest(self.headers.get("X-Console-Token", ""), self.server.token)):
            self._json({"error": "Invalid origin or console token"}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                raise ControlError("请求须为不超过 8 KiB 的 JSON")
            body = json.loads(self.rfile.read(length), parse_constant=lambda _: None)
            if not isinstance(body, dict):
                raise ControlError("请求必须是 JSON 对象")
            controller = self.server.controller
            route = urlsplit(self.path).path
            client = body.get("client", "")
            if route == "/api/claim":
                controller.claim(client)
            elif route == "/api/heartbeat":
                controller.heartbeat(client)
            elif route == "/api/select":
                controller.select(client, body.get("revision"), body.get("project"),
                                  body.get("model"), body.get("asset"))
            elif route == "/api/action":
                controller.action(client, body.get("revision"), body.get("action"),
                                  body.get("request_id"), body.get("review"), body.get("prompts"))
            else:
                self._json({"error": "Not found"}, 404)
                return
            self._json(controller.snapshot())
        except (PlatformError, ValueError, TypeError, KeyError, OSError) as exc:
            self._json({"error": str(exc)}, 409)


def serve(registry: ProjectRegistry, port: int = 8765) -> None:
    # One process across ports, with no persistent service registration.
    lock_path = registry.paths.storage_path("state/runtime/web/console.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    registry.paths.require_no_symlink_components(lock_path)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ControlError("网页控制服务已经运行，请打开现有页面") from exc
        controller = WebController(registry)
        server = ConsoleServer(("127.0.0.1", port), controller)
        done = threading.Event()

        def watchdog():
            while not done.wait(0.5):
                controller.tick()

        def stop(signum=None, frame=None):
            threading.Thread(target=server.shutdown, daemon=True).start()

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        threading.Thread(target=watchdog, name="web-watchdog", daemon=True).start()
        print(f"Chenjiahui Web: http://127.0.0.1:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever(poll_interval=0.25)
        finally:
            done.set()
            try:
                controller.close()
            finally:
                server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    serve(ProjectRegistry(WorkspacePaths.discover()), parser.parse_args().port)
