"""A configurable localhost HTTP server for resource-layer download tests.

The server serves a single byte payload with optional Range support, ETag /
Last-Modified validators, a programmable sequence of transient failures, an
artificial delay and a request counter. Everything stays on 127.0.0.1.
"""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class DownloadServer:
    """Threaded localhost server exposing one payload at ``/file``."""

    def __init__(self, payload: bytes, *, etag="v1", last_modified="Mon, 01 Jan 2024 00:00:00 GMT",
                 support_range=True, ignore_range=False, fail_sequence=None, delay=0.0,
                 truncate_after=None):
        self.payload = payload
        self.etag = etag
        self.last_modified = last_modified
        self.support_range = support_range
        self.ignore_range = ignore_range
        self.fail_sequence = list(fail_sequence or [])
        self.delay = delay
        self.truncate_after = truncate_after
        self.request_count = 0
        self.range_headers = []
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/file"

    def __enter__(self):
        server = self
        import time

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with server._lock:
                    server.request_count += 1
                    server.range_headers.append(self.headers.get("Range"))
                    if server.fail_sequence:
                        status = server.fail_sequence.pop(0)
                    else:
                        status = None
                if server.delay:
                    time.sleep(server.delay)
                if status is not None:
                    if status == "reset":
                        # Simulate a dropped connection mid-handshake.
                        self.close_connection = True
                        return
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = server.payload
                range_header = self.headers.get("Range")
                start = 0
                partial = False
                if range_header and server.support_range and not server.ignore_range:
                    try:
                        spec = range_header.split("=", 1)[1]
                        start = int(spec.split("-", 1)[0])
                        partial = True
                    except (IndexError, ValueError):
                        partial = False
                body = data[start:] if partial else data
                if partial:
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("ETag", server.etag)
                self.send_header("Last-Modified", server.last_modified)
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if server.truncate_after is not None:
                    self.wfile.write(body[:server.truncate_after])
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
