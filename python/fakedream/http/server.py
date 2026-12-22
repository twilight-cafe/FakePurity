"""A small threaded HTTP server: routing, CORS, JSON envelopes, chunked streams.

Only :mod:`http.server` from the standard library is used, which keeps the process
dependency-free and makes the request lifecycle easy to reason about: one thread per
connection, one router, one place that turns exceptions into error envelopes.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from ..errors import (
    CommandError,
    ErrorCode,
    invalid,
    parse_error,
)

MAX_JSON_BODY = 4 * 1024 * 1024
MAX_UPLOAD_BODY = 64 * 1024 * 1024


@dataclass
class Request:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes
    params: dict[str, str] = field(default_factory=dict)

    def q(self, name: str, default: Optional[str] = None) -> Optional[str]:
        values = self.query.get(name)
        if not values:
            return default
        return values[-1]

    def flag(self, name: str) -> bool:
        raw = self.q(name)
        return raw is not None and raw.lower() in ("1", "true", "yes", "on")

    def json(self) -> Any:
        if not self.body:
            return {}
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            # ``json`` recurses per nesting level, so a deeply nested document
            # raises RecursionError rather than a JSONDecodeError; a body too
            # deep to parse is bad input, not an internal error.
            raise parse_error("request body is not valid JSON", str(exc)) from exc

    def page(self, *, default_limit: int = 100, max_limit: int = 500) -> tuple[int, int]:
        return parse_page(self, default_limit=default_limit, max_limit=max_limit)


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)
    stream: Optional[Callable[[Callable[[bytes], None]], None]] = None
    on_close: Optional[Callable[[], None]] = None


def json_response(payload: Any, status: int = 200) -> Response:
    return Response(
        status=status,
        body=json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
    )


def ok(payload: dict[str, Any]) -> Response:
    return json_response({"ok": True, "data": payload})


def _error_response(error: CommandError) -> Response:
    return json_response(
        {"ok": False, "error": error.to_error()},
        status=error.code.http_status,
    )


def parse_page(request: Request, *, default_limit: int = 100, max_limit: int = 500) -> tuple[int, int]:
    page = request.q("page")
    page_size = request.q("page_size")
    offset = request.q("offset")
    limit = request.q("limit")
    if (page is not None or page_size is not None) and (offset is not None or limit is not None):
        raise invalid(
            "use either offset/limit or page/page_size, not both",
            "mixing the two pagination styles would be ambiguous",
        )
    if page is not None or page_size is not None:
        page_number = _positive(page, "page", 1)
        size = _positive(page_size, "page_size", default_limit)
        if size > max_limit:
            raise invalid(f"page_size must be <= {max_limit}", str(size))
        return (page_number - 1) * size, size
    start = _positive(offset, "offset", 0, allow_zero=True)
    count = _positive(limit, "limit", default_limit, allow_zero=False)
    if count > max_limit:
        raise invalid(f"limit must be <= {max_limit}", str(count))
    return start, count


def _positive(raw: Optional[str], name: str, default: int, *, allow_zero: bool = False) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise invalid(f"query parameter '{name}' must be an integer", str(raw)) from exc
    if value < 0 or (value == 0 and not allow_zero):
        raise invalid(f"query parameter '{name}' must be positive", str(value))
    return value


class Router:
    def __init__(self) -> None:
        self._routes: list[tuple[str, tuple[str, ...], Callable[[Request], Response]]] = []

    def add(self, method: str, pattern: str, handler: Callable[[Request], Response]) -> None:
        parts = tuple(part for part in pattern.strip("/").split("/") if part)
        self._routes.append((method.upper(), parts, handler))

    def get(self, pattern: str, handler: Callable[[Request], Response]) -> None:
        self.add("GET", pattern, handler)

    def post(self, pattern: str, handler: Callable[[Request], Response]) -> None:
        self.add("POST", pattern, handler)

    def delete(self, pattern: str, handler: Callable[[Request], Response]) -> None:
        self.add("DELETE", pattern, handler)

    def match(self, method: str, path: str) -> tuple[Optional[Callable[[Request], Response]], dict[str, str], list[str]]:
        parts = tuple(part for part in path.strip("/").split("/") if part)
        allowed: list[str] = []
        for route_method, pattern, handler in self._routes:
            params = _match(pattern, parts)
            if params is None:
                continue
            if route_method != method.upper():
                allowed.append(route_method)
                continue
            return handler, params, []
        return None, {}, allowed


def _match(pattern: Iterable[str], parts: Iterable[str]) -> Optional[dict[str, str]]:
    pattern_list = list(pattern)
    part_list = list(parts)
    if len(pattern_list) != len(part_list):
        return None
    params: dict[str, str] = {}
    for expected, actual in zip(pattern_list, part_list):
        if expected.startswith(":"):
            params[expected[1:]] = unquote(actual)
            continue
        if expected != actual:
            return None
    return params


class App:
    """Router plus the static fallback and the shared command context."""

    def __init__(self, router: Router, static_root: Optional[Path] = None, context: Any = None) -> None:
        self.router = router
        self.static_root = static_root
        self.context = context

    def handle(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return Response(status=204, headers=_cors_headers(request))
        handler, params, allowed = self.router.match(request.method, request.path)
        if handler is None and request.method == "HEAD":
            # HEAD is GET without the body; only ``/v1/events`` needs its own
            # handler because the GET route streams.
            handler, params, allowed = self.router.match("GET", request.path)
        if handler is None:
            if allowed:
                response = json_response(
                    {
                        "ok": False,
                        "error": {
                            "code": "kInvalidArgument",
                            "number": 1000,
                            "message": f"method {request.method} is not allowed on {request.path}",
                        },
                    },
                    status=405,
                )
                response.headers["Allow"] = ", ".join(sorted(set(allowed)) + ["OPTIONS"])
                return response
            if request.method in ("GET", "HEAD"):
                static = self._static(request)
                if static is not None:
                    return static
            return json_response(
                {
                    "ok": False,
                    "error": {
                        "code": "kNotFound",
                        "number": 1001,
                        "message": f"no route matches {request.path}",
                    },
                },
                status=404,
            )
        request.params = params
        try:
            return handler(request)
        except CommandError as error:
            return json_response(
                {"ok": False, "error": error.to_error()},
                status=error.code.http_status,
            )

    def _static(self, request: Request) -> Optional[Response]:
        if self.static_root is None or not self.static_root.is_dir():
            return None
        relative = request.path.lstrip("/") or "index.html"
        if any(ord(char) < 32 or ord(char) == 127 for char in relative):
            # A percent-encoded NUL reaches ``os.stat`` as ValueError on POSIX;
            # an unmatched URL with control characters is simply not a file.
            return None
        target = (self.static_root / relative).resolve()
        root = self.static_root.resolve()
        if root != target and root not in target.parents:
            return None
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            return None
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return Response(status=200, body=target.read_bytes(), content_type=content_type)


def _cors_headers(request: Request) -> dict[str, str]:
    origin = request.headers.get("origin", "*")
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Accept, Authorization",
        "Access-Control-Max-Age": "600",
        "Vary": "Origin",
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FakeDream/1.0"

    #: Seconds a socket may stay silent.  A client that announces a body and
    #: never sends it would otherwise pin this thread for the process lifetime.
    timeout = 60

    # -- plumbing --------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        if getattr(self.server, "access_log", False):
            self.server.logger.info("%s - %s", self.address_string(), format % args)

    def _read_body(self) -> bytes:
        length = self.headers.get("Content-Length")
        if length is None:
            return b""
        try:
            size = int(length)
        except ValueError as exc:
            self.close_connection = True
            raise invalid("Content-Length is not a number", str(length)) from exc
        if size < 0:
            self.close_connection = True
            raise invalid("Content-Length must not be negative")
        limit = MAX_UPLOAD_BODY if self.path.startswith("/v1/workspaces/") else MAX_JSON_BODY
        if size > limit:
            # The body is deliberately not read, so this connection can no longer
            # be framed: close it instead of parsing the body as the next request.
            self.close_connection = True
            raise CommandError(
                ErrorCode.kResourceLimitExceeded,
                f"request body exceeds {limit} bytes",
                "upload large files by copying them into data/ instead",
            )
        return self.rfile.read(size) if size else b""

    def handle_one_request(self) -> None:
        # A client may close (or reset) a keep-alive connection between requests,
        # or stall mid-request; neither is a server error worth a traceback.  Only
        # request-line parsing runs outside ``_dispatch``, so an OSError here is
        # always the socket itself.
        try:
            super().handle_one_request()
        except OSError:
            self.close_connection = True

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._dispatch("OPTIONS")

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    # Methods the API does not implement still have to answer with the JSON
    # envelope: ``BaseHTTPRequestHandler`` would otherwise emit an HTML 501 page.
    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_TRACE(self) -> None:  # noqa: N802
        self._dispatch("TRACE")

    def do_CONNECT(self) -> None:  # noqa: N802
        self._dispatch("CONNECT")

    def _dispatch(self, method: str) -> None:
        parsed = urlsplit(self.path)
        request = Request(
            method=method,
            path=unquote(parsed.path),
            query=parse_qs(parsed.query, keep_blank_values=True),
            headers={key.lower(): value for key, value in self.headers.items()},
            body=b"",
        )
        try:
            request.body = self._read_body()
        except OSError:
            # ``rfile`` raises a plain OSError ("cannot read from timed out
            # object") once the socket timeout fires; nothing can be written back.
            self.close_connection = True
            return
        except CommandError as error:
            self._write(method, request, _error_response(error))
            return
        try:
            # ``App.handle`` already turns a CommandError from a handler into the
            # JSON envelope; anything reaching here is unexpected.
            response = self.server.app.handle(request)
        except Exception as error:  # noqa: BLE001 - never leak a traceback to a client
            self.server.logger.exception("unhandled error while serving %s", self.path)
            response = json_response(
                {
                    "ok": False,
                    "error": {
                        "code": ErrorCode.kInternal.code,
                        "number": ErrorCode.kInternal.number,
                        "message": "internal error",
                        "detail": f"{type(error).__name__}: {error}",
                    },
                },
                status=500,
            )
        self._write(method, request, response)

    def _write(self, method: str, request: Request, response: Response) -> None:
        cors = _cors_headers(request)
        headers = {**cors, **response.headers}
        if self.close_connection:
            headers["Connection"] = "close"
        try:
            self.send_response(response.status)
            for key, value in headers.items():
                self.send_header(key, value)
            if response.stream is not None:
                self.send_header("Content-Type", response.content_type)
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    response.stream(lambda chunk: self._chunk(chunk))
                    self._chunk(b"")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    if response.on_close is not None:
                        response.on_close()
                return
            body = b"" if method == "HEAD" else response.body
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _chunk(self, payload: bytes) -> None:
        if payload:
            self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
            self.wfile.write(payload)
            self.wfile.write(b"\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class Server:
    def __init__(self, app: App, host: str, port: int, *, logger: Any, access_log: bool = False) -> None:
        self.app = app
        self.httpd = ThreadingHTTPServer((host, port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.app = app
        self.httpd.logger = logger
        self.httpd.access_log = access_log
        self._thread: Optional[threading.Thread] = None
        self._stopped = False

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def host(self) -> str:
        return str(self.httpd.server_address[0])

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="fakedream-http", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
