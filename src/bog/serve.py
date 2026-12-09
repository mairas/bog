"""`bog serve`: the read model as JSON, and the page that shows it, on
loopback only.

The page and its assets hold no data and need no token. `/api/*` needs the
per-launch token as `Authorization: Bearer`; the page reads it from the URL
fragment, which the browser never sends. No cookie: one set by a 127.0.0.1
port is sent to every other. The Host check stops DNS rebinding, Fetch
Metadata and Origin stop other pages, and the token stops other local users
and processes.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import secrets
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import traceback
import webbrowser
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import parse_qs, urlsplit

from bog import observe
from bog.store.files import MAX_ID

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

HOST = "127.0.0.1"
HANDLER_TIMEOUT_S = 30
API = "/api/"
SESSIONS = "/api/sessions"
MAX_OFFSET_DIGITS = 9
TOKEN_MESSAGE = "This page needs the link `bog serve` printed in its terminal."
INTERNAL_MESSAGE = "bog serve failed; see its terminal."
JSON_TYPE = "application/json; charset=utf-8"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}
# Values of Sec-Fetch-Site that a request from our own page or the user's own
# action carries; cross-site, same-site and anything unknown are refused.
OWN_SITES = frozenset({"same-origin", "none"})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        observer: observe.Observer,
        token: str,
        port: int,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.observer = observer
        self.token = token.encode()
        self.now = now
        web = resources.files("bog").joinpath("web")
        self.assets = {path: (web.joinpath(name).read_bytes(), kind) for path, (name, kind) in ASSETS.items()}
        super().__init__((HOST, port), Handler)
        self.port = cast(tuple[str, int], self.server_address)[1]
        self.hosts = frozenset({f"{HOST}:{self.port}", f"localhost:{self.port}"})
        self.origins = frozenset(f"http://{host}" for host in self.hosts)

    def server_bind(self) -> None:
        # HTTPServer's own looks the host up in DNS, which a loopback server never needs.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = HOST, cast(tuple[str, int], self.server_address)[1]


class Handler(BaseHTTPRequestHandler):
    timeout = HANDLER_TIMEOUT_S

    @property
    def app(self) -> Server:
        return cast(Server, self.server)

    def version_string(self) -> str:
        return "bog"

    def log_message(self, format: str, *args: object) -> None:
        """Nothing: a request line holds paths, and a header the token."""

    def end_headers(self) -> None:
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """The base class's errors, such as a malformed request line, as JSON with no detail."""
        status = HTTPStatus(code)
        self._error(status, status.phrase.lower().replace(" ", "-"), status.phrase)

    def do_GET(self) -> None:
        self._handle()

    def do_HEAD(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    def do_PATCH(self) -> None:
        self._handle()

    def do_OPTIONS(self) -> None:
        self._handle()

    def _handle(self) -> None:
        try:
            self._respond()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal", INTERNAL_MESSAGE)

    def _respond(self) -> None:
        if self.headers.get("Host") not in self.app.hosts:
            return self._error(HTTPStatus.FORBIDDEN, "host", "Unknown host.")
        if self.command not in ("GET", "HEAD"):
            return self._error(HTTPStatus.METHOD_NOT_ALLOWED, "method", "Only GET and HEAD.", {"Allow": "GET, HEAD"})
        parts = urlsplit(self.path)
        if self._cross_site(parts.path):
            return self._error(HTTPStatus.FORBIDDEN, "cross-site", "Requests from other sites are refused.")
        if not parts.path.startswith(API):
            asset = self.app.assets.get(parts.path) if self.path.startswith("/") else None
            if asset is None:
                return self._not_found()
            return self._send(HTTPStatus.OK, *asset)
        if not self._authorized():
            return self._error(HTTPStatus.FORBIDDEN, "token", TOKEN_MESSAGE)
        self._api(parts.path, parse_qs(parts.query, keep_blank_values=True))

    def _cross_site(self, path: str) -> bool:
        """A request another site made, except a top-level navigation to the
        page, which holds no data; the browser-open redirect file is itself
        a cross-site initiator."""
        headers = self.headers
        if path == "/" and headers.get("Sec-Fetch-Mode") == "navigate" and headers.get("Sec-Fetch-Dest") == "document":
            return False
        site = headers.get("Sec-Fetch-Site")
        if site is not None:
            return site not in OWN_SITES
        origin = headers.get("Origin")
        return origin is not None and origin not in self.app.origins

    def _authorized(self) -> bool:
        scheme, _, token = (self.headers.get("Authorization") or "").partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(token.encode(), self.app.token)

    def _api(self, path: str, query: dict[str, list[str]]) -> None:
        observer, now = self.app.observer, self.app.now()
        if path == SESSIONS:
            self._sessions(query, now)
        elif path.startswith(SESSIONS + "/"):
            session = path.removeprefix(SESSIONS + "/")
            version = observer.feed_version(session, now) if session and "/" not in session else None
            if version is None:
                return self._not_found()
            etag = _etag(version)
            if self._fresh(etag):
                return
            feed = observer.feed(session, now)
            if feed is None:
                return self._not_found()
            self._json(feed, etag)
        elif path.startswith("/api/memories/"):
            memory_id = _memory_id(path.removeprefix("/api/memories/"))
            view = observer.memory(memory_id) if memory_id is not None else None
            if view is None:
                return self._not_found()
            self._json(view)
        elif path == "/api/search":
            self._json(observer.search(query.get("q", [""])[0]))
        else:
            self._not_found()

    def _sessions(self, query: dict[str, list[str]], now: datetime) -> None:
        """The list; its every error names the projects directory, so a page
        whose first load failed can still say which directory it reads."""
        observer = self.app.observer
        shown = {"projects": observer.shown_projects}
        text = query.get("q", [""])[0]
        offset = _count(query.get("offset", ["0"])[0])
        if offset is None:
            return self._error(HTTPStatus.BAD_REQUEST, "bad-request", "offset is not a count.", fields=shown)
        try:
            etag = _etag(observer.sessions_version(now), text, offset)
            if not self._fresh(etag):
                self._json(observer.sessions(now, text, offset), etag)
        except observe.ProjectsUnreadable as e:
            message = f"Could not read {e.projects}: {e.reason}."
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "projects", message, fields={**shown, "reason": e.reason})
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal", INTERNAL_MESSAGE, fields=shown)

    def _fresh(self, etag: str) -> bool:
        """Answers 304 when the client holds this version."""
        held = self.headers.get("If-None-Match")
        if held is None or etag not in (tag.strip().removeprefix("W/") for tag in held.split(",")):
            return False
        self.send_response(HTTPStatus.NOT_MODIFIED)
        self.send_header("ETag", etag)
        self.end_headers()
        return True

    def _json(self, data: DataclassInstance, etag: str | None = None) -> None:
        body = json.dumps(asdict(data), ensure_ascii=False).encode()
        self._send(HTTPStatus.OK, body, JSON_TYPE, {"ETag": etag} if etag else {})

    def _not_found(self) -> None:
        self._error(HTTPStatus.NOT_FOUND, "not-found", "Not found.")

    def _error(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
        fields: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps({"error": code, "message": message, **(fields or {})}, ensure_ascii=False).encode()
        self._send(status, body, JSON_TYPE, headers or {})

    def _send(self, status: HTTPStatus, body: bytes, kind: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


def _count(text: str) -> int | None:
    return int(text) if text.isascii() and text.isdigit() and len(text) <= MAX_OFFSET_DIGITS else None


def _memory_id(text: str) -> int | None:
    if not text.isascii() or not text.isdigit() or len(text) > len(str(MAX_ID)):
        return None
    value = int(text)
    return value if 0 < value <= MAX_ID else None


def _etag(*parts: object) -> str:
    return '"' + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32] + '"'


def redirect_file(directory: Path, url: str) -> Path:
    """A page that sends the browser to the URL, readable only by the user, so
    the token never sits in the opener's arguments."""
    path = directory / "open.html"
    target = html.escape(url, quote=True)
    page = (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0;url={target}"><title>bog</title></head>\n'
        f'<body><p><a href="{target}">Open bog</a></p></body></html>\n'
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(page)
    return path


# The app LaunchServices gives an https URL, as webbrowser's MacOSXOSAScript finds it.
_DEFAULT_BROWSER = """
use framework "AppKit"
use scripting additions
set http_url to current application's NSURL's URLWithString:"https://example.com"
set app_url to (current application's NSWorkspace's sharedWorkspace())'s URLForApplicationToOpenURL:http_url
return (app_url's |path|()) as text
"""


def open_page(page: Path) -> bool:
    """Opens the redirect file in the default browser. On macOS it opens as a
    document of the default http browser: webbrowser asks the browser to `open
    location` a file URL, which Firefox ignores."""
    if sys.platform != "darwin":
        return webbrowser.open(page.as_uri())
    found = subprocess.run(["/usr/bin/osascript"], input=_DEFAULT_BROWSER, capture_output=True, text=True, check=False)
    app = found.stdout.strip()
    if found.returncode or not app:
        return False
    return subprocess.run(["/usr/bin/open", "-a", app, str(page)], check=False).returncode == 0


def run(
    root: Path,
    projects: Path,
    port: int,
    browser: bool,
    opener: Callable[[Path], bool] = open_page,
    sessions: Path | None = None,
) -> int:
    """Serves until Ctrl-C. A port in use is an error, not a fallback: a tab
    left open across a restart then reaches this server, and the token never
    reaches whatever holds the port. Without `sessions` no session shows as running."""
    observer = observe.load(root, projects, sessions)
    token = secrets.token_urlsafe(32)
    try:
        server = Server(observer, token, port)
    except OSError as e:
        print(f"bog: cannot listen on port {port}: {e.strerror}; --port picks another, 0 any free one", file=sys.stderr)
        return 1
    url = f"http://{HOST}:{server.port}/#token={token}"
    print(f"bog serve: {url}\nCtrl-C stops it.", flush=True)
    private: Path | None = None
    try:
        if browser:
            private = Path(tempfile.mkdtemp(prefix="bog-serve-"))
            page = redirect_file(private, url)
            threading.Thread(target=opener, args=(page,), daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if private is not None:
            shutil.rmtree(private, ignore_errors=True)
    return 0
