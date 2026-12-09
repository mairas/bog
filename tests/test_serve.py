"""`bog serve` against a server on an ephemeral port in a thread, over a
synthetic root and projects directory."""

from __future__ import annotations

import errno
import http.client
import json
import os
import signal
import socket
import stat
import subprocess
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest

from bog import observe, serve
from bog.cli import SERVE_PORT, main, parser
from tests import serve_data
from tests.conftest import NOW
from tests.eval.builder import START
from tests.test_observe import SESSION_A, Clock, draft, logged, observer, save, session, unreadable, write
from tests.test_running import STARTED, Processes, instance

TOKEN = "t" + "o" * 10 + "ken-" + "x" * 20
OTHER = "f" * 43


@dataclass(frozen=True)
class Reply:
    status: int
    headers: http.client.HTTPMessage
    body: bytes

    def header(self, name: str) -> str | None:
        return self.headers.get(name)

    def json(self) -> dict[str, object]:
        assert self.header("Content-Type") == "application/json; charset=utf-8"
        data: object = json.loads(self.body)
        assert isinstance(data, dict)
        return cast(dict[str, object], data)


@dataclass
class Running:
    server: serve.Server
    port: int
    memory_id: int

    def request(
        self,
        path: str,
        method: str = "GET",
        token: str | None = TOKEN,
        host: str | None = "default",
        headers: dict[str, str] | None = None,
    ) -> Reply:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        if host == "default":
            conn.putheader("Host", f"127.0.0.1:{self.port}")
        elif host is not None:
            conn.putheader("Host", host)
        if token is not None:
            conn.putheader("Authorization", f"Bearer {token}")
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        conn.endheaders()
        response = conn.getresponse()
        reply = Reply(response.status, response.headers, response.read())
        conn.close()
        return reply


def dig(data: object, *keys: str | int) -> object:
    for key in keys:
        data = cast(dict[str, object], data)[key] if isinstance(key, str) else cast(list[object], data)[key]
    return data


@pytest.fixture
def running(work: Path) -> Iterator[Running]:
    root, projects = work / "bog", work / "projects"
    projects.mkdir()
    s = session(SESSION_A)
    s.prompt("fix the parser")
    write(projects, s, NOW - timedelta(minutes=1))
    memory = save(root, draft("Parser"))
    logged(root, START, SESSION_A, "SessionStart", (memory.id,))
    with serving(observer(root, projects, clock=Clock()), memory.id) as r:
        yield r


@contextmanager
def serving(o: observe.Observer, memory_id: int = 0) -> Generator[Running]:
    server = serve.Server(o, TOKEN, 0, now=lambda: NOW)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield Running(server, server.server_address[1], memory_id)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


API = ("/api/sessions", f"/api/sessions/{SESSION_A}", "/api/memories/1", "/api/search?q=parser")
STATIC = ("/", "/app.js", "/app.css")


# --- the token ----------------------------------------------------------------------


@pytest.mark.parametrize("path", API)
def test_the_api_answers_json_with_the_token(running: Running, path: str) -> None:
    response = running.request(path)
    assert response.status == 200
    response.json()


def test_the_api_returns_the_read_model(running: Running) -> None:
    assert dig(running.request("/api/sessions").json(), "rows", 0, "session") == SESSION_A
    assert str(dig(running.request("/api/sessions").json(), "projects")).endswith("/projects")
    assert dig(running.request(f"/api/sessions/{SESSION_A}").json(), "header", "session") == SESSION_A
    assert running.request(f"/api/memories/{running.memory_id}").json()["title"] == "Parser"
    assert dig(running.request("/api/search?q=parser").json(), "hits", 0, "id") == running.memory_id


@pytest.mark.parametrize("path", STATIC)
def test_the_static_files_need_no_token_and_hold_no_data(running: Running, path: str) -> None:
    response = running.request(path, token=None)
    assert response.status == 200
    assert SESSION_A.encode() not in response.body and b"Parser" not in response.body


@pytest.mark.parametrize("path", API)
@pytest.mark.parametrize("token", [None, OTHER, TOKEN[:-1], ""])
def test_the_api_refuses_a_missing_or_wrong_token(running: Running, path: str, token: str | None) -> None:
    response = running.request(path, token=token)
    assert response.status == 403
    assert response.json() == {"error": "token", "message": serve.TOKEN_MESSAGE}


def test_a_token_in_another_scheme_is_refused(running: Running) -> None:
    response = running.request("/api/sessions", token=None, headers={"Authorization": f"Basic {TOKEN}"})
    assert response.status == 403


def test_no_response_sets_a_cookie(running: Running) -> None:
    for path in (*API, *STATIC, "/nowhere"):
        for token in (TOKEN, None):
            assert running.request(path, token=token).header("Set-Cookie") is None


# --- Host and Fetch Metadata ------------------------------------------------------------


@pytest.mark.parametrize("host", ["attacker.example:{port}", "127.0.0.1", "localhost", "127.0.0.1:1", None])
@pytest.mark.parametrize("path", ["/", "/api/sessions", "/nowhere"])
def test_a_foreign_or_missing_host_is_refused_before_routing(running: Running, host: str | None, path: str) -> None:
    response = running.request(path, host=None if host is None else host.format(port=running.port))
    assert response.status == 403
    assert response.json()["error"] == "host"


def test_localhost_with_the_port_is_a_host_we_answer(running: Running) -> None:
    assert running.request("/api/sessions", host=f"localhost:{running.port}").status == 200


NAVIGATE = {"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}


@pytest.mark.parametrize("site", ["cross-site", "same-site", "none", "same-origin"])
def test_a_top_level_navigation_of_the_page_is_allowed_from_anywhere(running: Running, site: str) -> None:
    response = running.request("/", token=None, headers={**NAVIGATE, "Sec-Fetch-Site": site})
    assert response.status == 200


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
@pytest.mark.parametrize("path", [*API, "/app.js", "/app.css", "/"])
def test_a_cross_site_subresource_or_api_request_is_refused(running: Running, site: str, path: str) -> None:
    response = running.request(path, headers={"Sec-Fetch-Site": site, "Sec-Fetch-Mode": "no-cors"})
    assert response.status == 403
    assert response.json()["error"] == "cross-site"


def test_a_cross_site_framing_navigation_is_refused(running: Running) -> None:
    headers = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "iframe"}
    assert running.request("/", token=None, headers=headers).status == 403


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_a_same_origin_api_request_passes(running: Running, site: str) -> None:
    assert running.request("/api/sessions", headers={"Sec-Fetch-Site": site}).status == 200


@pytest.mark.parametrize(
    "origin", ["http://attacker.example", "null", "http://127.0.0.1:1", "https://127.0.0.1:{port}"]
)
def test_a_foreign_origin_without_fetch_metadata_is_refused(running: Running, origin: str) -> None:
    response = running.request("/api/sessions", headers={"Origin": origin.format(port=running.port)})
    assert response.status == 403
    assert response.json()["error"] == "cross-site"


@pytest.mark.parametrize("origin", ["http://127.0.0.1:{port}", "http://localhost:{port}"])
def test_our_own_origin_passes(running: Running, origin: str) -> None:
    response = running.request("/api/sessions", headers={"Origin": origin.format(port=running.port)})
    assert response.status == 200


def test_neither_fetch_metadata_nor_origin_passes_on_its_token(running: Running) -> None:
    assert running.request("/api/sessions").status == 200


# --- routes -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/api/sessions/%2Ftmp%2Fx.jsonl",
        "/api/sessions/..%2F..",
        "/api/sessions/../../etc/passwd",
        "/api/sessions/" + SESSION_A + "/x",
        "/api/sessions/dddddddd-0000-4000-8000-000000000009",
        "/api/memories/abc",
        "/api/memories/-1",
        "/api/memories/1.0",
        "/api/memories/" + "9" * 30,
        "/api/memories/999",
        "/api/memories/",
        "/api/nowhere",
    ],
)
def test_an_unknown_or_malformed_id_is_a_404_with_no_path(running: Running, path: str) -> None:
    response = running.request(path)
    assert response.status == 404
    data = response.json()
    assert data["error"] == "not-found"
    raw = response.body.decode()
    assert "tmp" not in raw and ".." not in raw and "Traceback" not in raw


@pytest.mark.parametrize("path", ["/../memories", "/web/x", "/index.html", "/web/app.js", "/app.js/"])
def test_a_path_outside_the_asset_map_is_a_404(running: Running, path: str) -> None:
    response = running.request(path, token=None)
    assert response.status == 404
    assert response.json()["error"] == "not-found"


def test_a_query_string_does_not_change_which_asset_is_served(running: Running) -> None:
    assert running.request("/app.js?x=/etc/passwd", token=None).status == 200


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def test_only_get_and_head_are_allowed(running: Running, method: str) -> None:
    response = running.request("/api/sessions", method=method)
    assert response.status == 405
    assert response.header("Allow") == "GET, HEAD"


def test_head_sends_the_headers_and_no_body(running: Running) -> None:
    response = running.request("/api/sessions", method="HEAD")
    assert response.status == 200
    assert int(response.header("Content-Length") or 0) > 0
    assert response.body == b""


def test_an_offset_that_is_not_a_count_is_a_400_naming_the_projects_directory(running: Running) -> None:
    for offset in ("x", "-1", "1e3"):
        response = running.request(f"/api/sessions?offset={offset}")
        assert response.status == 400
        assert response.json()["error"] == "bad-request"
        assert response.json()["projects"] == running.server.observer.shown_projects


@pytest.mark.parametrize("state", ["missing", "unreadable"])
def test_a_projects_directory_that_cannot_be_read_is_an_error_naming_it_and_the_reason(
    work: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    if state == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads a directory whatever its mode")
    monkeypatch.setenv("HOME", str(work))
    projects = work / "projects"
    if state == "unreadable":
        projects.mkdir()
    closed = unreadable(projects) if state == "unreadable" else nullcontext()
    with closed, serving(observer(work / "bog", projects)) as r:
        response = r.request("/api/sessions")
    reason = os.strerror(errno.EACCES if state == "unreadable" else errno.ENOENT)
    assert response.status == 500
    body = response.json()
    assert (body["error"], body["projects"], body["reason"]) == ("projects", "~/projects", reason)
    assert body["message"] == f"Could not read ~/projects: {reason}."


def test_a_readable_empty_projects_directory_lists_nothing_naming_it(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work))
    (work / "projects").mkdir()
    with serving(observer(work / "bog", work / "projects")) as r:
        response = r.request("/api/sessions")
    assert response.status == 200
    assert response.json()["projects"] == "~/projects", "home is shortened before the path reaches the page"
    assert response.json()["rows"] == []


def test_a_failing_session_list_is_a_500_naming_the_projects_directory(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(now: datetime, query: str = "", offset: int = 0) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(running.server.observer, "sessions", failing)
    response = running.request("/api/sessions")
    assert response.status == 500
    assert response.json()["error"] == "internal"
    assert response.json()["projects"] == running.server.observer.shown_projects


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/", "text/html; charset=utf-8"),
        ("/app.js", "text/javascript; charset=utf-8"),
        ("/app.css", "text/css; charset=utf-8"),
    ],
)
def test_the_assets_are_served_with_their_content_types_under_the_csp(
    running: Running, path: str, content_type: str
) -> None:
    response = running.request(path, token=None)
    assert response.header("Content-Type") == content_type
    assert response.header("Content-Security-Policy") == SECURITY_HEADERS["Content-Security-Policy"]


def test_the_page_links_its_script_and_style_and_inlines_neither(running: Running) -> None:
    page = running.request("/", token=None).body.decode()
    assert 'src="app.js"' in page and 'href="app.css"' in page
    assert "<script>" not in page and "<style" not in page and " style=" not in page


def test_the_page_is_the_view_and_its_script_inserts_data_only_as_text(running: Running) -> None:
    page = running.request("/", token=None).body.decode()
    for label in ("Search memories", "Filter sessions", "Recall feed"):
        assert f'aria-label="{label}"' in page
    script = running.request("/app.js", token=None).body.decode()
    assert "Authorization" in script and "localStorage" in script
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert sink not in script, sink
    assert running.request("/app.css", token=None).body.count(b"{") > 50


# --- headers ------------------------------------------------------------------------------


SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


@pytest.mark.parametrize(
    ("path", "method", "token", "host"),
    [
        ("/", "GET", None, "default"),
        ("/app.js", "GET", None, "default"),
        ("/api/sessions", "GET", TOKEN, "default"),
        ("/api/sessions", "HEAD", TOKEN, "default"),
        ("/api/sessions", "GET", None, "default"),
        ("/api/memories/abc", "GET", TOKEN, "default"),
        ("/api/sessions", "POST", TOKEN, "default"),
        ("/api/sessions", "GET", TOKEN, "attacker.example"),
    ],
)
def test_every_response_carries_the_security_headers(
    running: Running, path: str, method: str, token: str | None, host: str
) -> None:
    response = running.request(path, method=method, token=token, host=host)
    for name, value in SECURITY_HEADERS.items():
        assert response.header(name) == value, name
    assert not [name for name, _ in response.headers.items() if name.lower().startswith("access-control-")]
    assert response.header("Server") == "bog"


def test_a_malformed_request_gets_a_json_error_with_the_security_headers(running: Running) -> None:
    with socket.create_connection(("127.0.0.1", running.port), timeout=10) as conn:
        conn.sendall(b"GARBAGE /secret-path-xyz\r\n\r\n")
        raw = b""
        while chunk := conn.recv(4096):
            raw += chunk
    head, _, rest = raw.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 400 ")
    assert b"Content-Security-Policy: default-src 'self'; frame-ancestors 'none'" in head
    assert json.loads(rest) == {"error": "bad-request", "message": "Bad Request"}


def test_a_failing_read_model_is_a_json_500_that_names_nothing(
    running: Running, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    leaked = "/home/x/secret.jsonl"

    def failing(session: str, now: datetime) -> None:
        raise RuntimeError(f"cannot read {leaked}")

    monkeypatch.setattr(running.server.observer, "feed", failing)
    response = running.request(f"/api/sessions/{SESSION_A}")
    assert response.status == 500
    assert response.json()["error"] == "internal"
    for name, value in SECURITY_HEADERS.items():
        assert response.header(name) == value, name
    assert leaked.encode() not in response.body and b"cannot read" not in response.body
    assert leaked in capfd.readouterr().err, "the traceback goes to the terminal"


# --- ETags --------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/sessions", f"/api/sessions/{SESSION_A}"])
def test_an_unchanged_list_or_feed_with_its_etag_is_a_304(running: Running, path: str) -> None:
    running.request(path)
    running.server.observer.settle()
    first = running.request(path)
    etag = first.header("ETag")
    assert first.status == 200 and etag is not None and etag.startswith('"')
    again = running.request(path, headers={"If-None-Match": etag})
    assert again.status == 304 and again.body == b""
    assert again.header("ETag") == etag
    assert running.request(path, headers={"If-None-Match": '"other"'}).status == 200


def test_the_list_etag_differs_by_query_and_offset(running: Running) -> None:
    running.request("/api/sessions")
    running.server.observer.settle()
    tags = {running.request(p).header("ETag") for p in ("/api/sessions", "/api/sessions?q=x", "/api/sessions?offset=1")}
    assert len(tags) == 3


def test_a_new_delivery_changes_the_feed_etag(running: Running) -> None:
    path = f"/api/sessions/{SESSION_A}"
    etag = running.request(path).header("ETag")
    logged(
        running.server.observer.root, START + timedelta(minutes=1), SESSION_A, "UserPromptSubmit", (running.memory_id,)
    )
    response = running.request(path, headers={"If-None-Match": etag or ""})
    assert response.status == 200 and response.header("ETag") != etag


# --- logging --------------------------------------------------------------------------------


def test_the_server_logs_no_token_and_no_path(running: Running, capfd: pytest.CaptureFixture[str]) -> None:
    running.request("/api/sessions")
    running.request("/api/sessions", token=OTHER)
    running.request("/secret-path-xyz", token=None)
    running.request("/api/sessions", method="POST")
    out, err = capfd.readouterr()
    for text in (TOKEN, OTHER, "secret-path-xyz", "/api/sessions"):
        assert text not in out and text not in err


# --- the command ------------------------------------------------------------------------------


def test_the_command_refuses_a_port_in_use_naming_it(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        projects = work / "projects"
        projects.mkdir()
        code = main(
            ["--root", str(work / "bog"), "serve", "--port", str(port), "--no-browser", "--projects", str(projects)]
        )
    _, err = capsys.readouterr()
    assert code == 1
    assert f"port {port}" in err


@pytest.mark.parametrize("port", ["-1", "65536", "x"])
def test_the_command_refuses_a_port_out_of_range(work: Path, capsys: pytest.CaptureFixture[str], port: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--root", str(work / "bog"), "serve", "--port", port])
    assert exit_info.value.code == 2
    assert "not a port" in capsys.readouterr().err


def test_the_default_port_is_fixed() -> None:
    assert parser().parse_args(["serve"]).port == SERVE_PORT == 26400


def test_the_running_instances_are_read_from_claude_codes_sessions_directory_by_default() -> None:
    assert parser().parse_args(["serve"]).sessions == Path.home() / ".claude" / "sessions"


class Loaded(Exception):
    pass


def test_bog_serve_hands_its_sessions_directory_to_the_observer(monkeypatch: pytest.MonkeyPatch, work: Path) -> None:
    seen: list[Path | None] = []

    def load(root: Path, projects: Path, sessions: Path | None = None) -> observe.Observer:
        seen.append(sessions)
        raise Loaded

    monkeypatch.setattr(observe, "load", load)
    with pytest.raises(Loaded):
        main(["--root", str(work / "bog"), "serve", "--sessions", str(work / "sessions"), "--no-browser"])
    assert seen == [work / "sessions"]


def test_the_list_and_the_feed_say_whether_instances_run_and_are_seen(work: Path) -> None:
    root, projects, instances = work / "bog", work / "projects", work / "sessions"
    projects.mkdir()
    instances.mkdir()
    s = session(SESSION_A)
    s.prompt("fix the parser")
    write(projects, s, NOW - timedelta(hours=1))
    instance(instances, 101, session=SESSION_A, status="busy")
    o = observer(root, projects, clock=Clock(), sessions=instances, processes=Processes({101: STARTED}))
    with serving(o) as r:
        listed = json.loads(r.request("/api/sessions").body)
        fed = json.loads(r.request(f"/api/sessions/{SESSION_A}").body)
    assert dig(listed, "rows", 0, "running") == "busy"
    assert dig(fed, "header", "running") == "busy"
    assert dig(listed, "sees_instances") is True
    assert dig(fed, "header", "sees_instances") is True


def test_the_browser_opens_through_a_private_redirect_file_and_ctrl_c_stops_the_server(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, projects = work / "bog", work / "projects"
    projects.mkdir()
    seen: dict[str, object] = {}

    def opener(path: Path) -> bool:
        try:
            seen["path"] = path
            seen["file_mode"] = stat.S_IMODE(path.stat().st_mode)
            seen["dir_mode"] = stat.S_IMODE(path.parent.stat().st_mode)
            text = path.read_text()
            url = text.split("url=", 1)[1].split('"', 1)[0]
            seen["url"] = url
            parts = urlsplit(url)
            conn = http.client.HTTPConnection("127.0.0.1", parts.port, timeout=10)
            # The redirect file is a cross-site initiator of the navigation.
            conn.request("GET", parts.path, headers={"Sec-Fetch-Site": "cross-site", **NAVIGATE})
            seen["page"] = conn.getresponse().status
            conn.close()
        finally:
            os.kill(os.getpid(), signal.SIGINT)
        return True

    code = serve.run(root, projects, 0, browser=True, opener=opener)
    out, _ = capsys.readouterr()
    assert code == 0
    url = seen["url"]
    assert isinstance(url, str)
    token = url.split("#token=", 1)[1]
    path = seen["path"]
    assert isinstance(path, Path)
    assert len(token) >= 40 and token not in str(path)
    assert url in out
    assert seen["file_mode"] == 0o600 and seen["dir_mode"] == 0o700
    assert seen["page"] == 200
    assert not path.exists() and not path.parent.exists()
    assert not root.exists()


def test_a_failed_browser_launch_leaves_the_server_serving(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    projects = work / "projects"
    projects.mkdir()
    seen: dict[str, int] = {}

    def fetch(url: str) -> None:
        try:
            parts = urlsplit(url)
            conn = http.client.HTTPConnection("127.0.0.1", parts.port, timeout=10)
            conn.request("GET", parts.path, headers={"Sec-Fetch-Site": "none", **NAVIGATE})
            seen["page"] = conn.getresponse().status
            conn.close()
        finally:
            os.kill(os.getpid(), signal.SIGINT)

    def opener(path: Path) -> bool:
        try:
            url = path.read_text().split("url=", 1)[1].split('"', 1)[0]
        except BaseException:
            os.kill(os.getpid(), signal.SIGINT)
            raise
        threading.Timer(0.1, fetch, args=(url,)).start()
        return False

    code = serve.run(work / "bog", projects, 0, browser=True, opener=opener)
    out, _ = capsys.readouterr()
    assert code == 0 and seen["page"] == 200
    assert "/#token=" in out


FIREFOX = "/Applications/Firefox.app"


@dataclass
class Launcher:
    """Stands in for subprocess.run: answers osascript with an app path and records every call."""

    lookup_code: int = 0
    open_code: int = 0
    calls: list[tuple[list[str], str | None]] = field(default_factory=list[tuple[list[str], str | None]])

    def __call__(self, argv: list[str], *, input: str | None = None, **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, input))
        if argv[0].endswith("osascript"):
            return subprocess.CompletedProcess(
                argv, self.lookup_code, stdout=f"{FIREFOX}\n" if not self.lookup_code else ""
            )
        return subprocess.CompletedProcess(argv, self.open_code, stdout="")


@pytest.fixture
def page(work: Path) -> Path:
    return serve.redirect_file(work, f"http://127.0.0.1:8765/#token={TOKEN}")


def on(monkeypatch: pytest.MonkeyPatch, platform: str, launcher: Launcher) -> list[str]:
    opened: list[str] = []

    def browse(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(serve.sys, "platform", platform)
    monkeypatch.setattr(serve.subprocess, "run", launcher)
    monkeypatch.setattr(serve.webbrowser, "open", browse)
    return opened


def test_on_macos_the_redirect_file_opens_as_a_document_in_the_default_browser(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = Launcher()
    opened = on(monkeypatch, "darwin", launcher)
    assert serve.open_page(page) is True
    assert opened == []
    assert [argv for argv, _ in launcher.calls][-1] == ["/usr/bin/open", "-a", FIREFOX, str(page)]
    for argv, given in launcher.calls:
        assert all(TOKEN not in arg for arg in argv)
        assert given is None or TOKEN not in given


@pytest.mark.parametrize(("lookup_code", "open_code", "launches"), [(1, 0, 0), (0, 1, 1)])
def test_on_macos_a_failed_lookup_or_launch_returns_false(
    page: Path, monkeypatch: pytest.MonkeyPatch, lookup_code: int, open_code: int, launches: int
) -> None:
    launcher = Launcher(lookup_code=lookup_code, open_code=open_code)
    on(monkeypatch, "darwin", launcher)
    assert serve.open_page(page) is False
    assert sum(argv[0] == "/usr/bin/open" for argv, _ in launcher.calls) == launches


def test_elsewhere_webbrowser_opens_the_file_uri(page: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = Launcher()
    opened = on(monkeypatch, "linux", launcher)
    assert serve.open_page(page) is True
    assert opened == [page.as_uri()] and launcher.calls == []


def test_no_browser_prints_the_url_and_opens_nothing(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    projects = work / "projects"
    projects.mkdir()
    opened: list[Path] = []

    def stop_soon() -> None:
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()

    stop_soon()
    code = serve.run(work / "bog", projects, 0, browser=False, opener=lambda a: opened.append(a) or True)
    out, _ = capsys.readouterr()
    assert code == 0 and opened == []
    assert "http://127.0.0.1:" in out and "/#token=" in out


# --- the synthetic data for rendering the page --------------------------------------------


def entries_of(feed: observe.Feed) -> list[observe.FeedEntry]:
    found: list[observe.FeedEntry] = []
    for item in feed.items:
        found.extend(item.entries if isinstance(item, observe.RunView) else (item,))
    return found


def test_the_synthetic_data_reaches_every_state_of_the_page(work: Path) -> None:
    built = serve_data.build(work / "ui", NOW)
    processes = Processes({serve_data.INSTANCE_PID: serve_data.INSTANCE_START})
    o = observe.Observer(built.root, built.projects, sessions=built.sessions, starts=processes)
    o.sessions(NOW)
    o.settle()
    page = o.sessions(NOW)
    assert page.total > observe.PAGE_SIZE
    labels = {row.session: row.label for row in page.rows}
    assert labels[serve_data.CHART] == "nothing-delivered" and labels[serve_data.PCB] == "not-active"
    live = {row.session: row.running for row in page.rows if row.running}
    assert live == {serve_data.HARBOR: "idle", serve_data.PCB: "idle", serve_data.SIGNAL: "busy"}
    assert page.sees_instances
    chart = next(row for row in page.rows if row.session == serve_data.CHART)
    assert NOW - datetime.fromisoformat(chart.last_active) < timedelta(minutes=5)

    harbor = o.feed(serve_data.HARBOR, NOW)
    assert harbor is not None
    entries = entries_of(harbor)
    assert {(e.badge, e.action) for e in entries} >= {
        ("auto", "session-start"),
        ("auto", "prompt"),
        ("auto", "tools"),
        ("explicit", "search"),
        ("explicit", "get"),
        ("explicit", "transcripts"),
        ("captured", "saved"),
        ("captured", "extracted"),
    }
    assert "waiting" in {e.state for e in entries}
    failed = {e.action: e.reason for e in entries if e.state == "error"}
    assert {(e.badge, e.action) for e in entries if e.state == "error"} == {
        ("explicit", "save"),
        ("explicit", "search"),
        ("explicit", "get"),
    }
    assert all(failed.values())
    assert (failed["search"] or "").endswith("…")
    assert {m.status for e in entries for m in e.memories} == {"current", "superseded", "retired", "missing"}
    runs = [item for item in harbor.items if isinstance(item, observe.RunView)]
    assert [r.running for r in runs if not r.entries] == [False, False, True]
    [given] = [r for r in runs if any(e.badge == "auto" for e in r.entries)]
    assert [(e.badge, e.action) for e in given.entries] == [
        ("explicit", "search"),
        ("auto", "tools"),
        ("explicit", "get"),
    ]
    assert harbor.header.auto_runs > harbor.header.auto_delivered > 0
    assert harbor.header.auto_subagent_runs == 1

    signal_feed = o.feed(serve_data.SIGNAL, NOW)
    assert signal_feed is not None
    assert sum(isinstance(item, observe.RunView) for item in signal_feed.items) == serve_data.SIGNAL_RUNS

    notes = o.feed(serve_data.NOTES, NOW)
    assert notes is not None and ("captured", "summary") in {(e.badge, e.action) for e in entries_of(notes)}
    gone = o.feed(serve_data.GONE, NOW)
    assert gone is not None and not gone.header.transcript
    orphans = [i for i in gone.items if isinstance(i, observe.FeedEntry) and i.agent_type]
    assert [(e.action, e.agent_type) for e in orphans] == [("tools", "general-purpose")]
