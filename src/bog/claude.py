"""Background model calls: one `claude -p` call per attempt, isolated from the
user's own Claude Code setup.

A call runs with no tools, no MCP servers, no settings sources (so no
plugins or hooks), no session persistence, BOG_WORKER=1 so bog's own hooks
stay inert, and no ANTHROPIC_API_KEY, which would override the subscription
login. The system prompt and the message are 0600 files in a private
temporary directory, removed afterwards, and the call runs in an empty
private cwd.

ask() asks once more when a reply does not parse. Quota, auth, unavailable
(an API 5xx, a connection that fails before any response, a response cut off
by the network, the server or the computer sleeping, a `claude` that cannot
start) and timeout raise Abort: the caller stops and records nothing. A
failure specific to the call, such as a 4xx, is returned as failed at once.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar, cast

from bog import transcripts as t
from bog.entrypoints import WORKER_ENV

CLAUDE = "claude"
API_KEY_ENV = "ANTHROPIC_API_KEY"
ISOLATION_FLAGS = [
    "--tools",
    "",
    "--strict-mcp-config",
    "--mcp-config",
    '{"mcpServers":{}}',
    "--setting-sources",
    "",
    "--no-session-persistence",
    "--permission-mode",
    "dontAsk",
    "--output-format",
    "json",
]
DEFAULT_TIMEOUT_SECONDS = 300
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
ERROR_DETAIL_MAX_CHARS = 300
INVALID_REPLY_RETRIES = 1

OK, FAILED = "ok", "failed"
QUOTA, AUTH, UNAVAILABLE, TIMEOUT = "quota", "auth", "unavailable", "timeout"
ABORT_STATUSES = (QUOTA, AUTH, UNAVAILABLE, TIMEOUT)

QUOTA_HTTP_STATUSES = (429,)
SERVER_ERROR_MIN = 500
AUTH_HTTP_STATUSES = (401, 403)
QUOTA_ERROR_CODES = ("rate_limit", "billing_error")
AUTH_ERROR_CODES = ("authentication_failed",)
QUOTA_TEXT_RE = re.compile(r"hit your .*limit|usage limit|rate limit|limit reached|credit balance", re.I)
# How the CLI words a response cut off by the network, the server or the
# computer sleeping; it reports no HTTP status for them.
TRANSIENT_ERROR_PHRASES = (
    "went to sleep mid-response",
    "connection lost mid-response",
    "server error mid-response",
    "response stopped arriving",
    "request timed out",
)
# How the CLI words a connection that fails before any response: offline,
# DNS, refused or reset.
CONNECTION_ERROR_PHRASES = (
    "unable to connect to api",
    "can't reach the api server",
    "no internet route",
    "connection refused",
    "connection dropped",
    "connection error.",
)
UNAVAILABLE_TEXT_RE = re.compile(
    r"overloaded|api error: 5\d\d|\b529\b|internal server error|service unavailable"
    r"|bad gateway|gateway timeout|" + "|".join(map(re.escape, TRANSIENT_ERROR_PHRASES + CONNECTION_ERROR_PHRASES)),
    re.I,
)
AUTH_TEXT_RE = re.compile(r"/login|not logged in|invalid api key|oauth token|authentication", re.I)
# A UTF-16 surrogate alone, as json.loads keeps one from a string cut between
# its halves: UTF-8 cannot encode it, so the input could not be written.
LONE_SURROGATE_RE = re.compile("[\ud800-\udfff]")
REPLACEMENT_CHAR = "\ufffd"
FENCE_RE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n?```\Z", re.S)

T = TypeVar("T")


@dataclass
class Call:
    """One model call, with what the CLI reported about it."""

    usage: dict[str, int | None]
    cost_usd: float | None
    duration_ms: int | None  # the CLI's own measure
    wall_seconds: float
    models: list[str]
    error: str | None = None


@dataclass
class Answer(Generic[T]):
    status: str  # OK or FAILED
    detail: str
    value: T | None  # the parsed reply, None when failed
    calls: list[Call]


class ModelFailure(Exception):
    def __init__(self, status: str, detail: str, call: Call) -> None:
        super().__init__(detail)
        self.status, self.detail, self.call = status, detail, call


class Abort(Exception):
    """A failure that stops the run: quota, auth, unavailable or timeout."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


class Invalid(ValueError):
    """A reply that is not of the shape the caller asked for."""


def claude_argv(model: str, system_path: Path, effort: str | None = None) -> list[str]:
    """No effort leaves the model's default."""
    chosen = ["--effort", effort] if effort else []
    return [CLAUDE, "-p", "--model", model, "--system-prompt-file", str(system_path), *chosen, *ISOLATION_FLAGS]


def worker_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != API_KEY_ENV}
    env[WORKER_ENV] = "1"
    return env


def classify_failure(envelope: dict[str, object], output: str) -> str:
    """Quota and auth stop the run, and so does a server-side API error. The
    error text is a fallback only when the CLI reported no HTTP status."""
    status, code = envelope.get("api_error_status"), envelope.get("api_error_code")
    if status in QUOTA_HTTP_STATUSES or code in QUOTA_ERROR_CODES:
        return QUOTA
    if status in AUTH_HTTP_STATUSES or code in AUTH_ERROR_CODES:
        return AUTH
    if isinstance(status, int):
        return UNAVAILABLE if status >= SERVER_ERROR_MIN else FAILED
    if QUOTA_TEXT_RE.search(output):
        return QUOTA
    if AUTH_TEXT_RE.search(output):
        return AUTH
    if UNAVAILABLE_TEXT_RE.search(output):
        return UNAVAILABLE
    return FAILED


def _number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _object(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _call(envelope: dict[str, object], wall_seconds: float) -> Call:
    usage = _object(envelope.get("usage"))
    cost = envelope.get("total_cost_usd")
    models = envelope.get("modelUsage")
    return Call(
        {k: _number(usage.get(k)) for k in USAGE_FIELDS},
        float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None,
        _number(envelope.get("duration_ms")),
        wall_seconds,
        sorted(_object(models)),
    )


def _since(started: float) -> float:
    return round(time.monotonic() - started, 2)


def run_model(system: str, user: str, model: str, timeout_seconds: int, effort: str | None = None) -> tuple[str, Call]:
    """One isolated `claude -p` call: its reply text and the call's record.
    A failure raises ModelFailure with its class."""
    work = Path(tempfile.mkdtemp(prefix="bog-"))  # 0700
    started = time.monotonic()
    try:
        cwd = t.private_dir(work / "cwd")
        system_path, message_path = work / "system.md", work / "message.md"
        t.write_private(system_path, LONE_SURROGATE_RE.sub(REPLACEMENT_CHAR, system))
        t.write_private(message_path, LONE_SURROGATE_RE.sub(REPLACEMENT_CHAR, user))
        try:
            with open(message_path, encoding="utf-8") as stdin:
                p = subprocess.run(
                    claude_argv(model, system_path, effort),
                    stdin=stdin,
                    cwd=cwd,
                    env=worker_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
        except subprocess.TimeoutExpired:
            raise ModelFailure(
                TIMEOUT, f"model call timed out after {timeout_seconds} s", _call({}, _since(started))
            ) from None
        except OSError as e:
            raise ModelFailure(UNAVAILABLE, f"model call failed to start: {e}", _call({}, _since(started))) from None
    finally:
        shutil.rmtree(work, ignore_errors=True)
    try:
        parsed: object = json.loads(p.stdout)
    except ValueError:
        parsed = None
    envelope = _object(parsed)
    call = _call(envelope, _since(started))
    result = envelope.get("result")
    if p.returncode == 0 and envelope.get("is_error") is False and isinstance(result, str):
        return result, call
    output = "\n".join(x for x in (str(envelope.get("result", "")), p.stderr, "" if envelope else p.stdout) if x)
    call.error = f"model call exited {p.returncode}: {t.one_line(output, ERROR_DETAIL_MAX_CHARS)}"
    raise ModelFailure(classify_failure(envelope, output), call.error, call)


def reply_object(reply: str) -> dict[str, object]:
    """The reply's JSON object: the whole reply, a fenced block, or the
    outermost braces in it."""
    text = reply.strip()
    fenced = FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    value: object
    try:
        value = json.loads(text)
    except ValueError:
        first, last = text.find("{"), text.rfind("}")
        try:
            value = json.loads(text[first : last + 1]) if 0 <= first < last else None
        except ValueError:
            value = None
        if value is None:
            raise Invalid("not JSON") from None
    if not isinstance(value, dict):
        raise Invalid("not a JSON object")
    return cast(dict[str, object], value)


def ask(
    system: str,
    user: str,
    parse: Callable[[str], T],
    model: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    effort: str | None = None,
) -> Answer[T]:
    """The parsed reply and the calls made. A reply parse refuses with
    Invalid is asked again once; a failure that stops the run raises Abort."""
    made: list[Call] = []
    detail = ""
    for _ in range(1 + INVALID_REPLY_RETRIES):
        try:
            reply, call = run_model(system, user, model, timeout_seconds, effort)
        except ModelFailure as f:
            if f.status in ABORT_STATUSES:
                raise Abort(f.status, f.detail) from None
            made.append(f.call)
            return Answer(FAILED, f.detail, None, made)
        made.append(call)
        try:
            value = parse(reply)
        except Invalid as e:
            detail = call.error = f"invalid reply: {t.one_line(str(e), ERROR_DETAIL_MAX_CHARS)}"
            continue
        return Answer(OK, "", value, made)
    return Answer(FAILED, detail, None, made)
