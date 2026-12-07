from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import cast

import pytest

from bog import claude, config
from bog.claude import Abort, Answer, Invalid, ask, reply_object
from tests.conftest import StubClaude

MODEL = "claude-test-model"
USAGE = {"input_tokens": 11, "output_tokens": 22, "cache_creation_input_tokens": 33, "cache_read_input_tokens": 44}
ISOLATION = [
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


def failure(status: int | None = None, text: str = "error", **extra: object) -> dict[str, object]:
    if status is not None:
        extra["api_error_status"] = status
    return {"result": text, "is_error": True, "exit": 1, "extra": extra}


def ask_object(timeout_seconds: int = 30) -> Answer[dict[str, object]]:
    return ask("SYSTEM TEXT", "MESSAGE TEXT", reply_object, MODEL, timeout_seconds)


# --- a successful call ------------------------------------------------------------


def test_a_valid_reply_returns_the_value_and_usage(claude_stub: StubClaude) -> None:
    claude_stub.queue('{"queries": ["uv worktree"]}')
    answer = ask_object()
    assert (answer.status, answer.detail, answer.value) == ("ok", "", {"queries": ["uv worktree"]})
    [call] = answer.calls
    assert (call.usage, call.cost_usd, call.duration_ms, call.models, call.error) == (
        USAGE,
        0.5,
        1234,
        [MODEL],
        None,
    )
    assert isinstance(call.wall_seconds, float)


def test_a_lone_surrogate_in_the_input_is_replaced_and_the_call_runs(claude_stub: StubClaude) -> None:
    # json.loads keeps a lone "\\ud83d" as is; UTF-8 cannot encode it.
    claude_stub.queue('{"queries": []}')
    answer = ask("system \ud83d text", "cut \udc00 here, kept \U0001f600", reply_object, MODEL, 30)
    assert answer.status == "ok"
    [call] = claude_stub.calls()
    assert (call["system"], call["stdin"]) == ("system \ufffd text", "cut \ufffd here, kept \U0001f600")


def test_the_call_is_isolated(claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key-that-would-override-the-subscription")
    claude_stub.queue("{}")
    ask_object()
    [c] = claude_stub.calls()
    argv = cast(list[str], c["argv"])
    system_path = Path(argv[4])
    assert argv == ["-p", "--model", MODEL, "--system-prompt-file", str(system_path), *ISOLATION]
    assert (c["marker"], c["api_key"]) == ("1", False), "BOG_WORKER is set and the API key removed"
    assert (c["system"], c["stdin"]) == ("SYSTEM TEXT", "MESSAGE TEXT")
    assert (c["cwd_entries"], c["cwd_mode"], c["stdin_mode"], c["system_mode"]) == ([], "0o700", "0o600", "0o600")
    assert system_path.parent == Path(str(c["cwd"])).parent, "the system prompt lies outside the empty cwd"
    tree = cast(dict[str, str], c["tmp_tree"])
    assert tree and all(mode in ("0o700", "0o600") for mode in tree.values()), "every temp file is private"
    assert claude_stub.tmp_entries() == [], "temporary files are removed"
    assert os.environ["ANTHROPIC_API_KEY"], "the caller's environment is untouched"


def test_an_effort_is_passed_on_and_none_leaves_the_models_default(claude_stub: StubClaude) -> None:
    claude_stub.queue("{}", "{}")
    ask("SYSTEM", "MESSAGE", reply_object, MODEL, effort="high")
    ask("SYSTEM", "MESSAGE", reply_object, MODEL)
    with_effort, without = (cast(list[str], c["argv"]) for c in claude_stub.calls())
    assert with_effort[5:7] == ["--effort", "high"] and with_effort[7:] == ISOLATION
    assert "--effort" not in without


def test_a_job_runs_on_its_configured_model(claude_stub: StubClaude, work: Path) -> None:
    path = work / "config.toml"
    path.write_text('[models]\nrecall = "claude-recall-test"\n')
    claude_stub.queue("{}")
    ask("S", "M", reply_object, config.load(path).models.recall)
    argv = cast(list[str], claude_stub.calls()[0]["argv"])
    assert argv[:3] == ["-p", "--model", "claude-recall-test"]
    assert argv[5:] == ISOLATION


# --- failures that stop the run ----------------------------------------------------

# As the CLI words errors that cut a response off, with no HTTP status.
TRANSIENT_ERRORS = (
    "Your computer went to sleep mid-response",
    "Connection lost mid-response",
    "Server error mid-response",
    "The response stopped arriving",
    "Request timed out",
)
# As the CLI words a connection that fails before any response.
CONNECTION_ERRORS = (
    "Unable to connect to API",
    "Can't reach the API server",
    "No internet route",
    "Connection refused",
    "Connection dropped",
    "Connection error.",
)

ABORTS = [
    ("quota by status", failure(429, "You've hit your session limit · resets 3pm"), "quota"),
    ("quota by code", failure(None, "limited", api_error_code="rate_limit"), "quota"),
    ("quota by text", failure(None, "Claude AI usage limit reached|1760000000"), "quota"),
    ("auth by status", failure(401, "Invalid API key · Please run /login"), "auth"),
    ("auth by 403", failure(403, "forbidden"), "auth"),
    ("auth by code", failure(None, "denied", api_error_code="authentication_failed"), "auth"),
    ("auth by text", {"raw": "", "stderr": "Not logged in · Please run /login", "exit": 1}, "auth"),
    ("unavailable by status", failure(503, "Service Unavailable"), "unavailable"),
    ("overloaded", failure(529, "Overloaded"), "unavailable"),
    ("overloaded by text", failure(None, "Overloaded"), "unavailable"),
    ("5xx by text", {"raw": "", "stderr": "API Error: 503 Service Unavailable", "exit": 1}, "unavailable"),
    *[
        (phrase, failure(None, f"API Error: {phrase}. The response above may be incomplete."), "unavailable")
        for phrase in TRANSIENT_ERRORS
    ],
    *[(phrase, failure(None, f"API Error: {phrase}"), "unavailable") for phrase in CONNECTION_ERRORS],
]


@pytest.mark.parametrize(("name", "reply", "status"), ABORTS, ids=[a[0] for a in ABORTS])
def test_quota_auth_and_unavailable_raise_abort(
    claude_stub: StubClaude, name: str, reply: dict[str, object], status: str
) -> None:
    claude_stub.queue(reply)
    with pytest.raises(Abort) as raised:
        ask_object()
    assert raised.value.status == status
    assert raised.value.detail.startswith("model call exited 1: ")
    assert claude_stub.tmp_entries() == []


def test_an_abort_on_the_retry_still_aborts(claude_stub: StubClaude) -> None:
    claude_stub.queue("not json", failure(429))
    with pytest.raises(Abort) as raised:
        ask_object()
    assert raised.value.status == "quota"


def test_a_call_that_outlasts_its_limit_aborts_with_timeout(claude_stub: StubClaude) -> None:
    claude_stub.queue({"result": "{}", "sleep": 30})
    with pytest.raises(Abort) as raised:
        ask_object(timeout_seconds=1)
    assert (raised.value.status, raised.value.detail) == ("timeout", "model call timed out after 1 s")
    pid = claude_stub.calls()[0]["pid"]
    assert subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0, "the child is killed"
    assert claude_stub.tmp_entries() == []


def test_a_claude_that_cannot_start_is_unavailable(claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude, "CLAUDE", "claude-missing-for-test")
    with pytest.raises(Abort) as raised:
        ask_object()
    assert raised.value.status == "unavailable"
    assert raised.value.detail.startswith("model call failed to start: ")
    assert claude_stub.tmp_entries() == []


# --- failures recorded as failed ---------------------------------------------------

FAILURES = [
    ("a 4xx", failure(400, "Prompt is too long"), "model call exited 1: Prompt is too long"),
    ("rate-limit wording under a 400", failure(400, "rate limit wording"), "model call exited 1: rate limit wording"),
    (
        "a number in the text is not a 5xx",
        failure(None, "Prompt is too long: 500 lines over"),
        "model call exited 1: Prompt is too long: 500 lines over",
    ),
    ("garbage stdout", {"raw": "segfault", "exit": 139}, "model call exited 139: segfault"),
    (
        "an error flagged with exit 0",
        {"result": "Prompt is too long", "is_error": True, "exit": 0},
        "model call exited 0: Prompt is too long",
    ),
    ("an unknown error", failure(None, "Something nobody has seen before"), None),
]


@pytest.mark.parametrize(("name", "reply", "detail"), FAILURES, ids=[f[0] for f in FAILURES])
def test_a_failure_specific_to_the_call_is_failed_at_once(
    claude_stub: StubClaude, name: str, reply: dict[str, object], detail: str | None
) -> None:
    claude_stub.queue(reply)
    answer = ask_object()
    assert (answer.status, answer.value, len(claude_stub.calls())) == ("failed", None, 1)
    if detail is not None:
        assert answer.detail == detail
    assert answer.calls[0].error == answer.detail


def test_an_invalid_reply_is_asked_once_more(claude_stub: StubClaude) -> None:
    claude_stub.queue("not json at all", '{"ok": true}')
    answer = ask_object()
    assert (answer.status, answer.value) == ("ok", {"ok": True})
    assert [c.error for c in answer.calls] == ["invalid reply: not JSON", None]
    assert [c.usage for c in answer.calls] == [USAGE, USAGE], "both attempts carry their usage"
    first, second = claude_stub.calls()
    assert (first["stdin"], first["system"]) == (second["stdin"], second["system"]), "the retry sends the same prompt"


def test_two_invalid_replies_are_failed(claude_stub: StubClaude) -> None:
    claude_stub.queue("nope", "[1, 2]")
    answer = ask_object()
    assert (answer.status, answer.detail, answer.value, len(answer.calls)) == (
        "failed",
        "invalid reply: not a JSON object",
        None,
        2,
    )


def test_a_parser_decides_what_is_invalid(claude_stub: StubClaude) -> None:
    def queries(reply: str) -> list[str]:
        value = reply_object(reply).get("queries")
        if not isinstance(value, list):
            raise Invalid("no queries list")
        return [str(q) for q in cast(list[object], value)]

    claude_stub.queue('{"ids": []}', '{"queries": ["a", "b"]}')
    answer = ask("S", "M", queries, MODEL)
    assert (answer.status, answer.value, answer.calls[0].error) == ("ok", ["a", "b"], "invalid reply: no queries list")


# --- reply parsing -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "value"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": [1]}\n```', {"a": [1]}),
        ("```\n{}\n```", {}),
        ('Here it is:\n{"a": {"b": 2}}\nDone.', {"a": {"b": 2}}),
    ],
)
def test_reply_object_accepts_an_object_fenced_or_among_words(reply: str, value: dict[str, object]) -> None:
    assert reply_object(reply) == value


@pytest.mark.parametrize(
    ("reply", "detail"), [("no", "not JSON"), ("[1, 2]", "not a JSON object"), ("{broken", "not JSON")]
)
def test_reply_object_refuses_anything_else(reply: str, detail: str) -> None:
    with pytest.raises(Invalid, match=detail):
        reply_object(reply)
