"""Live capture from the hooks: when Stop, PostToolBatch, PreCompact and
SessionEnd start a detached extractor, and when they do not."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from bog import failures, hooks, spawn, state
from bog.cli import main as cli
from bog.entrypoints import ENTRYPOINT_ENV
from bog.state import STATE_DIR, session_dir, write_json
from tests.conftest import StubClaude
from tests.eval.builder import T
from tests.test_extract import drafted
from tests.test_extract import session as conversation
from tests.test_failures import file_identity, returns_while_locked
from tests.test_hooks_recall import wait_for

SESSION = "aaaaaaaa-1111-2222-3333-444444444444"
SPAN_CHARS = 2_000
LIVE = f"[extract]\nlive = true\nspan_chars = {SPAN_CHARS}\n"
SECONDS_PER_MINUTE = 60
# Claude Code's default time for SessionEnd hooks.
SESSION_END_BUDGET_S = 1.5


class Env:
    def __init__(self, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.work, self.monkeypatch = work, monkeypatch
        self.root = work / "bog"
        self.project = work / "home" / "w" / "boat-ops"
        self.project.mkdir(parents=True)
        self.transcript = work / "projects" / "-w-boat-ops" / f"{SESSION}.jsonl"
        self.transcript.parent.mkdir(parents=True)
        self.transcript.touch()

    def payload(self, event: str, **fields: object) -> dict[str, object]:
        base: dict[str, object] = {
            "session_id": SESSION,
            "transcript_path": str(self.transcript),
            "cwd": str(self.project),
            "hook_event_name": event,
        }
        return {**base, **fields}

    def hook(self, event: str, **fields: object) -> str:
        self.monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(self.payload(event, **fields))))
        out = io.StringIO()
        with redirect_stdout(out):
            assert hooks.main([event, "--root", str(self.root)]) == 0
        return out.getvalue()

    def config(self, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "config.toml").write_text(text)

    def prompt(self, prompt_id: str = "p-1") -> None:
        """A turn starts: the prompt hook keeps the capture settings for the turn's later hooks."""
        self.hook("UserPromptSubmit", prompt_id=prompt_id, prompt="")

    def batch(self, prompt_id: str = "p-1") -> str:
        return self.hook("PostToolBatch", prompt_id=prompt_id)

    def grow(self, chars: int) -> None:
        with self.transcript.open("a") as f:
            f.write("x" * (chars - 1) + "\n")


@pytest.fixture
def env(work: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv(ENTRYPOINT_ENV, "cli")
    monkeypatch.delenv("BOG_WORKER", raising=False)
    e = Env(work, monkeypatch)
    e.config(LIVE)
    # No sweep is due, so only extractors are started.
    write_json(e.root / STATE_DIR / hooks.SWEEP_STAMP, {"next": time.time() + 3600})
    yield e


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Extractors the hooks would start, recorded instead of started."""
    calls: list[list[str]] = []

    def record(argv: Sequence[str], cwd: Path, log: Path) -> int:
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(spawn, "detach", record)
    return calls


def extractor(env: Env, *flags: str) -> list[str]:
    return [sys.executable, "-m", "bog.cli", "--root", str(env.root), "extract", str(env.transcript), "--live", *flags]


# --- when an extractor starts -------------------------------------------------


def test_a_long_turn_growing_past_the_threshold_starts_one_extractor(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    for _ in range(15):
        env.grow(SPAN_CHARS // 10)
        assert env.batch() == ""
    assert started == [extractor(env, "--due")], "one span's growth, one start, not one per batch"


def test_growth_past_the_threshold_again_starts_another(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    env.grow(SPAN_CHARS)
    env.batch()
    env.grow(SPAN_CHARS // 2)
    env.batch()
    assert len(started) == 1
    env.grow(SPAN_CHARS // 2)
    env.batch()
    assert len(started) == 2


def test_growth_below_the_threshold_starts_nothing(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    env.grow(SPAN_CHARS // 2)
    env.batch()
    env.hook("Stop")
    assert started == []


def test_a_pending_span_older_than_span_minutes_starts_one(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    env.grow(100)
    env.batch()
    assert started == []
    capture = session_dir(env.root, SESSION) / hooks.CAPTURE_FILE
    record = cast(dict[str, object], json.loads(capture.read_text()))
    write_json(capture, {**record, "since": time.time() - 241 * SECONDS_PER_MINUTE})
    env.grow(100)
    env.batch()
    assert started == [extractor(env, "--due")]


def test_stop_starts_one_for_the_ended_turn(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    env.grow(SPAN_CHARS)
    assert env.hook("Stop") == ""
    assert started == [extractor(env, "--complete", "--due")]


def test_a_subagents_batch_starts_nothing(env: Env, started: list[list[str]]) -> None:
    env.prompt()
    env.grow(SPAN_CHARS)
    env.hook("PostToolBatch", prompt_id="p-1", agent_id="agent-1")
    assert started == []


@pytest.mark.parametrize(("trigger", "flags"), [("manual", ["--complete"]), ("auto", [])])
def test_pre_compact_starts_one_and_prints_nothing(
    env: Env, started: list[list[str]], trigger: str, flags: list[str]
) -> None:
    env.grow(10)
    assert env.hook("PreCompact", trigger=trigger) == ""
    assert started == [extractor(env, *flags)]


def test_session_end_starts_one_for_the_whole_session(env: Env, started: list[list[str]]) -> None:
    env.grow(10)
    assert env.hook("SessionEnd", reason="prompt_input_exit") == ""
    assert started == [extractor(env, "--complete")]


# --- when none starts ---------------------------------------------------------


def every_hook(env: Env) -> None:
    env.prompt()
    env.grow(SPAN_CHARS * 2)
    env.batch()
    env.hook("Stop")
    env.hook("PreCompact", trigger="manual")
    env.hook("SessionEnd", reason="other")


def test_with_live_capture_off_no_hook_starts_an_extractor(env: Env, started: list[list[str]]) -> None:
    env.config(f"[extract]\nlive = false\nspan_chars = {SPAN_CHARS}\n")
    every_hook(env)
    assert started == []


def test_during_a_rebuild_no_hook_starts_an_extractor(env: Env, started: list[list[str]]) -> None:
    state.start_rebuild(env.root, datetime.now(UTC))
    every_hook(env)
    assert started == []


def test_while_background_work_is_paused_no_hook_starts_an_extractor(env: Env, started: list[list[str]]) -> None:
    failures.pause(env.root, datetime.now(UTC), "usage limit reached")
    every_hook(env)
    assert started == []


def test_a_client_bog_does_not_know_starts_an_extractor(env: Env, started: list[list[str]]) -> None:
    env.monkeypatch.setenv(ENTRYPOINT_ENV, "some-future-client")
    env.prompt()
    env.grow(SPAN_CHARS)
    env.hook("Stop")
    assert len(started) == 1


def test_a_run_no_person_watches_starts_no_extractor(env: Env, started: list[list[str]]) -> None:
    env.monkeypatch.setenv(ENTRYPOINT_ENV, "mcp")
    every_hook(env)
    assert started == []


def test_stop_pre_compact_and_session_end_at_once_leave_one_extraction_running(
    env: Env, started: list[list[str]]
) -> None:
    env.prompt()
    env.grow(SPAN_CHARS)
    env.hook("Stop")
    assert len(started) == 1
    with state.claim(env.root, SESSION) as held:
        assert held, "the extractor Stop started holds the session's claim"
        env.hook("PreCompact", trigger="auto")
        env.hook("SessionEnd", reason="other")
        env.grow(SPAN_CHARS)
        env.batch()
        assert len(started) == 1, "while one runs, no other starts"
    env.hook("SessionEnd", reason="other")
    assert len(started) == 2, "the later spans are picked up next time"


def test_a_capture_error_keeps_the_delivery_and_ends_when_capture_next_works(
    env: Env, started: list[list[str]]
) -> None:
    from bog import inbox
    from bog.store.store import Draft, Store

    with Store(env.root) as store:
        memory = store.save(Draft("learning", "Pump gasket torque", scope=("everywhere",)), datetime.now(UTC))
    env.prompt()
    env.grow(SPAN_CHARS)
    real = hooks.start_extractor

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("cannot start the extractor")

    env.monkeypatch.setattr(hooks, "start_extractor", broken)
    inbox.put(session_dir(env.root, SESSION), inbox.Item("p-1", time.time(), ((memory.id, "a line"),)))
    out = json.loads(env.batch())
    assert "a line" in out["hookSpecificOutput"]["additionalContext"]
    found = {(f.job, f.unit): f.detail for f in failures.outstanding(env.root)}
    assert "cannot start the extractor" in found[("hook", hooks.CAPTURE)]

    env.monkeypatch.setattr(hooks, "start_extractor", real)
    env.batch()
    assert len(started) == 1
    assert ("hook", hooks.CAPTURE) not in {(f.job, f.unit) for f in failures.outstanding(env.root)}


@pytest.mark.parametrize("config", ["", LIVE])
def test_a_capture_that_starts_nothing_leaves_the_failures_alone(env: Env, config: str) -> None:
    env.config(config)
    failures.record(env.root, "summary", "s-other", "a summary failed", datetime.now(UTC))
    if config:
        # With live capture switched off, the prompt ends a capture failure by design.
        failures.record(env.root, "hook", hooks.CAPTURE, "OSError: cannot start the extractor", datetime.now(UTC))
    path = env.root / STATE_DIR / state.FAILURES_FILE
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    env.prompt()
    env.grow(10)
    env.batch()
    env.hook("Stop")
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("config", ["", LIVE])
def test_hooks_with_no_failure_of_their_own_leave_a_cleared_failures_file_unlocked_and_unwritten(
    env: Env, config: str, started: list[list[str]], claude_stub: StubClaude
) -> None:
    env.config(config)
    failures.record(env.root, "hook", "Stop", "a failure since cleared", datetime.now(UTC))
    failures.succeed(env.root, "hook", "Stop")
    path = env.root / STATE_DIR / state.FAILURES_FILE
    before = file_identity(path)

    def turn() -> None:
        env.prompt()
        env.grow(SPAN_CHARS + 1)
        env.batch()
        env.hook("Stop")

    assert returns_while_locked(env.root, turn)
    assert file_identity(path) == before


def test_a_capture_failure_ends_at_the_next_prompt_once_live_capture_is_switched_off(
    env: Env, started: list[list[str]]
) -> None:
    failures.record(env.root, "hook", hooks.CAPTURE, "OSError: cannot start the extractor", datetime.now(UTC))
    env.config(f"[extract]\nlive = false\nspan_chars = {SPAN_CHARS}\n")
    env.prompt()
    assert failures.outstanding(env.root) == [] and started == []


def test_a_prompt_with_live_capture_on_keeps_a_capture_failure(env: Env) -> None:
    failures.record(env.root, "hook", hooks.CAPTURE, "OSError: cannot start the extractor", datetime.now(UTC))
    env.config(LIVE)
    env.prompt()
    assert len(failures.outstanding(env.root)) == 1


def test_a_batch_with_nothing_due_imports_neither_the_store_nor_the_config(env: Env) -> None:
    env.prompt()
    env.grow(10)
    probe = (
        "import io, json, sys; from bog import hooks; "
        f"sys.stdin = io.StringIO({json.dumps(json.dumps(env.payload('PostToolBatch', prompt_id='p-1')))}); "
        f"hooks.main(['PostToolBatch', '--root', {str(env.root)!r}]); "
        f"sys.stdin = io.StringIO({json.dumps(json.dumps(env.payload('Stop')))}); "
        f"hooks.main(['Stop', '--root', {str(env.root)!r}]); "
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('bog') or m in ('sqlite3', 'yaml'))))"
    )
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    loaded = set(json.loads(run.stdout))
    assert not loaded & {"bog.store.store", "bog.config", "bog.spawn", "bog.failures", "sqlite3", "yaml"}


# --- end to end ---------------------------------------------------------------


def watermark(env: Env) -> str | None:
    return state.load_span(env.root, SESSION).through


def test_session_end_returns_within_its_budget_and_its_extractor_extracts(env: Env, claude_stub: StubClaude) -> None:
    s = conversation(T(cwd=str(env.project), session=SESSION))
    s.write(env.transcript)
    claude_stub.queue(drafted())
    bog = Path(sys.executable).parent / "bog"
    began = time.monotonic()
    run = subprocess.run(
        [str(bog), "hook", "SessionEnd", "--root", str(env.root)],
        input=json.dumps(env.payload("SessionEnd", reason="prompt_input_exit")),
        capture_output=True,
        text=True,
        env={**os.environ},
        check=False,
    )
    assert time.monotonic() - began < SESSION_END_BUDGET_S, "the extractor is detached"
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")
    wait_for(lambda: watermark(env) == s.entries[-1]["uuid"], "the extractor's watermark")
    assert len(claude_stub.calls()) == 1


def test_a_failed_extraction_shows_once_at_session_start_and_ends_with_the_next_success(
    env: Env, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    conversation(T(cwd=str(env.project), session=SESSION)).write(env.transcript)

    def extract() -> int:
        """As the extractor a hook starts runs."""
        return cli(["--root", str(env.root), "extract", str(env.transcript), "--live", "--complete"])

    claude_stub.queue("not json", "still not json")
    assert extract() == 1
    first = json.loads(env.hook("SessionStart", source="startup"))
    assert "1 failure outstanding" in first["systemMessage"]
    again = env.hook("SessionStart", source="resume")
    assert "systemMessage" not in (json.loads(again) if again else {}), "shown once per session"

    claude_stub.queue(drafted())
    assert extract() == 0
    assert failures.outstanding(env.root) == []
    capsys.readouterr()


def test_the_detached_extractor_writes_no_errors(env: Env, claude_stub: StubClaude) -> None:
    conversation(T(cwd=str(env.project), session=SESSION)).write(env.transcript)
    claude_stub.queue(drafted())
    env.hook("PreCompact", trigger="manual")
    wait_for(lambda: watermark(env) is not None, "the extractor's watermark")
    log = env.root / "log" / hooks.EXTRACT_WORKER_LOG
    assert log.exists() and log.read_text() == ""
