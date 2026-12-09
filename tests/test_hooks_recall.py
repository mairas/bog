from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pytest

from bog import context as context_module
from bog import failures, hooks, inbox, injection_log, ledger, recall, render, spawn
from bog.config import Config
from bog.context import Context
from bog.entrypoints import ENTRYPOINT_ENV
from bog.injection_log import INJECTION_LOG
from bog.state import LOG_DIR, STATE_DIR, session_dir, write_json
from bog.store.files import Memory
from bog.store.store import Draft, Store
from bog.transcripts import CHARS_PER_TOKEN
from tests.conftest import StubClaude
from tests.test_ledger import Entry, boundary, tool_result, write
from tests.test_spawn import gone

REPO_ROOT = Path(__file__).resolve().parent.parent
SESSION = "11111111-2222-3333-4444-555555555555"
WAIT_S = 20.0
POLL_S = 0.05
QUOTA_REPLY: dict[str, object] = {"result": "usage limit reached", "is_error": True, "exit": 1, "extra": {}}
Out = dict[str, object] | None


@dataclass
class Env:
    root: Path
    work: Path
    cwd: Path
    monkeypatch: pytest.MonkeyPatch

    def transcript(self, session: str = SESSION) -> Path:
        return self.work / "transcripts" / f"{session}.jsonl"

    def payload(self, event: str, session: str = SESSION, **fields: object) -> dict[str, object]:
        base: dict[str, object] = {
            "session_id": session,
            "transcript_path": str(self.transcript(session)),
            "cwd": str(self.cwd),
            "hook_event_name": event,
        }
        return {**base, **fields}

    def hook(self, event: str, payload: dict[str, object], *args: str) -> Out:
        self.monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        out = io.StringIO()
        with redirect_stdout(out):
            assert hooks.main([event, "--root", str(self.root), *args]) == 0
        text = out.getvalue()
        return cast(dict[str, object], json.loads(text)) if text else None

    def config(self, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "config.toml").write_text(text)

    def save(self, title: str, summary: str, *scope: str, days: int = 2) -> Memory:
        with Store(self.root) as store:
            created = datetime.now(UTC) - timedelta(days=days)
            return store.save(Draft("learning", title, summary, scope=scope or ("everywhere",)), created)

    def directory(self, session: str = SESSION) -> Path:
        return session_dir(self.root, session)

    def log(self) -> list[dict[str, object]]:
        path = self.root / LOG_DIR / INJECTION_LOG
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def no_sweep(root: Path, transcripts: Path) -> None:
    return None


@pytest.fixture
def env(work: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv(ENTRYPOINT_ENV, "cli")
    monkeypatch.delenv("BOG_WORKER", raising=False)
    # Sweeps are tested in test_hooks_sweep; here they would only race the recall under test.
    monkeypatch.setattr(hooks, "start_sweep", no_sweep)
    (work / "transcripts").mkdir()
    cwd = work / "project"
    cwd.mkdir()
    yield Env(work / "bog", work, cwd, monkeypatch)
    sessions = work / "bog" / "state" / "sessions"
    workers = [
        *sessions.glob(f"*/{spawn.WORKERS_DIR}/*"),
        *sessions.glob(f"*/{hooks.AGENTS_DIR}/*/{spawn.WORKERS_DIR}/*"),
    ]
    for path in workers:
        if path.name.isdigit():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(int(path.name), signal.SIGKILL)


def context(out: Out) -> str:
    assert out is not None
    specific = cast(dict[str, object], out["hookSpecificOutput"])
    return cast(str, specific["additionalContext"])


def ids_in(text: str) -> set[int]:
    return {int(m) for m in ledger.ID_RE.findall(text.encode())}


def wait_for(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(POLL_S)


def workers_done(directory: Path) -> bool:
    workers = directory / spawn.WORKERS_DIR
    return not workers.exists() or not any(workers.iterdir())


def item(memory: Memory, prompt_id: str) -> inbox.Item:
    return inbox.Item(prompt_id, time.time(), ((memory.id, render.line(memory, datetime.now(UTC))),))


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Workers the hooks would start, recorded instead of started."""
    calls: list[list[str]] = []

    def record(directory: Path, argv: list[str], cwd: Path, log: Path, tag: str) -> int:
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(spawn, "start", record)
    return calls


# --- happy paths --------------------------------------------------------------


def test_a_worker_done_before_the_first_batch_is_injected_there(env: Env, claude_stub: StubClaude) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.save("Log rotation", "Rotate the logs weekly")
    write(env.transcript(), {"type": "user", "uuid": "u1", "message": {"content": "how tight is the gasket?"}})
    claude_stub.queue('{"queries": ["pump gasket torque"]}')
    prompt = env.payload("UserPromptSubmit", prompt_id="p-1", prompt="how tight is the gasket?")
    assert env.hook("UserPromptSubmit", prompt) is None
    wait_for(lambda: workers_done(env.directory()), "the worker")
    out = env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1", tool_calls=[]))
    text = context(out)
    assert text.startswith(render.PREAMBLE)
    assert f"- bog:{gasket.id} learning, 2d: Torque the pump gasket to 12 Nm" in text
    assert ids_in(text) == {gasket.id}
    assert ledger.load(env.directory()).held() == {gasket.id}
    [ran, line] = env.log()
    assert (ran["event"], ran["ids"]) == ("UserPromptSubmit", [])
    assert (line["event"], line["prompt_id"], line["ids"], line["session"]) == (
        "PostToolBatch",
        "p-1",
        [gasket.id],
        SESSION,
    )
    assert isinstance(line["since_prompt_ms"], int) and isinstance(line["hook_ms"], int)
    assert "agent" not in line and "agent_type" not in line


def test_in_sync_mode_the_prompt_hook_injects_the_matches_itself(env: Env, spawned: list[list[str]]) -> None:
    env.config('[recall]\nmode = "sync"\n')
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.save("Log rotation", "Rotate the logs weekly")
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="pump gasket torque"))
    assert ids_in(context(out)) == {gasket.id}
    assert spawned == [], "no worker in sync mode"
    assert ledger.load(env.directory()).held() == {gasket.id}
    assert [(e["event"], e["ids"]) for e in env.log()] == [("UserPromptSubmit", [gasket.id])]


def test_session_start_injects_and_records_what_it_showed(env: Env) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    out = env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    assert ids_in(context(out)) == {memory.id}
    assert ledger.load(env.directory()).held() == {memory.id}
    assert [(e["event"], e["ids"]) for e in env.log()] == [("SessionStart", [memory.id])]


# --- edge cases ---------------------------------------------------------------


def test_an_item_ready_after_its_turn_goes_out_at_the_next_prompt(env: Env, spawned: list[list[str]]) -> None:
    env.config("[recall]\nqueries = false\n")
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    inbox.put(env.directory(), item(gasket, "p-1"))
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="next"))
    assert ids_in(context(out)) == {gasket.id}
    assert inbox.ready(env.directory()) == []


def test_a_late_item_the_ledger_holds_is_dropped(env: Env, spawned: list[list[str]]) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    write(env.transcript(), tool_result("u1", f"bog:{gasket.id} learning, 2d: from a search"))
    inbox.put(env.directory(), item(gasket, "p-1"))
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="next")) is None
    assert inbox.ready(env.directory()) == [], "the item is used up"


def test_a_new_prompt_cancels_the_older_turns_worker(env: Env) -> None:
    env.config("[recall]\nqueries = false\n")
    directory = env.directory()
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    sleeper = spawn.start(directory, sleep, env.work, env.work / "w.log", "p-1")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="something else"))
    assert not spawn.registered(directory, sleeper)
    wait_for(lambda: gone(sleeper), "the old worker to die")


@pytest.mark.parametrize(("mode", "listed"), [("worker", ["general-purpose"]), ("sync", [])])
def test_the_turn_carries_the_subagent_list_in_worker_mode(
    env: Env, spawned: list[list[str]], mode: str, listed: list[str]
) -> None:
    env.config(f'[recall]\nmode = "{mode}"\nsubagents = ["general-purpose"]\n')
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    assert json.loads((env.directory() / hooks.TURN_FILE).read_text())["subagents"] == listed
    turn = hooks._turn(env.directory())  # pyright: ignore[reportPrivateUsage]
    assert turn is not None and list(turn.subagents) == listed


def test_a_batch_with_nothing_ready_outputs_nothing(env: Env, spawned: list[list[str]]) -> None:
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None
    assert env.hook("PostToolBatch", env.payload("PostToolBatch")) is None, "no prompt id yet"


def test_another_prompts_item_waits_for_the_next_prompt(env: Env, spawned: list[list[str]]) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="gasket"))
    inbox.put(env.directory(), item(gasket, "p-1"))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-2")) is None
    assert len(inbox.ready(env.directory())) == 1


def test_a_memory_from_session_start_is_not_injected_again_until_a_compaction(
    env: Env, spawned: list[list[str]]
) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    write(env.transcript(), {"type": "user", "uuid": "u0", "message": {"content": "hello"}})
    assert ids_in(context(env.hook("SessionStart", env.payload("SessionStart", source="startup")))) == {memory.id}
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="commit style"))
    inbox.put(env.directory(), item(memory, "p-1"))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None

    write(env.transcript(), boundary("b1"))
    out = env.hook("SessionStart", env.payload("SessionStart", source="compact"))
    assert ids_in(context(out)) == {memory.id}, "the compaction dropped it from context"


def test_a_compaction_not_yet_in_the_transcript_still_resets(env: Env) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    out = env.hook("SessionStart", env.payload("SessionStart", source="compact"))
    assert ids_in(context(out)) == {memory.id}


def test_clear_resets_the_ledger(env: Env) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    write(env.transcript(), tool_result("u1", f"bog:{memory.id}"))
    assert ids_in(context(env.hook("SessionStart", env.payload("SessionStart", source="clear")))) == {memory.id}


@pytest.mark.parametrize(
    "shown",
    [
        tool_result("u1", "## Recalled from bog\n- bog:{id} learning, 2d: from the bog MCP search"),
        tool_result("u1", "The bog-recall agent found bog:{id}, which applies."),
        tool_result("u1", "bog:{id}"),
    ],
    ids=["mcp-result", "agent-result", "own-save"],
)
def test_an_id_the_transcript_shows_is_not_injected(env: Env, spawned: list[list[str]], shown: Entry) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    write(env.transcript(), json.loads(json.dumps(shown).replace("{id}", str(memory.id))))
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="commit style"))
    inbox.put(env.directory(), item(memory, "p-1"))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None
    assert memory.id in ledger.load(env.directory()).held()


def test_a_fork_skips_what_its_parent_was_shown(env: Env) -> None:
    shown = env.save("Commit style", "Write commit subjects in the imperative")
    other = env.save("Branch names", "Name branches type/description")
    fork = "99999999-2222-3333-4444-555555555555"
    write(env.transcript(fork), tool_result("u1", f"- bog:{shown.id} learning, 2d: from the parent's start"))
    out = env.hook("SessionStart", env.payload("SessionStart", session=fork, source="fork"))
    assert ids_in(context(out)) == {other.id}
    assert ledger.load(env.directory(fork)).held() == {shown.id, other.id}


def test_a_fork_whose_transcript_is_not_written_yet_gets_no_start_block(env: Env) -> None:
    # Claude Code writes a fork's transcript at its first message, after
    # SessionStart; the fork's context already holds its parent's block.
    env.save("Commit style", "Write commit subjects in the imperative")
    fork = "99999999-2222-3333-4444-555555555555"
    assert not env.transcript(fork).exists()
    assert env.hook("SessionStart", env.payload("SessionStart", session=fork, source="fork")) is None
    assert ledger.load(env.directory(fork)).held() == set()


def test_after_a_skipped_start_a_fork_learns_its_parents_ids_from_the_copied_history(env: Env) -> None:
    env.config('[recall]\nmode = "sync"\n')
    shown = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    other = env.save("Pump gasket material", "Use the EPDM pump gasket")
    fork = "99999999-2222-3333-4444-555555555555"
    env.hook("SessionStart", env.payload("SessionStart", session=fork, source="fork"))
    write(env.transcript(fork), tool_result("u1", f"- bog:{shown.id} learning, 2d: from the parent's start"))
    payload = env.payload("UserPromptSubmit", session=fork, prompt_id="p-1", prompt="pump gasket")
    assert ids_in(context(env.hook("UserPromptSubmit", payload))) == {other.id}
    assert ledger.load(env.directory(fork)).held() == {shown.id, other.id}


def test_a_resumed_session_rebuilds_its_ledger_from_the_transcript(env: Env) -> None:
    shown = env.save("Commit style", "Write commit subjects in the imperative")
    write(env.transcript(), tool_result("u1", f"bog:{shown.id}"))
    ledger.save(env.directory(), ledger.Ledger(offset=env.transcript().stat().st_size))
    assert env.hook("SessionStart", env.payload("SessionStart", source="resume")) is None


def test_with_n_zero_no_requery_runs(env: Env, spawned: list[list[str]]) -> None:
    env.config("[recall]\nrequery_every = 0\n")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    for _ in range(100):
        env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1"))
    assert len(spawned) == 1, "only the prompt's own worker"


def test_with_n_set_a_hundred_batch_turn_starts_at_most_m(env: Env, spawned: list[list[str]]) -> None:
    env.config("[recall]\nrequery_every = 3\nrequery_max = 2\n")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    for _ in range(100):
        env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1"))
    requeries = [argv for argv in spawned if "--requery" in argv]
    assert len(requeries) == 2
    assert all(argv[argv.index("--prompt-id") + 1] == "p-1" for argv in requeries)


def test_a_requery_starts_every_nth_batch(env: Env, spawned: list[list[str]]) -> None:
    env.config("[recall]\nrequery_every = 3\nrequery_max = 5\n")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    started: list[int] = []
    for _ in range(7):
        env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1"))
        started.append(sum("--requery" in argv for argv in spawned))
    assert started == [0, 0, 1, 1, 1, 2, 2]


# --- deadlines ----------------------------------------------------------------

# A hung call waits this long unless released; far past every deadline here.
HANG_S = 10.0
# Deadlines shortened for the tests, still well above what the work they bound takes.
SHORT_S = 0.3


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """Set when the test ends, so no hung call's thread outlives it."""
    event = threading.Event()
    yield event
    event.set()


def hung_detect(release: threading.Event) -> Callable[[str, Config], Context]:
    def detect(cwd: str, settings: Config) -> Context:
        release.wait(HANG_S)
        return Context(("repo:acme/hung",))

    return detect


def test_detection_past_its_deadline_gives_no_scope_and_caches_nothing(env: Env, release: threading.Event) -> None:
    env.monkeypatch.setattr(context_module, "detect", hung_detect(release))
    started = time.monotonic()
    found = hooks.context_for(env.directory(), str(env.cwd), Config(), SHORT_S)
    assert time.monotonic() - started < HANG_S / 2
    assert found.scopes == ()
    assert not (env.directory() / hooks.SCOPES_FILE).exists()


def test_session_start_keeps_detection_to_its_deadline(env: Env, release: threading.Event) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    env.monkeypatch.setattr(hooks, "DETECT_DEADLINE_S", SHORT_S)
    env.monkeypatch.setattr(context_module, "detect", hung_detect(release))
    started = time.monotonic()
    out = env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    assert time.monotonic() - started < HANG_S / 2
    assert ids_in(context(out)) == {memory.id}


def test_scopes_are_detected_once_per_directory(env: Env) -> None:
    detected: list[str] = []
    real = context_module.detect

    def counting(cwd: str, settings: Config) -> Context:
        detected.append(cwd)
        return real(cwd, settings)

    env.monkeypatch.setattr(context_module, "detect", counting)
    other = env.work / "other"
    other.mkdir()
    first = hooks.context_for(env.directory(), str(env.cwd), Config(), None)
    assert hooks.context_for(env.directory(), str(env.cwd), Config(), None).scopes == first.scopes
    hooks.context_for(env.directory(), str(other), Config(), None)
    hooks.context_for(env.directory(), str(other), Config(), None)
    assert detected == [str(env.cwd), str(other)]


def test_a_sync_recall_over_budget_injects_nothing_and_a_later_one_ends_the_failure(
    env: Env, spawned: list[list[str]], release: threading.Event
) -> None:
    env.config('[recall]\nmode = "sync"\n')
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    real = recall.search

    def hung(*args: object, **kwargs: object) -> list[Memory]:
        release.wait(HANG_S)
        return []

    env.monkeypatch.setattr(hooks, "SYNC_RECALL_BUDGET_S", SHORT_S)
    env.monkeypatch.setattr(recall, "search", hung)
    started = time.monotonic()
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket")) is None
    assert time.monotonic() - started < HANG_S / 2
    assert [(f.job, f.unit) for f in failures.outstanding(env.root)] == [("recall", "turn")]
    env.monkeypatch.setattr(recall, "search", real)
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="pump gasket torque"))
    assert ids_in(context(out)) == {gasket.id}
    assert failures.outstanding(env.root) == []


def test_a_hung_detection_leaves_the_sync_search_its_whole_budget(
    env: Env, spawned: list[list[str]], release: threading.Event
) -> None:
    env.config('[recall]\nmode = "sync"\n')
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.monkeypatch.setattr(hooks, "DETECT_DEADLINE_S", SHORT_S)
    env.monkeypatch.setattr(hooks, "SYNC_RECALL_BUDGET_S", SHORT_S)
    env.monkeypatch.setattr(context_module, "detect", hung_detect(release))
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="pump gasket torque"))
    assert ids_in(context(out)) == {gasket.id}
    assert failures.outstanding(env.root) == []


# --- the injection log --------------------------------------------------------


def test_a_prompt_whose_recall_finds_nothing_logs_a_line_with_no_ids(env: Env) -> None:
    env.config('[recall]\nmode = "sync"\n')
    env.save("Log rotation", "Rotate the logs weekly")
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="pump gasket")) is None
    [line] = env.log()
    assert (line["event"], line["prompt_id"], line["ids"], line["session"]) == ("UserPromptSubmit", "p-1", [], SESSION)
    assert isinstance(line["since_prompt_ms"], int) and isinstance(line["hook_ms"], int)


def test_an_async_prompt_logs_that_it_ran(env: Env, spawned: list[list[str]]) -> None:
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket")) is None
    assert [(e["event"], e["ids"]) for e in env.log()] == [("UserPromptSubmit", [])]


def test_a_prompt_whose_late_items_the_ledger_holds_logs_a_line_with_no_ids(env: Env, spawned: list[list[str]]) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    write(env.transcript(), tool_result("u1", f"bog:{gasket.id} learning, 2d: from a search"))
    inbox.put(env.directory(), item(gasket, "p-1"))
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="next")) is None
    assert [(e["event"], e["prompt_id"], e["ids"]) for e in env.log()] == [("UserPromptSubmit", "p-2", [])]


def test_a_session_start_with_nothing_to_show_logs_a_line_with_no_ids(env: Env) -> None:
    assert env.hook("SessionStart", env.payload("SessionStart", source="startup")) is None
    [line] = env.log()
    assert (line["event"], line["ids"], line["session"]) == ("SessionStart", [], SESSION)
    assert isinstance(line["hook_ms"], int) and line["since_prompt_ms"] is None


def test_a_batch_with_nothing_ready_logs_nothing(env: Env, spawned: list[list[str]]) -> None:
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1"))
    assert [e["event"] for e in env.log()] == ["UserPromptSubmit"], "only the prompt, not every batch"


def test_a_batch_whose_items_the_ledger_holds_logs_a_line_with_no_ids(env: Env, spawned: list[list[str]]) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    write(env.transcript(), tool_result("u1", f"bog:{gasket.id}"))
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    inbox.put(env.directory(), item(gasket, "p-1"))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None
    assert [(e["event"], e["ids"]) for e in env.log()] == [("UserPromptSubmit", []), ("PostToolBatch", [])]


def test_a_failed_log_write_keeps_the_delivery(env: Env, spawned: list[list[str]]) -> None:
    def broken(path: Path, value: object) -> None:
        raise OSError("no space left on device")

    env.monkeypatch.setattr(injection_log, "append_json_line", broken)
    memory = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    assert ids_in(context(env.hook("SessionStart", env.payload("SessionStart", source="startup")))) == {memory.id}
    env.config('[recall]\nmode = "sync"\n')
    other = env.save("Bilge pump fuse", "The bilge pump fuse is 15 A")
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="bilge pump fuse"))
    assert ids_in(context(out)) == {other.id}
    assert failures.outstanding(env.root) == []


# --- the ledger's context start -----------------------------------------------


@pytest.mark.parametrize("in_transcript", [True, False])
def test_a_compaction_restarts_the_sessions_context(env: Env, in_transcript: bool) -> None:
    write(env.transcript(), {"type": "user", "uuid": "u0", "message": {"content": "hello"}})
    old = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    ledger.save(env.directory(), ledger.Ledger(context_started=old))
    if in_transcript:
        write(env.transcript(), boundary("b1"))
    before = datetime.now(UTC)
    env.hook("SessionStart", env.payload("SessionStart", source="compact"))
    started = ledger.load(env.directory()).context_started
    assert started is not None and datetime.fromisoformat(started) >= before


# --- the version check --------------------------------------------------------


def test_a_matching_plugin_version_ends_the_version_failure(env: Env) -> None:
    failures.record(env.root, "version", "plugin", "the plugin is version 9.9.9", datetime.now(UTC))
    plugin = env.work / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    manifest = {"name": "bog", "version": version("bog")}
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps(manifest))
    env.hook("SessionStart", env.payload("SessionStart", source="startup"), "--plugin-root", str(plugin))
    assert failures.outstanding(env.root) == []


def test_a_hook_errors_record_withholds_never_store_text(env: Env) -> None:
    env.config("never_store = ['(?i)harbour-ledger']\n")

    def broken(root: Path, payload: dict[str, object], plugin_root: Path | None) -> None:
        raise RuntimeError("cannot read /data/Harbour-Ledger/notes.md")

    env.monkeypatch.setattr(hooks, "session_start", broken)
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    [failure] = failures.outstanding(env.root)
    assert failure.job == "hook" and "RuntimeError" in failure.detail
    logged = (env.root / LOG_DIR / failures.FAILURE_LOG).read_text()
    assert "harbour-ledger" not in (failure.detail + logged).lower()


def notes(env: Env, count: int) -> tuple[tuple[int, str], ...]:
    memories = [env.save(f"Note {i}", f"Note {i}: " + "detail " * 30) for i in range(count)]
    return tuple((m.id, render.line(m, datetime.now(UTC))) for m in memories)


def test_a_delivery_keeps_to_the_cap(env: Env, spawned: list[list[str]]) -> None:
    env.config("[recall]\ncap = 2\n")
    lines = notes(env, 5)
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="notes"))
    inbox.put(env.directory(), inbox.Item("p-1", time.time(), lines))
    shown = ids_in(context(env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1"))))
    assert shown == {lines[0][0], lines[1][0]}


def test_a_turns_deliveries_keep_to_its_budget(env: Env, spawned: list[list[str]]) -> None:
    budget_tokens = 300
    env.config(f"[recall]\nbudget_tokens = {budget_tokens}\n")
    lines = notes(env, 5)
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="notes"))
    inbox.put(env.directory(), inbox.Item("p-1", time.time(), lines[:3]))
    first = context(env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")))
    assert len(first) <= budget_tokens * CHARS_PER_TOKEN
    assert ids_in(first) == {lines[0][0]}, "a line that does not fit is left out"
    inbox.put(env.directory(), inbox.Item("p-1", time.time(), lines[3:]))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None, "the budget is spent"
    out = env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-2", prompt="more"))
    assert out is None, "the spent item was claimed, not left for later"


# --- subagents ------------------------------------------------------------------

AGENT, OTHER_AGENT = "a1f2e3d4c5b6a7980", "a0b1c2d3e4f5a6b7c"
LISTED = '[recall]\nqueries = false\nsubagents = ["general-purpose"]\n'
TASK = "Implement the pump driver's torque limit."


@dataclass
class Start:
    directory: Path
    argv: list[str]
    tag: str


@pytest.fixture
def starts(monkeypatch: pytest.MonkeyPatch) -> list[Start]:
    """Subagent workers the hooks would start, with where and under what tag, recorded instead of started."""
    calls: list[Start] = []

    def record(directory: Path, argv: list[str], cwd: Path, log: Path, tag: str) -> int:
        # The parent's own prompt worker is not under test here.
        if "--agent" in argv:
            calls.append(Start(directory, list(argv), tag))
        return 0

    monkeypatch.setattr(spawn, "start", record)
    return calls


def subagent_transcript(env: Env, agent: str = AGENT) -> Path:
    return env.work / "transcripts" / SESSION / "subagents" / f"agent-{agent}.jsonl"


def give_task(env: Env, text: str = TASK, agent: str = AGENT) -> Path:
    path = subagent_transcript(env, agent)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, {"type": "user", "isSidechain": True, "agentId": agent, "message": {"role": "user", "content": text}})
    return path


def agent_dir(env: Env, agent: str = AGENT) -> Path:
    return env.directory() / hooks.AGENTS_DIR / agent


def sub_batch(env: Env, agent: str = AGENT, agent_type: str = "general-purpose") -> Out:
    payload = env.payload("PostToolBatch", prompt_id="p-1", agent_id=agent, agent_type=agent_type, tool_calls=[])
    return env.hook("PostToolBatch", payload)


def prompt(env: Env, prompt_id: str = "p-1") -> None:
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id=prompt_id, prompt="gasket"))


@pytest.mark.parametrize(
    ("setting", "agent_type"),
    [("[recall]\nqueries = false\nsubagents = []\n", "general-purpose"), (LISTED, "Explore")],
    ids=["empty-list", "not-listed"],
)
def test_an_unlisted_subagents_batch_does_nothing_and_leaves_the_inbox(
    env: Env, starts: list[Start], setting: str, agent_type: str
) -> None:
    env.config(setting)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    give_task(env)
    inbox.put(env.directory(), item(gasket, "p-1"))
    assert sub_batch(env, agent_type=agent_type) is None
    assert sub_batch(env, agent_type=agent_type) is None
    assert starts == [] and not (env.directory() / hooks.AGENTS_DIR).exists()
    assert len(inbox.ready(env.directory())) == 1
    assert ids_in(context(env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")))) == {gasket.id}


def test_a_listed_subagents_worker_runs_and_a_later_batch_delivers(env: Env, claude_stub: StubClaude) -> None:
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    env.save("Log rotation", "Rotate the logs weekly")
    env.config('[recall]\nsubagents = ["general-purpose"]\npick = false\n')
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt=""))
    give_task(env, "Check how tight the pump gasket must be.")
    claude_stub.queue('{"queries": ["pump gasket torque"]}')
    assert sub_batch(env) is None
    wait_for(lambda: workers_done(agent_dir(env)), "the subagent's worker")
    assert not (agent_dir(env) / hooks.REQUEST_FILE).exists()
    assert ids_in(context(sub_batch(env))) == {gasket.id}


def test_an_unlisted_subagents_batch_reads_no_config(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    prompt(env)
    give_task(env)
    env.config("not = [valid")
    assert sub_batch(env, agent_type="Explore") is None
    assert failures.outstanding(env.root) == [], "a config read would have failed"
    assert starts == []


def test_a_listed_subagents_first_batch_starts_one_worker_on_its_task(env: Env, starts: list[Start]) -> None:
    env.config('[recall]\ncap = 3\nbudget_tokens = 400\nrequery_every = 2\nsubagents = ["general-purpose"]\n')
    prompt(env)
    transcript = give_task(env)
    assert sub_batch(env) is None
    [start] = starts
    assert (start.directory, start.tag) == (agent_dir(env), AGENT)
    assert start.argv[start.argv.index("--agent") + 1] == AGENT
    assert start.argv[start.argv.index("--session") + 1] == SESSION
    request = json.loads((agent_dir(env) / hooks.REQUEST_FILE).read_text())
    assert request == {
        "agent_id": AGENT,
        "prompt": TASK,
        "cwd": str(env.cwd),
        "transcript_path": str(transcript),
    }
    turn = hooks._turn(agent_dir(env))  # pyright: ignore[reportPrivateUsage]
    assert turn is not None
    assert (turn.prompt_id, turn.cap, turn.budget_chars) == ("p-1", 3, int(400 * CHARS_PER_TOKEN))
    assert (turn.requery_every, turn.requery_max, turn.live) == (None, 0, False)
    assert sub_batch(env) is None
    assert len(starts) == 1, "one worker per run"


def test_a_listed_subagents_later_batch_delivers_from_its_own_inbox(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    give_task(env)
    sub_batch(env)
    inbox.put(agent_dir(env), item(gasket, AGENT))
    text = context(sub_batch(env))
    assert text.startswith(render.PREAMBLE) and ids_in(text) == {gasket.id}
    assert ledger.load(agent_dir(env)).held() == {gasket.id}
    assert ledger.load(env.directory()).held() == set(), "the parent's ledger is the parent's"
    turn = hooks._turn(agent_dir(env))  # pyright: ignore[reportPrivateUsage]
    assert turn is not None and turn.used_chars == len(text)
    [_, line] = env.log()
    assert (line["event"], line["ids"], line["prompt_id"]) == ("PostToolBatch", [gasket.id], "p-1")
    assert (line["agent"], line["agent_type"], line["since_prompt_ms"]) == (AGENT, "general-purpose", None)
    assert isinstance(line["hook_ms"], int)
    assert inbox.ready(agent_dir(env)) == []


def test_two_listed_subagents_each_claim_only_their_own(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    fuse = env.save("Bilge pump fuse", "The bilge pump fuse is 15 A")
    prompt(env)
    give_task(env)
    give_task(env, "Check the bilge wiring.", OTHER_AGENT)
    sub_batch(env)
    sub_batch(env, OTHER_AGENT)
    assert [(s.directory, s.tag) for s in starts] == [
        (agent_dir(env), AGENT),
        (agent_dir(env, OTHER_AGENT), OTHER_AGENT),
    ]
    inbox.put(agent_dir(env), item(gasket, AGENT))
    inbox.put(agent_dir(env, OTHER_AGENT), item(fuse, OTHER_AGENT))
    assert ids_in(context(sub_batch(env, OTHER_AGENT))) == {fuse.id}
    assert ids_in(context(sub_batch(env))) == {gasket.id}


def test_a_subagent_never_claims_the_parents_item(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    give_task(env)
    inbox.put(env.directory(), item(gasket, "p-1"))
    sub_batch(env)
    assert sub_batch(env) is None
    assert ids_in(context(env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")))) == {gasket.id}


def test_the_parent_never_claims_a_subagents_item(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    give_task(env)
    sub_batch(env)
    inbox.put(agent_dir(env), item(gasket, AGENT))
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None
    assert prompt(env, "p-2") is None and len(inbox.ready(agent_dir(env))) == 1


@pytest.mark.parametrize("written", [False, True], ids=["no-transcript", "no-task-line"])
def test_a_subagent_with_no_task_yet_starts_on_a_later_batch(env: Env, starts: list[Start], written: bool) -> None:
    env.config(LISTED)
    prompt(env)
    if written:
        subagent_transcript(env).parent.mkdir(parents=True)
        subagent_transcript(env).write_text('{"type": "user", "message": {"content": "half')
    assert sub_batch(env) is None
    assert starts == [] and not (env.directory() / hooks.AGENTS_DIR).exists()
    assert failures.outstanding(env.root) == []
    subagent_transcript(env).unlink(missing_ok=True)
    give_task(env)
    sub_batch(env)
    assert [s.tag for s in starts] == [AGENT]


def test_a_failed_worker_start_writes_no_turn_and_the_next_batch_starts_it(
    env: Env, starts: list[Start], monkeypatch: pytest.MonkeyPatch
) -> None:
    env.config(LISTED)
    prompt(env)
    give_task(env)
    recording = spawn.start

    def broken(directory: Path, argv: list[str], cwd: Path, log: Path, tag: str) -> int:
        raise OSError("fork failed")

    monkeypatch.setattr(spawn, "start", broken)
    assert sub_batch(env) is None
    assert not (agent_dir(env) / hooks.TURN_FILE).exists()
    assert not (agent_dir(env) / hooks.REQUEST_FILE).exists(), "the task is not kept"
    assert [(f.job, f.unit) for f in failures.outstanding(env.root)] == [("hook", "PostToolBatch")]
    monkeypatch.setattr(spawn, "start", recording)
    sub_batch(env)
    assert [s.tag for s in starts] == [AGENT]
    assert (agent_dir(env) / hooks.TURN_FILE).exists()
    assert failures.outstanding(env.root) == [], "the next batch ended the hook's failure"


def test_a_listed_subagent_gets_nothing_in_sync_mode(env: Env, starts: list[Start]) -> None:
    env.config('[recall]\nmode = "sync"\nsubagents = ["general-purpose"]\n')
    prompt(env)
    give_task(env)
    assert sub_batch(env) is None
    assert starts == [] and not (env.directory() / hooks.AGENTS_DIR).exists()


def test_a_listed_subagent_gets_nothing_while_paused(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    prompt(env)
    give_task(env)
    failures.pause(env.root, datetime.now(UTC), "quota")
    assert sub_batch(env) is None
    assert starts == [] and not (env.directory() / hooks.AGENTS_DIR).exists()


def test_a_ready_item_the_subagent_holds_shows_and_logs_nothing(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    transcript = give_task(env)
    sub_batch(env)
    write(transcript, tool_result("u1", f"bog:{gasket.id} learning, 2d: from a search"))
    inbox.put(agent_dir(env), item(gasket, AGENT))
    assert sub_batch(env) is None
    assert sub_batch(env) is None, "nothing claimed"
    assert [e["event"] for e in env.log()] == ["UserPromptSubmit"]


def test_a_subagent_over_its_budget_logs_nothing(env: Env, starts: list[Start]) -> None:
    env.config('[recall]\nbudget_tokens = 1\nsubagents = ["general-purpose"]\n')
    gasket = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt(env)
    give_task(env)
    sub_batch(env)
    inbox.put(agent_dir(env), item(gasket, AGENT))
    assert sub_batch(env) is None
    assert [e["event"] for e in env.log()] == ["UserPromptSubmit"]


def test_a_listed_subagent_without_a_prompt_id_still_starts(env: Env, starts: list[Start]) -> None:
    env.config(LISTED)
    prompt(env)
    give_task(env)
    payload = env.payload("PostToolBatch", agent_id=AGENT, agent_type="general-purpose", tool_calls=[])
    env.hook("PostToolBatch", payload)
    assert [s.tag for s in starts] == [AGENT]


@pytest.mark.parametrize("agent", ["../a1", "a/b", "", 7])
def test_an_unsafe_agent_id_does_nothing(env: Env, starts: list[Start], agent: object) -> None:
    env.config(LISTED)
    prompt(env)
    give_task(env)
    payload = env.payload("PostToolBatch", prompt_id="p-1", agent_id=agent, agent_type="general-purpose")
    assert env.hook("PostToolBatch", payload) is None
    assert starts == [] and not (env.directory() / hooks.AGENTS_DIR).exists()


def test_a_subagent_gets_what_the_parent_was_shown_within_the_parents_cap(env: Env, starts: list[Start]) -> None:
    env.config('[recall]\ncap = 2\nsubagents = ["general-purpose"]\n')
    lines = notes(env, 3)
    prompt(env)
    give_task(env)
    inbox.put(env.directory(), inbox.Item("p-1", time.time(), lines[:1]))
    assert ids_in(context(env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")))) == {lines[0][0]}
    sub_batch(env)
    inbox.put(agent_dir(env), inbox.Item(AGENT, time.time(), lines))
    assert ids_in(context(sub_batch(env))) == {lines[0][0], lines[1][0]}


def test_a_new_prompt_does_not_cancel_a_subagents_worker(env: Env) -> None:
    env.config(LISTED)
    directory = agent_dir(env)
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    sleeper = spawn.start(directory, sleep, env.work, env.work / "w.log", AGENT)
    prompt(env, "p-2")
    assert spawn.registered(directory, sleeper) and not gone(sleeper)


# --- inert runs ---------------------------------------------------------------


@pytest.mark.parametrize("variable", [("BOG_WORKER", "1"), (ENTRYPOINT_ENV, "sdk-cli")])
@pytest.mark.parametrize("event", hooks.EVENTS)
def test_a_worker_or_a_non_interactive_run_gets_nothing(env: Env, variable: tuple[str, str], event: str) -> None:
    env.save("Commit style", "Write commit subjects in the imperative")
    env.config('[recall]\nmode = "sync"\n')
    before = sorted(p.relative_to(env.root) for p in env.root.rglob("*"))
    name, value = variable
    payload = env.payload(event, prompt_id="p-1", prompt="commit style", source="startup")
    bog = Path(sys.executable).parent / "bog"
    run = subprocess.run(
        [str(bog), "hook", event, "--root", str(env.root)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**os.environ, name: value},
        check=False,
    )
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")
    assert sorted(p.relative_to(env.root) for p in env.root.rglob("*")) == before


def test_the_command_runs_hooks_with_no_entrypoint_set(env: Env) -> None:
    memory = env.save("Commit style", "Write commit subjects in the imperative")
    # A separate process: no sweep is due, so none outlives the test.
    write_json(env.root / STATE_DIR / hooks.SWEEP_STAMP, {"next": time.time() + 3600})
    bog = Path(sys.executable).parent / "bog"
    environment = {k: v for k, v in os.environ.items() if k != ENTRYPOINT_ENV}
    run = subprocess.run(
        [str(bog), "hook", "SessionStart", "--root", str(env.root)],
        input=json.dumps(env.payload("SessionStart", source="startup")),
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert run.returncode == 0 and run.stderr == ""
    assert ids_in(context(json.loads(run.stdout))) == {memory.id}


# --- failures -----------------------------------------------------------------


def test_a_worker_abort_leaves_no_item_records_a_failure_and_a_pause(env: Env, claude_stub: StubClaude) -> None:
    env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    claude_stub.queue(QUOTA_REPLY)
    started = time.monotonic()
    assert env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket")) is None
    assert time.monotonic() - started < WAIT_S / 4, "the prompt does not wait for the worker"
    wait_for(lambda: workers_done(env.directory()), "the worker")
    assert inbox.ready(env.directory()) == []
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", prompt_id="p-1")) is None
    assert [(f.job, f.unit) for f in failures.outstanding(env.root)] == [("recall", "turn")]
    assert failures.paused_until(env.root, datetime.now(UTC)) is not None


def test_a_paused_prompt_starts_no_worker(env: Env, spawned: list[list[str]]) -> None:
    failures.pause(env.root, datetime.now(UTC), "quota")
    env.hook("UserPromptSubmit", env.payload("UserPromptSubmit", prompt_id="p-1", prompt="gasket"))
    assert spawned == []


def test_session_start_shows_outstanding_failures_once_and_none_after_a_success(env: Env) -> None:
    failures.record(env.root, "recall", "turn", "quota: usage limit reached", datetime.now(UTC))
    first = env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    assert first is not None and "1 failure outstanding" in cast(str, first["systemMessage"])
    again = env.hook("SessionStart", env.payload("SessionStart", source="compact"))
    assert again is None or "systemMessage" not in again
    failures.succeed(env.root, "recall", "turn")
    later = "22222222-2222-3333-4444-555555555555"
    out = env.hook("SessionStart", env.payload("SessionStart", session=later, source="startup"))
    assert out is None or "systemMessage" not in out


def test_an_unwritable_log_with_a_version_mismatch_keeps_the_delivery(env: Env) -> None:
    memory = env.save("Pump gasket torque", "Torque the pump gasket to 12 Nm")
    plugin = env.work / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text('{"name": "bog", "version": "9.9.9"}')
    (env.root / "log").mkdir(exist_ok=True)
    (env.root / "log").chmod(0o500)
    try:
        out = env.hook("SessionStart", env.payload("SessionStart", source="startup"), "--plugin-root", str(plugin))
    finally:
        (env.root / "log").chmod(0o700)
    assert ids_in(context(out)) == {memory.id}


def test_a_plugin_version_other_than_the_clis_is_a_failure(env: Env) -> None:
    plugin = env.work / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text('{"name": "bog", "version": "9.9.9"}')
    out = env.hook("SessionStart", env.payload("SessionStart", source="startup"), "--plugin-root", str(plugin))
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == ("version", "plugin") and "9.9.9" in failure.detail
    assert out is not None and "version (plugin)" in cast(str, out["systemMessage"])


def test_the_shipped_plugin_matches_the_cli_version(env: Env) -> None:
    env.hook("SessionStart", env.payload("SessionStart", source="startup"), "--plugin-root", str(REPO_ROOT / "plugin"))
    assert failures.outstanding(env.root) == []


def test_a_hook_error_is_recorded_and_the_hook_exits_quietly(env: Env) -> None:
    env.config("not = [valid")
    assert env.hook("SessionStart", env.payload("SessionStart", source="startup")) is None
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == ("hook", "SessionStart") and "ConfigError" in failure.detail


def test_a_hook_error_ends_when_the_hook_next_succeeds(env: Env) -> None:
    env.config("not = [valid")
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    failures.record(env.root, "recall", "turn", "quota", datetime.now(UTC))
    (env.root / "config.toml").unlink()
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    assert [(f.job, f.unit) for f in failures.outstanding(env.root)] == [("recall", "turn")]


def test_an_unsafe_session_id_or_bad_input_does_nothing(env: Env) -> None:
    assert env.hook("SessionStart", env.payload("SessionStart", session="../../x", source="startup")) is None
    assert env.hook("PostToolBatch", env.payload("PostToolBatch", session="", prompt_id="p-1")) is None
    assert not (env.root / "state").exists()
    env.monkeypatch.setattr(sys, "stdin", io.StringIO("[1, 2]"))
    assert hooks.main(["PostToolBatch", "--root", str(env.root)]) == 0
    assert hooks.main(["Stop", "--root", str(env.root)]) == 0


# --- the plugin ---------------------------------------------------------------


def test_the_plugin_runs_bog_hook_for_each_event() -> None:
    config = json.loads((REPO_ROOT / "plugin" / "hooks" / "hooks.json").read_text())
    events = config["hooks"]
    assert sorted(events) == sorted(hooks.EVENTS)
    for event, groups in events.items():
        [group] = groups
        [command] = group["hooks"]
        assert command["type"] == "command"
        assert command["command"].split()[:3] == ["bog", "hook", event]
    assert events["SessionStart"][0]["matcher"] == "startup|resume|clear|compact|fork"
    assert '--plugin-root "${CLAUDE_PLUGIN_ROOT}"' in events["SessionStart"][0]["hooks"][0]["command"]


def test_the_plugin_version_is_the_packages() -> None:
    manifest = json.loads((REPO_ROOT / "plugin" / ".claude-plugin" / "plugin.json").read_text())
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert manifest["name"] == "bog" and manifest["version"] == project["project"]["version"]


def test_the_marketplace_lists_the_plugin_at_the_packages_version() -> None:
    marketplace = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text())
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    [entry] = marketplace["plugins"]
    assert entry["name"] == "bog" and entry["source"] == "./plugin"
    assert entry["version"] == project["project"]["version"]
