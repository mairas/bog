"""Starting the sweep from SessionStart and Stop, throttled by one stamp."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from bog import failures, hooks, spawn
from bog.entrypoints import ENTRYPOINT_ENV
from bog.state import STATE_DIR, read_json, write_json
from bog.store.store import Draft, Store
from tests.conftest import NOW, StubClaude
from tests.test_hooks_recall import WAIT_S, no_sweep, wait_for
from tests.test_summarize import FIRST
from tests.test_sweep import conversation

SESSION = "11111111-2222-3333-4444-555555555555"
SECONDS_PER_MINUTE = 60


class Hooks:
    def __init__(self, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.work, self.monkeypatch = work, monkeypatch
        self.root = work / "bog"
        self.transcripts = work / "projects"
        self.project = work / "home" / "w" / "boat-ops"
        self.project.mkdir(parents=True)

    def transcript(self) -> Path:
        return self.transcripts / "-w-boat-ops" / f"{SESSION}.jsonl"

    def payload(self, event: str, **fields: object) -> dict[str, object]:
        base: dict[str, object] = {
            "session_id": SESSION,
            "transcript_path": str(self.transcript()),
            "cwd": str(self.project),
            "hook_event_name": event,
        }
        return {**base, **fields}

    def hook(self, event: str, payload: dict[str, object]) -> str:
        self.monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        out = io.StringIO()
        with redirect_stdout(out):
            assert hooks.main([event, "--root", str(self.root)]) == 0
        return out.getvalue()

    def config(self, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "config.toml").write_text(text)

    def next_sweep(self) -> float:
        value = (read_json(self.root / STATE_DIR / hooks.SWEEP_STAMP) or {}).get("next")
        assert isinstance(value, float)
        return value


@pytest.fixture
def env(work: Path, monkeypatch: pytest.MonkeyPatch) -> Hooks:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv(ENTRYPOINT_ENV, "cli")
    monkeypatch.delenv("BOG_WORKER", raising=False)
    return Hooks(work, monkeypatch)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Sweeps the hooks would start, recorded instead of started."""
    calls: list[list[str]] = []

    def record(argv: Sequence[str], cwd: Path, log: Path) -> int:
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(spawn, "detach", record)
    return calls


def test_stop_firing_repeatedly_within_the_interval_starts_one_sweep(env: Hooks, started: list[list[str]]) -> None:
    before = time.time()
    for _ in range(3):
        assert env.hook("Stop", env.payload("Stop", stop_hook_active=False)) == ""
    assert started == [
        [sys.executable, "-m", "bog.sweep", "--root", str(env.root), "--transcripts", str(env.transcripts)]
    ]
    interval = 15 * SECONDS_PER_MINUTE
    assert before + interval <= env.next_sweep() <= time.time() + interval


def test_session_start_and_stop_share_the_stamp(env: Hooks, started: list[list[str]]) -> None:
    env.hook("SessionStart", env.payload("SessionStart", source="startup"))
    env.hook("Stop", env.payload("Stop"))
    env.hook("SessionStart", env.payload("SessionStart", source="clear"))
    assert len(started) == 1


def test_a_sweep_that_fails_to_start_at_session_start_keeps_the_output_and_is_a_failure(
    env: Hooks, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Store(env.root) as store:
        memory = store.save(Draft("learning", "Pump gasket torque", scope=("everywhere",)), datetime.now(UTC))
    failures.record(env.root, "recall", "turn", "quota: usage limit reached", datetime.now(UTC))

    def cannot_start(root: Path, transcripts: Path) -> None:
        raise OSError("cannot spawn the sweep")

    monkeypatch.setattr(hooks, "start_sweep", cannot_start)
    before = time.time()
    out = json.loads(env.hook("SessionStart", env.payload("SessionStart", source="startup")))
    assert f"bog:{memory.id}" in out["hookSpecificOutput"]["additionalContext"]
    assert "1 failure outstanding" in out["systemMessage"]
    assert env.next_sweep() >= before, "the stamp is still pushed on"
    found = {(f.job, f.unit): f.detail for f in failures.outstanding(env.root)}
    assert "cannot spawn the sweep" in found[("hook", hooks.SWEEP_START)]

    monkeypatch.setattr(hooks, "start_sweep", no_sweep)
    write_json(env.root / STATE_DIR / hooks.SWEEP_STAMP, {"next": time.time() - 1})
    env.hook("Stop", env.payload("Stop"))
    assert ("hook", hooks.SWEEP_START) not in {(f.job, f.unit) for f in failures.outstanding(env.root)}


def test_a_stop_after_the_interval_starts_another_sweep(env: Hooks, started: list[list[str]]) -> None:
    env.hook("Stop", env.payload("Stop"))
    write_json(env.root / STATE_DIR / hooks.SWEEP_STAMP, {"next": time.time() - 1})
    env.hook("Stop", env.payload("Stop"))
    assert len(started) == 2


def test_the_interval_is_the_configured_one(env: Hooks, started: list[list[str]]) -> None:
    env.config("[sweep]\nevery_minutes = 2\n")
    before = time.time()
    env.hook("Stop", env.payload("Stop"))
    assert before + 2 * SECONDS_PER_MINUTE <= env.next_sweep() <= time.time() + 2 * SECONDS_PER_MINUTE


def test_a_stop_with_no_transcript_starts_nothing(env: Hooks, started: list[list[str]]) -> None:
    payload = env.payload("Stop")
    del payload["transcript_path"]
    env.hook("Stop", payload)
    assert started == [] and not (env.root / STATE_DIR / hooks.SWEEP_STAMP).exists()


def test_a_stop_that_finds_the_sweep_not_due_imports_neither_the_store_nor_the_config(env: Hooks) -> None:
    write_json(env.root / STATE_DIR / hooks.SWEEP_STAMP, {"next": time.time() + 3600})
    probe = (
        "import io, json, sys; from bog import hooks; "
        f"sys.stdin = io.StringIO({json.dumps(json.dumps(env.payload('Stop')))}); "
        f"hooks.main(['Stop', '--root', {str(env.root)!r}]); "
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('bog') or m in ('sqlite3', 'yaml'))))"
    )
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    loaded = set(json.loads(run.stdout))
    assert not loaded & {"bog.store.store", "bog.store.index", "bog.config", "bog.sweep", "sqlite3", "yaml"}


def test_stop_starts_a_detached_sweep_that_summarizes_a_quiet_session(
    env: Hooks, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bog.transcripts import parse_time
    from tests.test_transcripts import ts

    # Live capture would go on to extract the session after the summary.
    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\n\n[extract]\nlive = false\n")
    conversation(env.project).write(env.transcripts / "-w-boat-ops" / "s-quiet.jsonl")
    claude_stub.queue(FIRST)
    started = time.monotonic()
    env.hook("Stop", env.payload("Stop"))
    assert time.monotonic() - started < WAIT_S / 4, "the hook does not wait for the sweep"

    def summarized() -> bool:
        if not (env.root / "memories" / "summary").exists():
            return False
        with Store(env.root) as store:
            return len(store.memories(kind="summary")) == 1

    wait_for(summarized, "the sweep's summary")
    with Store(env.root) as store:
        [memory] = store.memories(kind="summary")
    assert memory.source["session"] == "s-quiet" and memory.created == parse_time(ts(40))
    assert os.path.getsize(env.root / "log" / hooks.SWEEP_WORKER_LOG) == 0, "the sweep wrote no errors"
