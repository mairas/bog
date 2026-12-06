from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import failures, inbox, ledger, recall_worker, spawn
from bog.hooks import REQUEST_FILE
from bog.spawn import WORKERS_DIR
from bog.state import LOG_DIR, session_dir, write_json
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.conftest import StubClaude
from tests.test_spawn import gone, wait_for

SESSION, PROMPT = "s-1", "p-1"
# A model call that runs this long is cancelled long before it ends.
HANG_S = 30
QUOTA_REPLY: dict[str, object] = {
    "result": "You've hit your limit. It resets 11pm (Europe/Helsinki).",
    "is_error": True,
    "exit": 1,
    "extra": {"api_error_status": 429},
}


@pytest.fixture
def root(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(work / "home"))
    return work / "bog"


def save(root: Path, now: datetime, title: str, summary: str) -> Memory:
    with Store(root) as store:
        return store.save(Draft("learning", title, summary, scope=("everywhere",)), now - timedelta(days=2))


def prompt_entry(text: str) -> dict[str, object]:
    return {"type": "user", "uuid": f"u-{text[:8]}", "message": {"role": "user", "content": text}}


def reply_entry(text: str) -> dict[str, object]:
    return {"type": "assistant", "uuid": f"a-{text[:8]}", "message": {"role": "assistant", "content": text}}


def setup_turn(root: Path, work: Path, prompt: str, *entries: dict[str, object], register: bool = True) -> Path:
    directory = session_dir(root, SESSION)
    transcript = work / "transcript.jsonl"
    transcript.write_text("".join(json.dumps(e) + "\n" for e in entries))
    cwd = work / "project"
    cwd.mkdir(exist_ok=True)
    request = {"prompt_id": PROMPT, "prompt": prompt, "cwd": str(cwd), "transcript_path": str(transcript)}
    write_json(directory / REQUEST_FILE, request)
    # These tests queue the queries call's replies only.
    (root / "config.toml").write_text("[recall]\npick = false\n")
    if register:
        (directory / WORKERS_DIR).mkdir(parents=True, exist_ok=True)
        (directory / WORKERS_DIR / str(os.getpid())).write_text(PROMPT)
    return directory


def items(directory: Path) -> list[inbox.Item]:
    return [i for i in (inbox.claim(p) for p in inbox.ready(directory)) if i is not None]


def test_a_worker_writes_what_it_found_to_the_inbox(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    gasket = save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    save(root, now, "Log rotation", "Rotate the logs weekly")
    directory = setup_turn(root, work, "how tight should the gasket be?")
    claude_stub.queue('{"queries": ["pump gasket torque"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    [item] = items(directory)
    assert item.prompt_id == PROMPT
    assert [i for i, _ in item.memories] == [gasket.id]
    assert item.memories[0][1].startswith(f"- bog:{gasket.id} learning, 2d: Torque the pump gasket")


def test_the_model_sees_the_prompt_and_the_turns_before_it(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    prompt = "yes, do that"
    setup_turn(
        root, work, prompt, prompt_entry("replace the pump gasket"), reply_entry("Shall I torque it?"),
        prompt_entry(prompt),
    )  # fmt: skip
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    [call] = claude_stub.calls()
    stdin = str(call["stdin"])
    assert "replace the pump gasket" in stdin and "Shall I torque it?" in stdin
    assert stdin.count(prompt) == 1, "the prompt itself is not also a recent turn"


def test_a_requery_sees_the_current_turn_so_far(root: Path, work: Path, now: datetime, claude_stub: StubClaude) -> None:
    prompt = "fix the build"
    setup_turn(root, work, prompt, prompt_entry(prompt), reply_entry("The linker cannot find libfoo."))
    claude_stub.queue('{"queries": ["libfoo linker"]}')
    recall_worker.run(root, SESSION, PROMPT, True, now)
    assert "The linker cannot find libfoo." in str(claude_stub.calls()[0]["stdin"])


def test_what_the_ledger_holds_is_not_written(root: Path, work: Path, now: datetime, claude_stub: StubClaude) -> None:
    gasket = save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    other = save(root, now, "Pump gasket supplier", "Order pump gaskets from the usual supplier")
    directory = setup_turn(root, work, "pump gasket")
    book = ledger.Ledger()
    book.deliver([gasket.id], 0)
    ledger.save(directory, book)
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    [item] = items(directory)
    assert [i for i, _ in item.memories] == [other.id]


def test_an_abort_writes_no_item_and_records_a_failure_and_a_pause(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    directory = setup_turn(root, work, "pump gasket")
    claude_stub.queue(QUOTA_REPLY)
    recall_worker.run(root, SESSION, PROMPT, False, now)
    assert items(directory) == []
    [failure] = failures.outstanding(root)
    assert (failure.job, failure.unit) == ("recall", "turn") and failure.detail.startswith("quota")
    assert failures.paused_until(root, now) is not None


def test_a_paused_worker_makes_no_call(root: Path, work: Path, now: datetime, claude_stub: StubClaude) -> None:
    save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    directory = setup_turn(root, work, "pump gasket")
    failures.pause(root, now, "quota")
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    assert claude_stub.calls() == [] and items(directory) == []


def test_a_failed_call_falls_back_and_is_recorded_and_a_clean_run_ends_it(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    gasket = save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    directory = setup_turn(root, work, "pump gasket torque")
    claude_stub.queue({"result": "bad request", "is_error": True, "exit": 1, "extra": {"api_error_status": 400}})
    recall_worker.run(root, SESSION, PROMPT, False, now)
    [item] = items(directory)
    assert [i for i, _ in item.memories] == [gasket.id], "the prompt itself is the query"
    assert [f.job for f in failures.outstanding(root)] == ["recall"]
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    assert failures.outstanding(root) == []


def test_a_cancelled_worker_writes_nothing(root: Path, work: Path, now: datetime, claude_stub: StubClaude) -> None:
    save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    directory = setup_turn(root, work, "pump gasket", register=False)
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, PROMPT, False, now)
    assert items(directory) == []


def test_a_worker_for_an_older_prompt_makes_no_call(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    directory = setup_turn(root, work, "pump gasket")
    claude_stub.queue('{"queries": ["pump gasket"]}')
    recall_worker.run(root, SESSION, "p-0", False, now)
    assert claude_stub.calls() == [] and items(directory) == []


def test_main_records_an_error_and_unregisters(root: Path, work: Path, claude_stub: StubClaude) -> None:
    directory = setup_turn(root, work, "pump gasket")
    (root / "config.toml").write_text("not = [valid")
    assert recall_worker.main(["--root", str(root), "--session", SESSION, "--prompt-id", PROMPT]) == 1
    [failure] = failures.outstanding(root)
    assert failure.detail.startswith("worker error: ConfigError")
    assert not (directory / WORKERS_DIR / str(os.getpid())).exists()


def test_mains_error_record_withholds_never_store_text(root: Path, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup_turn(root, work, "pump gasket")
    (root / "config.toml").write_text("never_store = ['(?i)harbour-ledger']\n")

    def broken(*args: object) -> None:
        raise RuntimeError("cannot read /data/Harbour-Ledger/notes.md")

    monkeypatch.setattr(recall_worker, "run", broken)
    assert recall_worker.main(["--root", str(root), "--session", SESSION, "--prompt-id", PROMPT]) == 1
    [failure] = failures.outstanding(root)
    assert failure.detail.startswith("worker error: RuntimeError")
    logged = (root / LOG_DIR / failures.FAILURE_LOG).read_text()
    assert "harbour-ledger" not in (failure.detail + logged).lower()


def test_a_cancelled_worker_leaves_no_temp_directory_or_staging_file(
    root: Path, work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    save(root, now, "Pump gasket torque", "Torque the pump gasket to 12 Nm")
    directory = setup_turn(root, work, "pump gasket", register=False)
    claude_stub.queue({"result": '{"queries": ["pump gasket"]}', "sleep": HANG_S})
    argv = [sys.executable, "-m", "bog.recall_worker", "--root", str(root), "--session", SESSION, "--prompt-id", PROMPT]
    pid = spawn.start(directory, argv, work, work / "worker.log", PROMPT)
    wait_for(lambda: claude_stub.calls() != [], "the worker's model call")
    assert claude_stub.tmp_entries() != [], "the call's private temp directory"
    assert spawn.cancel(directory, keep="p-2") == [pid]
    wait_for(lambda: gone(pid), "the cancelled worker to exit")
    assert claude_stub.tmp_entries() == []
    assert [p for p in directory.rglob(".*") if p.is_file()] == []


def test_an_item_interrupted_before_it_is_moved_in_leaves_no_staging_file(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = work / "session"
    real = os.replace

    def interrupted(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).parent.name == inbox.READY_DIR:
            raise SystemExit(1)
        real(src, dst)

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(SystemExit):
        inbox.put(directory, inbox.Item(PROMPT, 1.0, ((1, "- bog:1 learning, 2d: x"),)))
    assert [p for p in directory.rglob("*") if p.is_file()] == []


def test_main_refuses_an_unsafe_session_id(root: Path) -> None:
    assert recall_worker.main(["--root", str(root), "--session", "../x", "--prompt-id", PROMPT]) == 1
    assert not root.exists()


def test_recent_from_entries_drops_the_prompts_own_turn_unless_requerying() -> None:
    entries = [prompt_entry("first"), reply_entry("done"), prompt_entry("second"), reply_entry("working")]
    assert recall_worker.recent(entries, "second", requery=False) == ["## User\nfirst\n\n## Assistant\ndone"]
    assert len(recall_worker.recent(entries, "second", requery=True)) == 2
