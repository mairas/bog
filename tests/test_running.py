"""Running Claude Code instances, from a synthetic sessions directory and a
stubbed process table; never the user's `~/.claude/sessions`."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bog import running

SESSION_A = "aaaaaaaa-0000-4000-8000-000000000001"
SESSION_B = "bbbbbbbb-0000-4000-8000-000000000002"
STARTED = "Wed Dec  9 17:36:20 2026"
OTHER_START = "Wed Dec  9 18:02:11 2026"


class Processes:
    """The process table: each live pid's start time as `ps` prints it."""

    def __init__(self, table: dict[int, str]) -> None:
        self.table = table
        self.asked: list[set[int]] = []

    def __call__(self, pids: Collection[int]) -> dict[int, str]:
        self.asked.append(set(pids))
        return {pid: self.table[pid] for pid in pids if pid in self.table}


@pytest.fixture
def sessions(work: Path) -> Path:
    path = work / "sessions"
    path.mkdir()
    return path


def instance(
    sessions: Path, number: int, session: object = SESSION_A, status: object = "idle", **fields: object
) -> Path:
    """The file of the instance with pid `number`; `fields` replace or, as None, drop its own."""
    data: dict[str, object] = {
        "pid": number,
        "sessionId": session,
        "cwd": "/work/alpha",
        "entrypoint": "cli",
        "procStart": STARTED,
        "status": status,
        "kind": "interactive",
    }
    data.update(fields)
    path = sessions / f"{number}.json"
    path.write_text(json.dumps({k: v for k, v in data.items() if v is not None}))
    return path


@pytest.mark.parametrize("status", ["idle", "busy"])
def test_a_live_instance_names_its_session_and_status(sessions: Path, status: str) -> None:
    instance(sessions, 101, status=status)
    assert running.running(sessions, Processes({101: STARTED})) == {SESSION_A: status}


@pytest.mark.parametrize("entrypoint", ["cli", "claude-desktop", "some-future-client"])
def test_every_interactive_entrypoint_counts(sessions: Path, entrypoint: str) -> None:
    instance(sessions, 101, entrypoint=entrypoint)
    assert running.running(sessions, Processes({101: STARTED})) == {SESSION_A: "idle"}


def test_a_status_it_does_not_know_is_open_and_idle(sessions: Path) -> None:
    instance(sessions, 101, status="waiting")
    assert running.running(sessions, Processes({101: STARTED})) == {SESSION_A: "idle"}


def test_a_dead_process_is_not_running(sessions: Path) -> None:
    instance(sessions, 101)
    assert running.running(sessions, Processes({})) == {}


def test_a_reused_pid_is_not_running(sessions: Path) -> None:
    instance(sessions, 101)
    assert running.running(sessions, Processes({101: OTHER_START})) == {}


def test_start_times_match_whatever_their_spacing(sessions: Path) -> None:
    instance(sessions, 101)
    assert running.running(sessions, Processes({101: "Wed Dec 9 17:36:20  2026"})) == {SESSION_A: "idle"}


@pytest.mark.parametrize("entrypoint", ["sdk-cli", "sdk-py", "mcp", "", None])
def test_a_run_no_person_started_is_ignored(sessions: Path, entrypoint: str | None) -> None:
    instance(sessions, 101, entrypoint=entrypoint)
    assert running.running(sessions, Processes({101: STARTED})) == {}


@pytest.mark.parametrize(
    "fields",
    [
        {"sessionId": None},
        {"sessionId": ""},
        {"sessionId": 7},
        {"pid": None},
        {"pid": "101"},
        {"pid": True},
        {"pid": -1},
        {"procStart": None},
        {"procStart": 1765301780},
        {"status": None},
        {"status": 1},
    ],
)
def test_a_file_missing_a_field_is_not_running(sessions: Path, fields: dict[str, object]) -> None:
    instance(sessions, 101, **fields)
    assert running.running(sessions, Processes({101: STARTED})) == {}


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"\xff\xfe", b""])
def test_an_unreadable_file_is_skipped_and_the_rest_still_count(sessions: Path, content: bytes) -> None:
    (sessions / "100.json").write_bytes(content)
    instance(sessions, 101)
    assert running.running(sessions, Processes({100: STARTED, 101: STARTED})) == {SESSION_A: "idle"}


def test_a_file_it_cannot_open_is_skipped(sessions: Path) -> None:
    (sessions / "100.json").mkdir()
    instance(sessions, 101)
    assert running.running(sessions, Processes({101: STARTED})) == {SESSION_A: "idle"}


def test_files_other_than_json_are_not_read(sessions: Path) -> None:
    instance(sessions, 101).rename(sessions / "101.json.tmp")
    processes = Processes({101: STARTED})
    assert running.running(sessions, processes) == {}
    assert processes.asked == []


def test_a_missing_directory_is_nothing_running(work: Path) -> None:
    processes = Processes({})
    assert running.running(work / "absent", processes) == {}
    assert processes.asked == []


def test_busy_wins_when_two_instances_name_one_session(sessions: Path) -> None:
    instance(sessions, 101, status="idle")
    instance(sessions, 102, status="busy")
    instance(sessions, 103, status="idle")
    assert running.running(sessions, Processes({101: STARTED, 102: STARTED, 103: STARTED})) == {SESSION_A: "busy"}


def test_the_process_table_is_asked_once_for_every_pid(sessions: Path) -> None:
    instance(sessions, 101)
    instance(sessions, 102, session=SESSION_B, status="busy")
    processes = Processes({101: STARTED, 102: STARTED})
    assert running.running(sessions, processes) == {SESSION_A: "idle", SESSION_B: "busy"}
    assert processes.asked == [{101, 102}]


# --- the real process table ----------------------------------------------------------------


def test_process_starts_knows_this_process_and_not_a_dead_one() -> None:
    dead = subprocess.Popen(["true"])
    dead.wait()
    starts = running.process_starts([os.getpid(), dead.pid])
    assert list(starts) == [os.getpid()]
    assert len(starts[os.getpid()].split()) == 5


def test_process_starts_are_in_utc_as_claude_code_writes_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "EET-2")
    child = subprocess.Popen(["sleep", "5"])
    try:
        started = running.process_starts([child.pid])[child.pid]
    finally:
        child.kill()
        child.wait()
    at = datetime.strptime(" ".join(started.split()), "%a %b %d %H:%M:%S %Y").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - at).total_seconds()) < 5


def test_process_starts_of_nothing_runs_nothing() -> None:
    assert running.process_starts([]) == {}


def test_process_starts_without_ps_is_nothing(monkeypatch: pytest.MonkeyPatch, work: Path) -> None:
    monkeypatch.setenv("PATH", str(work))
    assert running.process_starts([os.getpid()]) == {}


def test_process_starts_when_ps_hangs_is_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("ps", running.PS_TIMEOUT_S)

    monkeypatch.setattr(subprocess, "run", hang)
    assert running.process_starts([os.getpid()]) == {}


def test_checked_starts_without_ps_raise(monkeypatch: pytest.MonkeyPatch, work: Path) -> None:
    monkeypatch.setenv("PATH", str(work))
    with pytest.raises(running.ProcessTableUnreadable):
        running.checked_process_starts([os.getpid()])


def test_checked_starts_when_ps_hangs_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("ps", running.PS_TIMEOUT_S)

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(running.ProcessTableUnreadable):
        running.checked_process_starts([os.getpid()])


def test_checked_starts_of_a_dead_process_are_nothing_not_a_failure() -> None:
    dead = subprocess.Popen(["true"])
    dead.wait()
    assert running.checked_process_starts([dead.pid]) == {}


def test_a_process_table_that_cannot_be_read_reaches_the_caller(sessions: Path) -> None:
    instance(sessions, 101)

    def unreadable(pids: Collection[int]) -> dict[int, str]:
        raise running.ProcessTableUnreadable("ps timed out")

    with pytest.raises(running.ProcessTableUnreadable):
        running.running(sessions, unreadable)
