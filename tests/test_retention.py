"""Retention: pruning closed sessions' state, over synthetic state and
instance directories and a stubbed process table; never the user's
`~/.bog` or `~/.claude`."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Collection
from datetime import timedelta
from pathlib import Path

import pytest

from bog import extract, hooks, ledger, retention, running
from bog.state import LOG_DIR, SPAN_FILE, STATE_DIR, append_json_line, claim, load_span, session_dir
from bog.store.store import Store
from tests.conftest import NOW, StubClaude
from tests.test_extract import SCOPE, SETTINGS, drafted, session, stdin, transcript
from tests.test_hooks_recall import no_sweep
from tests.test_running import STARTED, Processes, instance

SESSION_A = "aaaaaaaa-0000-4000-8000-000000000001"
SESSION_B = "bbbbbbbb-0000-4000-8000-000000000002"
KEEP = timedelta(hours=24)
SPAN_TEXT = '{"through": "e-12"}'


@pytest.fixture
def root(work: Path) -> Path:
    path = work / "bog"
    path.mkdir()
    return path


@pytest.fixture
def instances(work: Path) -> Path:
    path = work / "sessions"
    path.mkdir()
    return path


def make_session(root: Path, sid: str = SESSION_A, *, span: bool = True) -> Path:
    """A session's directory as the hooks and workers leave it."""
    directory = session_dir(root, sid)
    for name in ("ledger.json", "turn.json", "request.json", "scopes.json", "capture.json", "extract.lock"):
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text("{}")
    (directory / "notice").touch()
    for nested in ("inbox/p-1.json", "workers/4242", "agents/agent-1/ledger.json", "agents/agent-1/turn.json"):
        (directory / nested).parent.mkdir(parents=True, exist_ok=True)
        (directory / nested).write_text("{}")
    if span:
        (directory / SPAN_FILE).write_text(SPAN_TEXT)
    return directory


def age(path: Path, hours: float) -> None:
    """Every file and directory under the path, and the path, last modified `hours` before NOW."""
    at = (NOW - timedelta(hours=hours)).timestamp()
    for current, dirs, files in os.walk(path, topdown=False):
        for name in [*files, *dirs]:
            os.utime(Path(current) / name, (at, at), follow_symlinks=False)
    os.utime(path, (at, at))


def prune(root: Path, instances: Path, starts: running.Starts | None = None) -> int:
    return retention.prune_sessions(root, instances, NOW, KEEP, starts or Processes({}))


def contents(directory: Path) -> list[str]:
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*"))


# --- pruning sessions ---------------------------------------------------------


def test_a_closed_session_idle_past_the_window_keeps_only_its_span_state(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    assert prune(root, instances) == 1
    assert contents(directory) == [SPAN_FILE]
    assert (directory / SPAN_FILE).read_text() == SPAN_TEXT


def test_a_closed_session_without_span_state_is_removed(root: Path, instances: Path) -> None:
    directory = make_session(root, span=False)
    age(directory, 25)
    assert prune(root, instances) == 1
    assert not directory.exists()


def test_a_session_idle_less_than_the_window_is_untouched(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 23)
    before = contents(directory)
    assert prune(root, instances) == 0
    assert contents(directory) == before


def test_a_session_a_running_instance_has_open_is_untouched(root: Path, instances: Path) -> None:
    directory = make_session(root)
    make_session(root, SESSION_B)
    age(root / STATE_DIR, 25)
    instance(instances, 101, session=SESSION_A)
    before = contents(directory)
    assert prune(root, instances, Processes({101: STARTED})) == 1
    assert contents(directory) == before
    assert contents(session_dir(root, SESSION_B)) == [SPAN_FILE]


def test_an_instance_file_whose_process_is_gone_does_not_keep_its_session(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    instance(instances, 101, session=SESSION_A)
    assert prune(root, instances, Processes({})) == 1
    assert contents(directory) == [SPAN_FILE]


def test_when_the_process_check_fails_nothing_is_pruned(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    instance(instances, 101, session=SESSION_B)
    before = contents(directory)

    def unreadable(pids: Collection[int]) -> dict[int, str]:
        raise running.ProcessTableUnreadable("ps timed out")

    with pytest.raises(running.ProcessTableUnreadable):
        prune(root, instances, unreadable)
    assert contents(directory) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory without permission")
def test_when_the_instance_directory_cannot_be_read_nothing_is_pruned(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    before = contents(directory)
    instances.chmod(0)
    try:
        with pytest.raises(running.InstancesUnreadable):
            prune(root, instances)
    finally:
        instances.chmod(0o700)
    assert contents(directory) == before


def test_when_no_instance_file_has_a_shape_it_knows_nothing_is_pruned(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    before = contents(directory)
    (instances / "101.json").write_text(json.dumps({"process": 101, "session": SESSION_A, "state": "idle"}))
    (instances / "102.json").write_text("{not json")
    processes = Processes({101: STARTED})
    with pytest.raises(running.InstancesUnreadable):
        prune(root, instances, processes)
    assert contents(directory) == before
    assert processes.asked == []


@pytest.mark.parametrize("alive", [{}, {101: STARTED}], ids=["dead", "live"])
def test_when_any_instance_file_has_a_shape_it_does_not_know_nothing_is_pruned(
    root: Path, instances: Path, alive: dict[int, str]
) -> None:
    directory = make_session(root)
    age(directory, 25)
    before = contents(directory)
    instance(instances, 101, session=SESSION_B)
    (instances / "102.json").write_text(json.dumps({"process": 102, "session": SESSION_A, "state": "idle"}))
    with pytest.raises(running.InstancesUnreadable):
        prune(root, instances, Processes({**alive, 102: STARTED}))
    assert contents(directory) == before


def test_a_session_open_in_a_non_interactive_instance_is_untouched(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    instance(instances, 101, session=SESSION_A, entrypoint="sdk-py")
    before = contents(directory)
    assert prune(root, instances, Processes({101: STARTED})) == 0
    assert contents(directory) == before


def test_without_instance_files_the_process_table_is_not_asked(root: Path, work: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    processes = Processes({})
    assert prune(root, work / "absent", processes) == 1
    assert processes.asked == []


def test_with_nothing_old_enough_the_process_table_is_not_asked(root: Path, instances: Path) -> None:
    age(make_session(root), 1)
    instance(instances, 101)
    processes = Processes({101: STARTED})
    assert prune(root, instances, processes) == 0
    assert processes.asked == []


def test_a_session_whose_claim_is_held_is_untouched(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    before = contents(directory)
    with claim(root, SESSION_A) as held:
        assert held
        assert prune(root, instances) == 0
    assert contents(directory) == before


def test_a_recent_subagent_run_keeps_an_otherwise_old_session(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    age(directory / "agents" / "agent-1", 2)
    before = contents(directory)
    assert prune(root, instances) == 0
    assert contents(directory) == before


def test_a_session_already_pruned_is_left_alone(root: Path, instances: Path) -> None:
    directory = make_session(root)
    age(directory, 25)
    prune(root, instances)
    age(directory, 50)
    instance(instances, 101)
    processes = Processes({101: STARTED})
    assert prune(root, instances, processes) == 0
    assert contents(directory) == [SPAN_FILE]
    assert processes.asked == [], "nothing is left to prune, so nothing is checked"


def test_the_window_is_inclusive(root: Path, instances: Path) -> None:
    age(make_session(root), 24)
    assert prune(root, instances) == 1


def test_no_sessions_directory_is_nothing_to_prune(root: Path, instances: Path) -> None:
    assert prune(root, instances) == 0


def test_entries_that_are_not_session_directories_are_left_alone(root: Path, instances: Path) -> None:
    sessions = root / STATE_DIR / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "stray.json").write_text("{}")
    (sessions / "not a session").mkdir()
    age(sessions, 100)
    assert prune(root, instances) == 0
    assert sorted(p.name for p in sessions.iterdir()) == ["not a session", "stray.json"]


def test_a_symlink_in_a_session_is_removed_and_its_target_kept(root: Path, instances: Path, work: Path) -> None:
    outside = work / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("kept")
    directory = make_session(root)
    (directory / "link").symlink_to(outside, target_is_directory=True)
    age(directory, 25)
    assert prune(root, instances) == 1
    assert contents(directory) == [SPAN_FILE]
    assert (outside / "keep.txt").read_text() == "kept"


# --- a pruned session resumes -------------------------------------------------


def test_a_pruned_session_that_resumes_rebuilds_its_ledger_and_extracts_only_new_turns(
    root: Path, instances: Path, work: Path, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setattr(hooks, "start_sweep", no_sweep)
    s = session()
    s.tool("mcp__plugin_bog_bog__search", "- bog:7 learning, 2d: relay coils want a diode", query="relay")
    s.text("The note agrees.")
    sid = str(s.session)
    path = transcript(work, s, sid)

    # The span ends with no lessons: only the watermark says it was extracted.
    claude_stub.queue(drafted())
    with Store(root) as store:
        extract.extract(store, path, SCOPE, SETTINGS, lambda: NOW, force=True)
    through = load_span(root, sid).through
    assert through == s.entries[-1]["uuid"]
    directory = session_dir(root, sid)
    ledger.save(directory, ledger.Ledger(offset=path.stat().st_size, ids={7: 0}))
    age(directory, 25)
    assert prune(root, instances) == 1
    assert contents(directory) == [SPAN_FILE]

    payload: dict[str, object] = {
        "session_id": sid,
        "transcript_path": str(path),
        "cwd": str(work),
        "hook_event_name": "SessionStart",
        "source": "resume",
    }
    hooks.session_start(root, payload, None)
    assert 7 in ledger.load(directory).held()

    s.prompt("Back again: log the pump cycles")
    s.text("Logging them.")
    transcript(work, s, sid)
    claude_stub.queue(drafted())
    with Store(root) as store:
        extract.extract(store, path, SCOPE, SETTINGS, lambda: NOW, force=True)
    [call] = claude_stub.calls()
    assert "log the pump cycles" in stdin(call) and "bilge relay" not in stdin(call)


# --- trimming the JSON logs ---------------------------------------------------

YEAR = timedelta(days=365)
BLOCKED_S = 0.3


def at(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat()


def lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


def test_lines_older_than_the_window_go_and_the_rest_keep_their_order(work: Path) -> None:
    path = work / "injections.jsonl"
    kept = [
        json.dumps({"at": at(10), "n": 2}),
        "not json at all",
        json.dumps({"at": "yesterday", "n": 4}),
        json.dumps({"n": 5}),
        json.dumps([1, 2]),
        json.dumps({"at": "2026-03-09T12:00:00", "n": 7}),
        json.dumps({"at": at(364), "n": 8}),
    ]
    old = [json.dumps({"at": at(400), "n": 1}), json.dumps({"at": at(366), "n": 6})]
    path.write_text("\n".join([old[0], *kept[:4], old[1], *kept[4:]]) + "\n")
    assert retention.trim_json_log(path, NOW - YEAR) == 2
    assert lines(path) == kept
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_log_with_nothing_old_is_not_rewritten(work: Path) -> None:
    path = work / "sweep.jsonl"
    path.write_text(json.dumps({"at": at(1)}) + "\n")
    inode = path.stat().st_ino
    assert retention.trim_json_log(path, NOW - YEAR) == 0
    assert path.stat().st_ino == inode


def test_a_missing_json_log_is_not_an_error(work: Path) -> None:
    assert retention.trim_json_log(work / "absent" / "failures.jsonl", NOW - YEAR) == 0
    assert not (work / "absent").exists()


def test_an_append_that_waits_on_the_trim_lands_after_it(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = work / LOG_DIR / "injections.jsonl"
    append_json_line(path, {"at": at(400), "n": 1})
    append_json_line(path, {"at": at(1), "n": 2})
    replace = os.replace
    appender = threading.Thread(target=append_json_line, args=(path, {"at": at(0), "n": 3}))
    seen: list[list[str]] = []

    def replace_while_an_append_waits(src: str | Path, dst: str | Path) -> None:
        appender.start()
        time.sleep(BLOCKED_S)
        seen.append(lines(path))
        replace(src, dst)

    monkeypatch.setattr(retention.os, "replace", replace_while_an_append_waits)
    assert retention.trim_json_log(path, NOW - YEAR) == 1
    appender.join()
    assert [json.loads(line)["n"] for line in seen[0]] == [1, 2], "the append waited for the trim"
    assert [json.loads(line)["n"] for line in lines(path)] == [2, 3]


# --- cutting the text logs ----------------------------------------------------

LIMIT = retention.TEXT_LOG_BYTES


def test_a_text_log_over_the_limit_keeps_its_last_lines_within_it(work: Path) -> None:
    path = work / "worker.log"
    line = b"x" * 99 + b"\n"
    path.write_bytes(b"first partial line without end" + line * (LIMIT // len(line) + 50))
    assert retention.cut_text_log(path)
    data = path.read_bytes()
    assert len(data) <= LIMIT and len(data) > LIMIT - len(line)
    assert data.startswith(line) and data.endswith(b"\n") and len(data) % len(line) == 0


def test_a_cut_that_falls_on_a_line_boundary_keeps_the_whole_window(work: Path) -> None:
    path = work / "sweep.log"
    line = b"y" * 1023 + b"\n"
    path.write_bytes(b"z" * 10 + b"\n" + line * (LIMIT // len(line)))
    assert retention.cut_text_log(path)
    assert path.read_bytes() == line * (LIMIT // len(line))


def test_a_cut_keeps_the_file_a_running_worker_writes_to(work: Path) -> None:
    path = work / "extract.log"
    path.write_bytes(b"w" * 9 + b"\n" + b"v" * LIMIT + b"\n" + b"tail\n")
    with path.open("ab") as worker:
        assert retention.cut_text_log(path)
        worker.write(b"after\n")
    assert path.read_bytes() == b"tail\nafter\n", "a line longer than the window goes whole"


def test_a_text_log_within_the_limit_is_untouched(work: Path) -> None:
    path = work / "worker.log"
    path.write_bytes(b"a\n" * (LIMIT // 2))
    assert not retention.cut_text_log(path)
    assert path.read_bytes() == b"a\n" * (LIMIT // 2)


def test_a_missing_text_log_is_not_an_error(work: Path) -> None:
    assert not retention.cut_text_log(work / "absent.log")


# --- every log ----------------------------------------------------------------


def test_trim_logs_trims_each_json_log_and_cuts_each_text_log(root: Path) -> None:
    logs = root / LOG_DIR
    logs.mkdir()
    names = ("injections.jsonl", "sweep.jsonl", "failures.jsonl")
    for name in names:
        (logs / name).write_text(json.dumps({"at": at(400)}) + "\n" + json.dumps({"at": at(1)}) + "\n")
    for name in ("worker.log", "extract.log", "sweep.log"):
        (logs / name).write_bytes(b"old\n" + b"n" * LIMIT + b"\nnew\n")
    (logs / "other.jsonl").write_text(json.dumps({"at": at(400)}) + "\n")
    retention.trim_logs(root, NOW, YEAR)
    for name in names:
        assert lines(logs / name) == [json.dumps({"at": at(1)})]
    for name in ("worker.log", "extract.log", "sweep.log"):
        assert (logs / name).read_bytes() == b"new\n"
    assert lines(logs / "other.jsonl") == [json.dumps({"at": at(400)})], "only bog's own logs"


def test_trim_logs_without_a_log_directory_is_not_an_error(root: Path) -> None:
    retention.trim_logs(root, NOW, YEAR)
    assert not (root / LOG_DIR).exists()
