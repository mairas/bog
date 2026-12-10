"""Retention: pruning closed sessions' state, over synthetic state and
instance directories and a stubbed process table; never the user's
`~/.bog` or `~/.claude`."""

from __future__ import annotations

import os
from collections.abc import Collection
from datetime import timedelta
from pathlib import Path

import pytest

from bog import extract, hooks, ledger, retention, running
from bog.state import SPAN_FILE, STATE_DIR, claim, load_span, session_dir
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


def prune(root: Path, instances: Path, starts: running.Starts | None = None) -> int | None:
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

    assert prune(root, instances, unreadable) is None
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
