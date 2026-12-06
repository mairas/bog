from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from bog import spawn

WAIT_S = 10.0
POLL_S = 0.02

# Records what the child sees, starts a grandchild in its process group, and
# sleeps until killed.
CHILD = r"""
import json, os, subprocess, sys, time
out = sys.argv[1]
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
record = {"pid": os.getpid(), "sid": os.getsid(0), "pgid": os.getpgid(0), "cwd": os.getcwd(),
          "stdin": sys.stdin.read(), "grandchild": grandchild.pid, "marker": os.environ.get("BOG_TEST_MARKER")}
open(out + ".tmp", "w").write(json.dumps(record))
os.replace(out + ".tmp", out)
sys.stderr.write("child stderr\n")
sys.stderr.flush()
time.sleep(60)
"""


def wait_for(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(POLL_S)


def gone(pid: int) -> bool:
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            return True
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def start_child(work: Path, tag: str, name: str = "child.json") -> tuple[int, dict[str, object]]:
    out = work / name
    cwd = work / "cwd"
    cwd.mkdir(exist_ok=True)
    pid = spawn.start(work / "session", [sys.executable, "-c", CHILD, str(out)], cwd, work / "worker.log", tag)
    wait_for(out.exists, "the child's record")
    record: dict[str, object] = json.loads(out.read_text())
    return pid, record


def kill_all(record: dict[str, object]) -> None:
    for key in ("pid", "grandchild"):
        pid = record[key]
        assert isinstance(pid, int)
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def test_a_spawned_worker_runs_detached_in_a_session_of_its_own(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOG_TEST_MARKER", "inherited")
    started = time.monotonic()
    pid, record = start_child(work, "p1")
    try:
        assert record["pid"] == pid
        assert record["sid"] == pid and record["pgid"] == pid, "a session and process group of its own"
        assert record["cwd"] == str((work / "cwd").resolve())
        assert record["stdin"] == "", "no stdin of the hook's"
        assert record["marker"] == "inherited"
        wait_for(lambda: "child stderr" in (work / "worker.log").read_text(), "stderr in the log")
        assert spawn.registered(work / "session", pid)
    finally:
        kill_all(record)
    assert time.monotonic() - started < WAIT_S


def test_the_log_is_appended_to_and_private(work: Path) -> None:
    (work / "worker.log").write_text("earlier\n")
    _, record = start_child(work, "p1")
    try:
        wait_for(lambda: "child stderr" in (work / "worker.log").read_text(), "stderr in the log")
        assert (work / "worker.log").read_text().startswith("earlier\n")
    finally:
        kill_all(record)


def test_cancel_kills_another_prompts_worker_and_its_children(work: Path) -> None:
    old_pid, old = start_child(work, "p1", "old.json")
    new_pid, new = start_child(work, "p2", "new.json")
    try:
        assert spawn.cancel(work / "session", keep="p2") == [old_pid]
        grandchild = old["grandchild"]
        assert isinstance(grandchild, int)
        wait_for(lambda: gone(old_pid) and gone(grandchild), "the old worker's group to die")
        assert not spawn.registered(work / "session", old_pid)
        assert spawn.registered(work / "session", new_pid)
        assert not gone(new_pid)
    finally:
        kill_all(old)
        kill_all(new)


def test_a_stale_registration_is_dropped_without_a_signal(work: Path) -> None:
    pid, record = start_child(work, "p1")
    try:
        entry = work / "session" / spawn.WORKERS_DIR / str(pid)
        old = time.time() - spawn.WORKER_MAX_AGE_S - 1
        os.utime(entry, (old, old))
        assert spawn.cancel(work / "session", keep="p2") == []
        assert not entry.exists()
        assert not gone(pid), "an old registration may name a reused pid, so it is not signalled"
    finally:
        kill_all(record)


def test_cancel_with_nothing_registered_or_a_dead_worker_is_quiet(work: Path) -> None:
    assert spawn.cancel(work / "session", keep="p1") == []
    workers = work / "session" / spawn.WORKERS_DIR
    workers.mkdir(parents=True)
    (workers / "999999").write_text("p0")
    (workers / "not-a-pid").write_text("p0")
    assert spawn.cancel(work / "session", keep="p1") == []
    assert list(workers.iterdir()) == []


def test_a_worker_unregisters_itself(work: Path) -> None:
    pid, record = start_child(work, "p1")
    try:
        spawn.unregister(work / "session", pid)
        assert not spawn.registered(work / "session", pid)
    finally:
        kill_all(record)
