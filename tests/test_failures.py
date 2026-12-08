from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from bog import failures
from bog.cli import main
from bog.state import FAILURES_FILE, LOG_DIR, STATE_DIR

# Long enough for an unblocked call to finish, short enough that a blocked one fails the test quickly.
UNBLOCKED_S = 5.0


@pytest.fixture
def root(work: Path) -> Path:
    return work / "bog"


def test_a_recorded_failure_is_outstanding(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "quota: usage limit", now)
    [failure] = failures.outstanding(root)
    assert (failure.job, failure.unit, failure.detail, failure.count) == ("recall", "turn", "quota: usage limit", 1)
    assert failure.first == failure.last == now


def test_a_repeated_failure_counts_and_keeps_its_first_time(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "first", now)
    failures.record(root, "recall", "turn", "second", now + timedelta(minutes=5))
    [failure] = failures.outstanding(root)
    assert (failure.detail, failure.count, failure.first) == ("second", 2, now)
    assert failure.last == now + timedelta(minutes=5)


def test_success_of_the_same_job_and_unit_ends_it_and_no_other(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "quota", now)
    failures.record(root, "version", "plugin", "mismatch", now)
    failures.succeed(root, "recall", "turn")
    assert [(f.job, f.unit) for f in failures.outstanding(root)] == [("version", "plugin")]


def test_success_with_nothing_outstanding_writes_nothing(root: Path) -> None:
    failures.succeed(root, "recall", "turn")
    assert not (root / STATE_DIR).exists()


@contextmanager
def lock_held(root: Path) -> Generator[None]:
    """The failures lock, held as a worker holds it while it records."""
    fd = os.open(root / STATE_DIR / failures.FAILURES_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def returns_while_locked(root: Path, call: Callable[[], object]) -> bool:
    """Whether call returns while another process holds the failures lock; an exception in call is re-raised."""
    raised: list[BaseException] = []

    def target() -> None:
        try:
            call()
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=target, daemon=True)
    with lock_held(root):
        thread.start()
        thread.join(UNBLOCKED_S)
        returned = not thread.is_alive()
    thread.join(UNBLOCKED_S)
    if raised:
        raise raised[0]
    return returned


def file_identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_ino, info.st_mtime_ns


def test_success_with_none_outstanding_for_its_key_neither_locks_nor_writes(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "quota", now)
    failures.succeed(root, "recall", "turn")
    path = root / STATE_DIR / FAILURES_FILE
    before = file_identity(path)
    assert returns_while_locked(root, lambda: failures.succeed(root, "recall", "turn"))
    assert file_identity(path) == before


def test_success_with_another_key_outstanding_neither_locks_nor_writes(root: Path, now: datetime) -> None:
    failures.record(root, "version", "plugin", "mismatch", now)
    path = root / STATE_DIR / FAILURES_FILE
    before = file_identity(path)
    assert returns_while_locked(root, lambda: failures.succeed(root, "recall", "turn"))
    assert file_identity(path) == before
    assert [(f.job, f.unit) for f in failures.outstanding(root)] == [("version", "plugin")]


def test_success_with_its_key_outstanding_waits_for_the_lock(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "quota", now)
    assert not returns_while_locked(root, lambda: failures.succeed(root, "recall", "turn"))


def test_clear_ends_every_failure_and_says_how_many(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "a", now)
    failures.record(root, "version", "plugin", "b", now)
    assert failures.clear(root) == 2
    assert failures.outstanding(root) == []


def test_every_failure_is_appended_to_the_log(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "a", now)
    failures.record(root, "recall", "turn", "b", now)
    lines = (root / LOG_DIR / failures.FAILURE_LOG).read_text().splitlines()
    assert [json.loads(line)["detail"] for line in lines] == ["a", "b"]


def test_details_pass_through_the_write_path_filters(root: Path, now: datetime) -> None:
    token = "sk-ant-" + "api03-" + "A" * 40
    failures.record(root, "recall", "turn", f"failed with {token} for acme corp", now, (re.compile("acme corp"),))
    [failure] = failures.outstanding(root)
    assert token not in failure.detail and "acme corp" not in failure.detail
    assert "[withheld]" in failure.detail
    log = (root / LOG_DIR / failures.FAILURE_LOG).read_text()
    assert token not in log and "acme corp" not in log


def test_files_are_private(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "a", now)
    for path in (root / STATE_DIR, root / LOG_DIR):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    for path in (root / STATE_DIR / failures.FAILURES_FILE, root / LOG_DIR / failures.FAILURE_LOG):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_an_unreadable_failures_file_counts_as_none(root: Path, now: datetime) -> None:
    (root / STATE_DIR).mkdir(parents=True)
    (root / STATE_DIR / failures.FAILURES_FILE).write_text("not json")
    assert failures.outstanding(root) == []
    failures.record(root, "recall", "turn", "a", now)
    assert len(failures.outstanding(root)) == 1


def test_the_notice_names_the_count_and_the_latest(root: Path, now: datetime) -> None:
    failures.record(root, "recall", "turn", "quota: usage limit", now)
    failures.record(root, "version", "plugin", "plugin 0.2.0, bog 0.1.0", now + timedelta(minutes=1))
    text = failures.notice(failures.outstanding(root))
    assert text.startswith("bog: 2 failures outstanding")
    assert "version (plugin): plugin 0.2.0, bog 0.1.0" in text
    assert "bog failures clear" in text


def test_a_pause_without_a_reset_time_lasts_an_hour(root: Path, now: datetime) -> None:
    until = failures.pause(root, now, "auth: not logged in")
    assert until == now + failures.DEFAULT_PAUSE
    assert failures.paused_until(root, now) == until
    assert failures.paused_until(root, until) is None


def test_a_pause_lasts_until_the_reset_time_the_error_names(root: Path, now: datetime) -> None:
    helsinki = ZoneInfo("Europe/Helsinki")
    local = now.astimezone(helsinki)
    until = failures.pause(root, now, "quota: You've hit your limit. It resets 11pm (Europe/Helsinki).")
    assert until == local.replace(hour=23, minute=0, second=0, microsecond=0)


def test_a_reset_time_already_past_today_is_tomorrows(now: datetime) -> None:
    helsinki = ZoneInfo("Europe/Helsinki")
    local = now.astimezone(helsinki)
    found = failures.reset_time("It resets 9:30am (Europe/Helsinki)", now)
    assert found == (local + timedelta(days=1)).replace(hour=9, minute=30, second=0, microsecond=0)


def test_an_unknown_time_zone_or_a_wordless_error_gives_no_reset_time(now: datetime) -> None:
    assert failures.reset_time("It resets 9pm (Nowhere/Atlantis)", now) is None
    assert failures.reset_time("service unavailable", now) is None


def test_a_missing_or_unreadable_pause_is_no_pause(root: Path, now: datetime) -> None:
    assert failures.paused_until(root, now) is None
    (root / STATE_DIR).mkdir(parents=True)
    (root / STATE_DIR / failures.PAUSE_FILE).write_text("{")
    assert failures.paused_until(root, now) is None


def test_cli_lists_and_clears_failures(
    root: Path, now: datetime, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(root.parent))
    assert main(["--root", str(root), "failures"]) == 0
    assert capsys.readouterr().out == "no failures outstanding\n"
    failures.record(root, "recall", "turn", "quota: usage limit", now)
    assert main(["--root", str(root), "failures"]) == 0
    out = capsys.readouterr().out
    assert "recall\tturn\t1\t" in out and "quota: usage limit" in out
    assert main(["--root", str(root), "failures", "clear"]) == 0
    assert capsys.readouterr().out == "cleared 1 failure\n"
    assert failures.outstanding(root) == []
