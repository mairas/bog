"""Span state: when a span is due, the per-session claim, the watermark and the generation."""

from __future__ import annotations

import json
import stat
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import state

QUIET = timedelta(minutes=30)
MAX_AGE = timedelta(hours=4)
MAX_CHARS = 1000


def due(
    now: datetime,
    *,
    compacted: bool = False,
    chars: int = 10,
    first_ago: timedelta = timedelta(minutes=20),
    last_ago: timedelta = timedelta(minutes=5),
) -> str | None:
    return state.span_due(
        compacted=compacted,
        chars=chars,
        first=now - first_ago,
        last=now - last_ago,
        now=now,
        quiet=QUIET,
        max_chars=MAX_CHARS,
        max_age=MAX_AGE,
    )


def test_a_short_recent_span_of_an_active_session_is_not_due(now: datetime) -> None:
    assert due(now) is None


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"compacted": True}, state.COMPACTION),
        ({"chars": MAX_CHARS}, state.SIZE),
        ({"first_ago": MAX_AGE}, state.AGE),
        ({"first_ago": QUIET * 2, "last_ago": QUIET}, state.QUIET),
    ],
)
def test_a_span_is_due_for_each_rule(now: datetime, given: dict[str, object], reason: str) -> None:
    compacted, chars = given.get("compacted", False), given.get("chars", 10)
    first_ago, last_ago = given.get("first_ago", timedelta(minutes=20)), given.get("last_ago", timedelta(minutes=5))
    assert isinstance(compacted, bool) and isinstance(chars, int)
    assert isinstance(first_ago, timedelta) and isinstance(last_ago, timedelta)
    assert due(now, compacted=compacted, chars=chars, first_ago=first_ago, last_ago=last_ago) == reason


def test_a_session_without_a_span_state_starts_from_nothing(work: Path) -> None:
    assert state.load_span(work, "s1") == state.SpanState()


def test_the_span_state_round_trips_privately(work: Path) -> None:
    saved = state.SpanState(through="e9", attempts=2, failed_through="e12", parked=True, error="invalid reply")
    state.save_span(work, "s1", saved)
    assert state.load_span(work, "s1") == saved
    path = state.session_dir(work, "s1") / state.SPAN_FILE
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", '{"through": 3}', '{"attempts": "two"}', '{"parked": "yes"}', '{"error": 1}'],
)
def test_an_unusable_span_state_reads_as_none(work: Path, text: str) -> None:
    path = state.private_dir(state.session_dir(work, "s1")) / state.SPAN_FILE
    path.write_text(text)
    assert state.load_span(work, "s1") == state.SpanState()


def test_a_second_claim_on_a_session_is_refused_while_the_first_holds(work: Path) -> None:
    with state.claim(work, "s1") as first:
        assert first
        with state.claim(work, "s1") as second:
            assert not second
        with state.claim(work, "s2") as other:
            assert other
    with state.claim(work, "s1") as again:
        assert again


def test_the_generation_is_one_until_one_is_recorded(work: Path) -> None:
    assert state.generation(work) == 1
    path = state.private_dir(work / state.STATE_DIR) / state.GENERATION_FILE
    path.write_text(json.dumps({"generation": 3}))
    assert state.generation(work) == 3
    path.write_text(json.dumps({"generation": "3"}))
    assert state.generation(work) == 1


def test_no_rebuild_is_in_progress_until_one_starts(work: Path) -> None:
    assert state.rebuilding(work) is None


def test_starting_a_rebuild_raises_the_generation_and_marks_it(work: Path, now: datetime) -> None:
    state.write_json(work / state.STATE_DIR / state.GENERATION_FILE, {"generation": 2})
    assert state.start_rebuild(work, now) == state.Rebuild(3, now)
    assert state.generation(work) == 3
    assert state.rebuilding(work) == state.Rebuild(3, now)
    marker = work / state.STATE_DIR / state.REBUILD_FILE
    assert stat.S_IMODE(marker.stat().st_mode) == 0o600


def test_a_rebuild_stopped_after_its_mark_is_at_the_marked_generation(
    work: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = state.write_json
    written: list[Path] = []

    def stop_after_the_first(path: Path, value: object) -> None:
        if written:
            raise OSError("stopped")
        written.append(path)
        real(path, value)

    monkeypatch.setattr(state, "write_json", stop_after_the_first)
    with pytest.raises(OSError):
        state.start_rebuild(work, now)
    monkeypatch.setattr(state, "write_json", real)
    assert written == [work / state.STATE_DIR / state.REBUILD_FILE]
    assert state.rebuilding(work) == state.Rebuild(2, now) and state.generation(work) == 2
    state.finish_rebuild(work)
    assert state.rebuilding(work) is None and state.generation(work) == 2


def test_finishing_a_rebuild_removes_the_mark_and_keeps_the_generation(work: Path, now: datetime) -> None:
    state.start_rebuild(work, now)
    state.finish_rebuild(work)
    assert state.rebuilding(work) is None
    assert state.generation(work) == 2
    state.finish_rebuild(work)


def test_an_unreadable_mark_is_still_a_rebuild_at_the_recorded_generation(work: Path, now: datetime) -> None:
    state.start_rebuild(work, now)
    (work / state.STATE_DIR / state.REBUILD_FILE).write_text("{")
    assert state.rebuilding(work) == state.Rebuild(2, None)
