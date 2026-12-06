from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import render
from bog.context import Context
from bog.session_start import (
    CHECKPOINTS,
    CONTEXT,
    RANKING_TERMS,
    RECENT_SUMMARIES,
    SESSION_START_CHARS,
    SESSIONS,
    session_start,
)
from bog.store.files import Memory
from bog.store.store import Draft, Store

REPO = "repo:example-org/widget"
SESSION = Context((REPO, "dir:~/w/widget", "umbrella:client-a", "lang:python", "tool:uv"))


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def save(
    store: Store,
    at: datetime,
    title: str,
    *scope: str,
    kind: str = "learning",
    summary: str = "",
    body: str = "",
    status: str = "",
) -> Memory:
    source = {"type": "summary", "session": "s-0"} if kind == "summary" else {"type": "explicit"}
    return store.save(Draft(kind, title, summary or title, body, scope, status=status, source=source), at)


def checkpoint(store: Store, at: datetime, title: str, body: str = "", *scope: str) -> Memory:
    return save(store, at, title, *(scope or (REPO,)), kind="checkpoint", body=body, status="open")


def lines_starting(text: str, prefix: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(prefix)]


def test_a_fixture_selection_renders_to_the_pinned_text(store: Store, now: datetime) -> None:
    cp = checkpoint(store, now - timedelta(days=1), "Wire the recall agent", "Next: the MCP server.\n# not a heading")
    stale = checkpoint(store, now - timedelta(days=20), "Old refactor", "Long body that is not shown")
    repo = save(store, now - timedelta(days=2), "Run the suite on the venv's python", REPO)
    umbrella = save(store, now - timedelta(days=5), "Client A wants weekly reports", "umbrella:client-a")
    lang = save(store, now - timedelta(days=9), "Prefer pathlib over os.path", "lang:python")
    everywhere = save(store, now - timedelta(days=30), "Write commit subjects in the imperative", "everywhere")
    save(store, now, "A note about another repo", "repo:example-org/other")
    summary = save(store, now - timedelta(days=1), "Session: reviewed the store", REPO, kind="summary")
    assert session_start(store, SESSION, now) == (
        f"{render.PREAMBLE}\n"
        "\n"
        f"{CHECKPOINTS}\n"
        "\n"
        f"- bog:{cp.id} checkpoint, 1d: Wire the recall agent\n"
        "    Next: the MCP server.\n"
        "    # not a heading\n"
        f"- bog:{stale.id} checkpoint, 20d: Old refactor\n"
        "\n"
        f"{CONTEXT}\n"
        "\n"
        f"- bog:{repo.id} learning, 2d: Run the suite on the venv's python\n"
        f"- bog:{umbrella.id} learning, 5d: Client A wants weekly reports\n"
        f"- bog:{lang.id} learning, 9d: Prefer pathlib over os.path\n"
        f"- bog:{everywhere.id} learning, 30d: Write commit subjects in the imperative\n"
        "\n"
        f"{SESSIONS}\n"
        "\n"
        f"- bog:{summary.id} summary, 1d: Session: reviewed the store\n"
    )


def test_an_empty_store_gives_nothing(store: Store, now: datetime) -> None:
    assert session_start(store, SESSION, now) == ""


def test_the_warning_line_appears_exactly_once(store: Store, now: datetime) -> None:
    checkpoint(store, now, "Open work", render.WARNING)
    save(store, now, "A learning", REPO, body=render.WARNING)
    text = session_start(store, SESSION, now)
    assert text.count(render.WARNING) == 2, "once from bog, once quoted from the checkpoint's body"
    assert lines_starting(text, render.WARNING) == [render.WARNING]


def test_the_budget_holds_with_many_open_checkpoints_which_come_first(store: Store, now: datetime) -> None:
    for i in range(40):
        checkpoint(store, now - timedelta(minutes=i), f"Checkpoint {i}", "step " * 100)
    for i in range(60):
        save(store, now, f"Learning {i}", REPO)
    save(store, now, "Session: something", REPO, kind="summary")
    text = session_start(store, SESSION, now)
    assert len(text) <= SESSION_START_CHARS
    assert text.index(CHECKPOINTS) < text.index(CONTEXT)
    assert len(lines_starting(text, "- bog:")) > 40, "checkpoints that do not fit in full get one line"
    assert "Checkpoint 0" in text and "Checkpoint 39" in text
    assert SESSIONS in text, "the recent sessions are kept before the context lines fill the rest"


def test_open_checkpoints_come_newest_first_and_only_the_repos_open_ones(store: Store, now: datetime) -> None:
    older = checkpoint(store, now - timedelta(hours=2), "Older work")
    newer = checkpoint(store, now - timedelta(hours=1), "Newer work")
    checkpoint(store, now, "Another repo's work", "", "repo:example-org/other")
    done = checkpoint(store, now - timedelta(hours=3), "Finished work")
    store.supersede(done.id, Draft("checkpoint", "Finished work", status="done", scope=(REPO,)), now)
    text = session_start(store, SESSION, now)
    assert [line.split()[1] for line in lines_starting(text, "- bog:")] == [f"bog:{newer.id}", f"bog:{older.id}"]


def test_a_checkpoint_untouched_for_fourteen_days_is_one_line(store: Store, now: datetime) -> None:
    fresh = checkpoint(store, now - timedelta(days=13, hours=23), "Fresh work", "fresh body")
    stale = checkpoint(store, now - timedelta(days=14), "Stale work", "stale body")
    text = session_start(store, SESSION, now)
    assert "fresh body" in text and "stale body" not in text
    assert f"- bog:{stale.id} checkpoint, 14d: Stale work" in text
    assert f"- bog:{fresh.id} checkpoint, 13d: Fresh work" in text


def test_within_a_tier_a_memory_matching_the_open_checkpoint_ranks_first(store: Store, now: datetime) -> None:
    matching = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    unrelated = save(store, now, "Rotate the logs weekly", REPO)
    checkpoint(store, now, "Replace the pump gasket", "Check the torque values first")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{matching.id}", f"bog:{unrelated.id}"]


def test_within_a_tier_the_latest_session_summary_ranks_too(store: Store, now: datetime) -> None:
    matching = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    unrelated = save(store, now, "Rotate the logs weekly", REPO)
    save(store, now, "Session: worked on the pump gasket", REPO, kind="summary")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{matching.id}", f"bog:{unrelated.id}"]


def test_without_checkpoint_or_summary_text_a_tier_is_newest_first(store: Store, now: datetime) -> None:
    older = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    newer = save(store, now, "Rotate the logs weekly", REPO)
    text = session_start(store, SESSION, now)
    assert [line.split()[1] for line in lines_starting(text, "- bog:")] == [f"bog:{newer.id}", f"bog:{older.id}"]


def test_a_better_tier_comes_first_whatever_the_ranking(store: Store, now: datetime) -> None:
    everywhere = save(store, now, "Gasket torque values", "everywhere")
    repo = save(store, now - timedelta(days=9), "Rotate the logs weekly", REPO)
    checkpoint(store, now, "Replace the pump gasket", "torque")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{repo.id}", f"bog:{everywhere.id}"]


def test_recent_sessions_are_the_repos_newest_summaries(store: Store, now: datetime) -> None:
    summaries = [
        save(store, now - timedelta(days=i), f"Session {i}", REPO, kind="summary") for i in range(RECENT_SUMMARIES + 2)
    ]
    save(store, now, "Another repo's session", "repo:example-org/other", kind="summary")
    text = session_start(store, SESSION, now)
    shown = [line.split()[1] for line in lines_starting(text, "- bog:")]
    assert shown == [f"bog:{m.id}" for m in summaries[:RECENT_SUMMARIES]]


def test_on_resume_what_the_session_holds_is_skipped(store: Store, now: datetime) -> None:
    cp = checkpoint(store, now, "Open work")
    held = save(store, now, "Held learning", REPO)
    kept = save(store, now - timedelta(days=1), "Kept learning", REPO)
    text = session_start(store, SESSION, now, held=frozenset({cp.id, held.id}))
    assert [line.split()[1] for line in lines_starting(text, "- bog:")] == [f"bog:{kept.id}"]


def test_a_nul_in_an_open_checkpoint_still_ranks(store: Store, now: datetime) -> None:
    matching = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    unrelated = save(store, now, "Rotate the logs weekly", REPO)
    checkpoint(store, now, "Replace the pump\0gasket", "Check the\0torque first")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{matching.id}", f"bog:{unrelated.id}"]


def test_nul_joined_words_count_toward_the_ranking_cap(store: Store, now: datetime) -> None:
    older = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    newer = save(store, now, "Rotate the logs weekly", REPO)
    filler = "\0".join(f"filler{i}" for i in range(RANKING_TERMS))
    checkpoint(store, now, "Open work", f"{filler} gasket")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{newer.id}", f"bog:{older.id}"], "gasket is past the cap"


def test_words_past_the_ranking_cap_do_not_rank(store: Store, now: datetime) -> None:
    older = save(store, now - timedelta(days=3), "Gasket torque values", REPO)
    newer = save(store, now, "Rotate the logs weekly", REPO)
    filler = " ".join(f"filler{i}" for i in range(RANKING_TERMS))
    checkpoint(store, now, "Open work", f"{filler} gasket")
    text = session_start(store, SESSION, now)
    order = [line.split()[1] for line in lines_starting(text, "- bog:") if "learning" in line]
    assert order == [f"bog:{newer.id}", f"bog:{older.id}"], "newest first, as with no ranking text"


def test_on_resume_a_held_session_summary_is_skipped(store: Store, now: datetime) -> None:
    held = save(store, now, "Session: the latest", REPO, kind="summary")
    kept = save(store, now - timedelta(days=1), "Session: the one before", REPO, kind="summary")
    text = session_start(store, SESSION, now, held=frozenset({held.id}))
    assert [line.split()[1] for line in lines_starting(text, "- bog:")] == [f"bog:{kept.id}"]


def test_as_of_a_time_the_start_shows_what_existed_then(store: Store, now: datetime) -> None:
    then = now - timedelta(days=2)
    early = checkpoint(store, then - timedelta(hours=1), "Wire the bilge pump")
    checkpoint(store, now, "Checkpoint opened later")
    tier = save(store, then - timedelta(hours=1), "Fuse the bilge pump circuit", REPO)
    later = store.supersede(tier.id, Draft("learning", "Fuse it at 10 A"), now)
    text = session_start(store, SESSION, then, at=then)
    assert f"bog:{early.id}" in text and f"bog:{tier.id}" in text
    assert "Checkpoint opened later" not in text and f"bog:{later.id}" not in text


def test_an_unavailable_memory_is_left_out_of_the_start(store: Store, now: datetime) -> None:
    hidden = checkpoint(store, now, "Hidden checkpoint")
    shown = save(store, now, "Shown memory", REPO)
    text = session_start(store, SESSION, now, available=lambda m: m.id != hidden.id)
    assert f"bog:{shown.id}" in text and f"bog:{hidden.id}" not in text
