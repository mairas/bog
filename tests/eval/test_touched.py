from __future__ import annotations

from pathlib import Path

import pytest

from bog import context
from bog.context import Context
from bog.eval import replay as r
from bog.eval.touched import Contexts
from tests.eval.builder import T

ALPHA, BETA = "repo:example-org/alpha", "repo:example-org/beta"
OWN = Context((ALPHA,))
KNOWN = {"/work/alpha": [ALPHA], "/work/beta": [BETA], "/work/beta/src": [BETA, "dir:beta-src"]}


def two_turns(work: Path) -> tuple[r.Session, int, int]:
    """Turn 0 edits a file in beta; turn 1 follows. Also the positions of
    the edit's call and of its result."""
    s = T()
    s.prompt("fix the pump driver")
    tid = s.call("Edit", file_path="/work/beta/src/pump.py")
    call = len(s.entries) - 1
    s.result(tid)
    result = len(s.entries) - 1
    s.prompt("how tight should the gasket be?")
    return r.load_session(s.write(work / "s1.jsonl")), call, result


def test_a_turn_after_a_call_in_another_repo_adds_its_scopes(work: Path) -> None:
    session, _, _ = two_turns(work)
    contexts = Contexts(OWN, session.entries, KNOWN)
    first, second = session.turns
    assert contexts.at(first.start) == OWN
    assert contexts.at(second.start) == Context((ALPHA, BETA, "dir:beta-src"))


def test_a_call_counts_from_its_result_on(work: Path) -> None:
    session, call, result = two_turns(work)
    contexts = Contexts(OWN, session.entries, KNOWN)
    assert contexts.at(call) == OWN
    assert contexts.at(result) == Context((ALPHA, BETA, "dir:beta-src"))


def test_a_skipped_tool_working_elsewhere_adds_nothing(work: Path) -> None:
    s = T()
    s.prompt("build beta")
    s.tool("Bash", "ok", command="cd /work/beta && make")
    s.prompt("and now?")
    session = r.load_session(s.write(work / "s1.jsonl"))
    later = session.turns[1].start
    assert Contexts(OWN, session.entries, KNOWN).at(later) == Context((ALPHA, BETA))
    assert Contexts(OWN, session.entries, KNOWN, skip=("Bash",)).at(later) == OWN


def test_without_a_map_every_position_has_the_sessions_own_context(work: Path) -> None:
    session, _, _ = two_turns(work)
    contexts = Contexts(OWN, session.entries)
    assert {contexts.at(k) for k in range(len(session.entries))} == {OWN}


def test_a_directory_the_map_lacks_adds_nothing_and_git_is_not_asked(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(at: Path, *args: str) -> str | None:
        raise AssertionError("git was asked")

    monkeypatch.setattr(context, "_git", refuse)
    session, _, _ = two_turns(work)
    contexts = Contexts(OWN, session.entries, {"/work/alpha": [ALPHA]})
    assert contexts.at(session.turns[1].start) == OWN


def test_a_directory_only_a_rewound_branch_worked_in_is_dropped(work: Path) -> None:
    s = T()
    s.prompt("fix the pump driver")
    tid = s.call("Edit", file_path="/work/beta/src/pump.py")
    s.result(tid)
    during = len(s.entries) - 1
    s.rewind(None)  # the next prompt replaces the first
    s.prompt("how tight should the gasket be?")
    session = r.load_session(s.write(work / "s1.jsonl"))
    contexts = Contexts(OWN, session.entries, KNOWN)
    assert BETA in contexts.at(during).scopes
    assert contexts.at(len(session.entries) - 1) == OWN


def test_the_own_context_keeps_its_order_and_git_state(work: Path) -> None:
    session, _, _ = two_turns(work)
    own = Context((BETA, ALPHA), git_unavailable=True)
    assert Contexts(own, session.entries, KNOWN).at(session.turns[1].start) == Context(
        (BETA, ALPHA, "dir:beta-src"), git_unavailable=True
    )
