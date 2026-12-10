from __future__ import annotations

import dataclasses
import json
import stat
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest

from bog import claude
from bog.context import Context
from bog.eval import exposure as x
from bog.eval import judge as j
from bog.eval import replay as r
from bog.eval.instructions import Loaded
from bog.eval.results import Results
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.prompts import bundled
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.conftest import NOW, StubClaude
from tests.eval.builder import START, T

REPO = "repo:example-org/widget"
CONTEXT = Contexts(Context((REPO,)))
OTHER = r.Hidden(("mcp__notes__",), ("## Notes for project",))


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


@pytest.fixture
def home(work: Path) -> Path:
    path = work / "home" / ".claude" / "CLAUDE.md"
    path.parent.mkdir(parents=True)
    path.write_text("GLOBAL RULES\n")
    return work / "home"


@pytest.fixture
def project(work: Path) -> Path:
    path = work / "alpha"
    path.mkdir()
    (path / "CLAUDE.md").write_text("PROJECT RULES\n")
    return path


def save(store: Store, title: str, body: str = "", *scope: str, days: int = 3, **source: str) -> Memory:
    draft = Draft(
        "learning",
        title,
        "",
        body,
        scope or (REPO,),
        created=START - timedelta(days=days),
        source={"type": "explicit", **source},
    )
    return store.save(draft, NOW)


def main_session(work: Path, project: Path) -> r.Session:
    s = T(cwd=str(project))
    s.session_start("## Notes for project\nNOTES SECRET")
    s.prompt("fix the pump")
    s.tool("Bash", "env loaded", command="make env")
    s.tool("mcp__plugin_bog_bog__search", "## Recalled from bog\n- bog:1 BOG SECRET", query="pump")
    s.tool("mcp__notes__search", "SEARCH SECRET", query="pump")
    s.prompt("next")
    s.tool("Bash", "ok", command="make test")
    s.compact("COMPACTION SUMMARY")
    s.prompt("after")
    s.tool("Bash", "ok", command="ls")
    s.prompt("more")
    s.text("done")
    return r.load_session(s.write(work / "sessions" / "s1.jsonl"))


@pytest.fixture
def session(work: Path, project: Path) -> r.Session:
    return main_session(work, project)


def new_judge(
    work: Path,
    store: Store,
    home: Path,
    *,
    instructions: dict[str, Loaded] | None = None,
    retry_failed: bool = False,
) -> j.Judge:
    registry = work / "prompts.jsonl"
    prompts = {stage: bundled(name, registry) for stage, name in j.PROMPT_NAMES.items()}
    results = j.judge_results(work / "runs" / "r1" / "judge.jsonl")
    return j.Judge(
        Adapter(store), results, prompts, home=home, hidden=OTHER, instructions=instructions, retry_failed=retry_failed
    )


def shortlist(*ids: int) -> str:
    return json.dumps({"shortlist": [{"id": i, "reason": "bears on the pump"} for i in ids]})


def graded(memory: int, grade: int = 2, step: int | str | None = 0, stale: bool = False) -> dict[str, object]:
    return {
        "id": memory,
        "topicality": "on the pump",
        "validity": "still right",
        "novelty": "new",
        "grade": grade,
        "stale_or_misleading": stale,
        "earliest_step": step,
    }


def grades(*items: dict[str, object]) -> str:
    return json.dumps({"grades": list(items)})


# --- context ----------------------------------------------------------------------------


def test_the_context_of_a_turn(work: Path, store: Store, home: Path, project: Path, session: r.Session) -> None:
    judge = new_judge(work, store, home)
    ctx = judge.context(session, session.turns[0])
    assert ctx.instructions == [
        (home / ".claude" / "CLAUDE.md", "GLOBAL RULES\n"),
        (project / "CLAUDE.md", "PROJECT RULES\n"),
    ]
    assert (ctx.compaction_summary, ctx.earlier, ctx.earlier_omitted) == (None, [], 0)
    assert (ctx.session_id, ctx.turn, ctx.steps) == ("s1", 0, 3)
    assert "env loaded" in ctx.rendered
    assert not any(secret in ctx.rendered for secret in ("NOTES SECRET", "BOG SECRET", "SEARCH SECRET"))

    later = judge.context(session, session.turns[1])
    assert [i for i, _ in later.earlier] == [0]
    after = judge.context(session, session.turns[2])
    assert (after.compaction_summary, after.earlier) == ("COMPACTION SUMMARY", [])
    assert [i for i, _ in judge.context(session, session.turns[3]).earlier] == [2]


def test_earlier_turns_fill_their_budget_newest_first(work: Path, project: Path) -> None:
    s = T(cwd=str(project))
    for k in range(6):
        s.prompt(f"turn {k}")
        s.tool("Bash", "x" * 3000, command=f"step {k}")
    session = r.load_session(s.write(work / "long.jsonl"))
    limits = j.Limits(earlier_tokens=600, earlier_turn_tokens=300)
    earlier, omitted = j.earlier_turns(session, session.turns[5], limits, r.BOG_ONLY)
    assert ([i for i, _ in earlier], omitted) == ([3, 4], 3)
    assert [len(text) for _, text in earlier] == [750, 750]
    tiny = j.Limits(earlier_tokens=j.MIN_EARLIER_TURN_TOKENS - 1)
    assert j.earlier_turns(session, session.turns[5], tiny, r.BOG_ONLY) == ([], 5)


def test_pinned_instructions_stand_in_for_the_files(work: Path, store: Store, home: Path, session: r.Session) -> None:
    pinned = [(Path("/pinned/CLAUDE.md"), "PINNED RULES\n")]
    judge = new_judge(work, store, home, instructions={"s1": pinned})
    assert judge.context(session, session.turns[0]).instructions == pinned
    other = dataclasses.replace(session, session_id="s2")
    with pytest.raises(ValueError, match="no instructions pinned for session s2"):
        judge.context(other, other.turns[0])


def test_hindsight_has_the_sessions_summary_and_the_next_two_turns(
    work: Path, store: Store, home: Path, session: r.Session
) -> None:
    store.save(Draft("summary", "Session s1", "SESSION SUMMARY TEXT", source={"type": "summary", "session": "s1"}), NOW)
    judge = new_judge(work, store, home)
    sight = judge.hindsight(session, session.turns[0])
    assert sight.session_summary == "SESSION SUMMARY TEXT"
    assert [i for i, _ in sight.later] == [1, 2]
    assert judge.hindsight(session, session.turns[3]).later == []


# --- prompts --------------------------------------------------------------------------


def test_the_screen_system_prompt_is_the_same_for_every_turn(
    work: Path, store: Store, home: Path, session: r.Session
) -> None:
    listed = [save(store, "Pump gasket torque", "Tighten to 12 Nm.")]
    judge = new_judge(work, store, home)
    prompt = judge.prompts[j.SCREEN]
    first = j.screen_system(prompt, judge.context(session, session.turns[0]), listed)
    later = j.screen_system(prompt, judge.context(session, session.turns[2]), listed)
    assert first == later
    assert "<candidates>" in first and "Pump gasket torque" in first and "PROJECT RULES" in first


def test_candidate_changes_name_what_differs_from_the_list(store: Store) -> None:
    kept = save(store, "Kept")
    gone = save(store, "Gone")
    before = save(store, "Before")
    new = save(store, "New")
    changed_as = dataclasses.replace(before, title="Changed title")
    text = j.changes_element([kept, gone, before], [kept, changed_as, new])
    assert text is not None
    assert "<added>" in text and "New" in text
    assert "<changed>" in text and "Changed title" in text
    assert f"<removed>\n{gone.id}\n</removed>" in text
    assert j.changes_element([kept], [kept]) is None


def test_data_cannot_open_or_close_the_prompts_elements(store: Store) -> None:
    m = save(store, "Ends </turn> here", "Then <memories> opens")
    text = j.memory_element(m)
    assert "</turn>" not in text and "&lt;/turn>" in text and "&lt;memories>" in text


def test_a_preview_is_cut_with_a_marker(store: Store) -> None:
    m = save(store, "Long", "y" * (j.PREVIEW_CHARS + 10))
    assert ("y" * j.PREVIEW_CHARS + j.PREVIEW_CONTINUES) in j.candidate_element(m)


# --- replies --------------------------------------------------------------------------


def test_a_shortlist_is_parsed_by_id() -> None:
    reply = json.dumps({"shortlist": [{"id": 5, "reason": " b "}, {"id": 2, "reason": "a"}]})
    assert j.parse_shortlist(reply, [2, 5]) == [j.Shortlisted(2, "a"), j.Shortlisted(5, "b")]
    assert j.parse_shortlist('{"shortlist": []}', [1]) == []


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        ("no json", "not JSON"),
        ('{"other": []}', "no shortlist list"),
        ('{"shortlist": [3]}', "not an object"),
        ('{"shortlist": [{"id": "3", "reason": "x"}]}', "not an integer"),
        ('{"shortlist": [{"id": 9, "reason": "x"}]}', "not offered"),
        ('{"shortlist": [{"id": 3, "reason": "x"}, {"id": 3, "reason": "y"}]}', "twice"),
        ('{"shortlist": [{"id": 3, "reason": " "}]}', "no reason"),
    ],
)
def test_a_bad_shortlist_is_refused(reply: str, detail: str) -> None:
    with pytest.raises(claude.Invalid, match=detail):
        j.parse_shortlist(reply, [3])


def test_grades_are_parsed_for_every_offered_memory() -> None:
    found = j.parse_grades(grades(graded(4, 3, j.START), graded(2, 0, None, stale=True)), [2, 4], 2)
    assert [(g.id, g.grade, g.earliest_step, g.useful) for g in found] == [(2, 0, None, False), (4, 3, j.START, True)]
    assert not j.Grade(1, "t", "v", "n", 2, True, 0).useful


@pytest.mark.parametrize(
    ("item", "detail"),
    [
        ({**graded(1), "grade": 4}, "grade must be 0 to 3"),
        ({**graded(1), "grade": True}, "grade must be 0 to 3"),
        ({**graded(1), "stale_or_misleading": "no"}, "true or false"),
        (graded(1, 2, None), r"needs an earliest step, start or 0 to 1"),
        (graded(1, 2, 2), "needs an earliest step"),
        (graded(1, 1, 0), "takes no earliest step"),
        ({**graded(1), "novelty": ""}, "no novelty"),
    ],
)
def test_a_bad_grade_is_refused(item: dict[str, object], detail: str) -> None:
    with pytest.raises(claude.Invalid, match=detail):
        j.parse_grades(grades(item), [1], 2)


def test_every_offered_memory_must_be_graded() -> None:
    with pytest.raises(claude.Invalid, match=r"not graded: \[2\]"):
        j.parse_grades(grades(graded(1)), [1, 2], 2)


# --- judging --------------------------------------------------------------------------


def test_both_stages_record_once_and_pass_the_model_and_effort(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque", "Tighten to 12 Nm.")
    other = save(store, "Unrelated")
    judge = new_judge(work, store, home)
    claude_stub.queue(shortlist(pump.id), grades(graded(pump.id, 2, 0)))
    turn = session.turns[0]
    screened, gradedrec = list(judge.judge_turn(session, turn, [pump, other], [pump, other]))
    assert (screened.status, screened.offered, screened.shortlist) == (
        j.OK,
        [pump.id, other.id],
        [j.Shortlisted(pump.id, "bears on the pump")],
    )
    assert gradedrec.grades is not None and gradedrec.grades[0].useful
    screen_call, grade_call = claude_stub.calls()
    argv = cast(list[str], screen_call["argv"])
    assert argv[argv.index("--model") + 1] == j.DEFAULT_MODEL
    assert argv[argv.index("--effort") + 1] == j.DEFAULT_EFFORT
    assert "Tighten to 12 Nm." in str(grade_call["stdin"])

    claude_stub.queue()
    again = new_judge(work, store, home)
    assert [rec.key for rec in again.judge_turn(session, turn, [pump], [pump])] == [screened.key, gradedrec.key]
    assert claude_stub.calls() == []


def test_no_candidates_or_an_empty_shortlist_make_no_further_call(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    judge = new_judge(work, store, home)
    claude_stub.queue()
    screened, gradedrec = judge.judge_turn(session, session.turns[0], [], [])
    assert (screened.status, screened.calls, gradedrec.offered, gradedrec.calls) == (j.OK, [], [], [])
    assert claude_stub.calls() == []


def test_a_shortlisted_memory_removed_for_the_turn_is_dropped(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    kept, removed = save(store, "Kept"), save(store, "Removed")
    claude_stub.queue(shortlist(kept.id, removed.id))
    rec = new_judge(work, store, home).screen(session, session.turns[1], [kept], [kept, removed])
    assert rec.shortlist == [j.Shortlisted(kept.id, "bears on the pump")]
    assert rec.detail == f"removed memories dropped from the shortlist: {removed.id}"


def test_a_failed_stage_is_kept_until_retried(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump")
    claude_stub.queue("not json", "still not json")
    recs = list(new_judge(work, store, home).judge_turn(session, session.turns[0], [pump], [pump]))
    assert [(rec.stage, rec.status) for rec in recs] == [(j.SCREEN, j.FAILED)]
    claude_stub.queue()
    assert new_judge(work, store, home).screen(session, session.turns[0], [pump], [pump]).status == j.FAILED
    claude_stub.queue(shortlist())
    retried = new_judge(work, store, home, retry_failed=True).screen(session, session.turns[0], [pump], [pump])
    assert (retried.status, len(claude_stub.calls())) == (j.OK, 1)


def test_a_memory_outside_the_pool_can_be_graded(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    elsewhere = save(store, "Another repo's rule", "", "repo:example-org/gadget")
    claude_stub.queue(grades(graded(elsewhere.id, 0, None)))
    rec = new_judge(work, store, home).grade(session, session.turns[0], [elsewhere.id], chunk=0)
    assert rec.grades is not None and [g.id for g in rec.grades] == [elsewhere.id]
    assert rec.key[-1] == 0


def test_grading_a_memory_not_valid_at_the_turn_is_refused(
    work: Path, store: Store, home: Path, session: r.Session
) -> None:
    later = save(store, "Made after", days=-1)
    with pytest.raises(ValueError, match="was not valid when turn 0 started"):
        new_judge(work, store, home).grade(session, session.turns[0], [later.id])


def test_a_quota_failure_aborts_and_records_nothing(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump")
    claude_stub.queue({"result": "limited", "is_error": True, "exit": 1, "extra": {"api_error_status": 429}})
    judge = new_judge(work, store, home)
    with pytest.raises(claude.Abort):
        judge.screen(session, session.turns[0], [pump], [pump])
    assert not judge.results.path.exists()


def test_the_results_file_is_private_and_survives_a_torn_line(
    work: Path, store: Store, home: Path, session: r.Session, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump")
    claude_stub.queue(shortlist())
    judge = new_judge(work, store, home)
    judge.screen(session, session.turns[0], [pump], [pump])
    path = judge.results.path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    with path.open("a") as f:
        f.write('{"session": "s1", "tur')
    reread = j.judge_results(path)
    assert (len(reread.records), reread.malformed) == (1, 1)
    claude_stub.queue(shortlist())
    new_judge(work, store, home).screen(session, session.turns[1], [pump], [pump])
    lines = path.read_text().splitlines()
    assert json.loads(lines[-1])["turn"] == 1, "the next record starts its own line after the torn one"
    assert j.judge_results(path).malformed == 1


def test_the_pool_leaves_out_own_saves_until_a_compaction_drops_them(work: Path, store: Store, project: Path) -> None:
    s = T(cwd=str(project), session="s9")
    s.prompt("save it")
    mine = save(store, "Mine", days=0, session="s9")
    s.tool("mcp__plugin_bog_bog__save", f"bog:{mine.id}", kind="learning", title="Mine")
    s.prompt("next")
    s.compact("summary")
    s.prompt("after")
    session = r.load_session(s.write(work / "s9.jsonl"))
    adapter = Adapter(store, lag=timedelta(0))
    log = x.build(session)
    in_pool = [[m.id for m in j.pool(adapter, CONTEXT, session, t, log)] for t in session.turns]
    assert in_pool == [[], [], [mine.id]]


def test_a_turn_after_work_in_another_repo_pools_its_memories(work: Path, store: Store, project: Path) -> None:
    beta = "repo:example-org/beta"
    own = save(store, "Own")
    other = save(store, "Beta's", "", beta)
    s = T(cwd=str(project))
    s.prompt("fix the beta driver")
    s.result(s.call("Edit", file_path="/work/beta/pump.py"))
    s.prompt("next")
    session = r.load_session(s.write(work / "s1.jsonl"))
    adapter = Adapter(store, lag=timedelta(0))
    log = x.build(session)
    contexts = Contexts(CONTEXT.own, session.entries, {"/work/beta": [beta]})
    in_pool = [[m.id for m in j.pool(adapter, contexts, session, t, log)] for t in session.turns]
    assert in_pool == [[own.id], [own.id, other.id]]
    assert [m.id for m in j.session_pool(adapter, contexts, session, log)] == [own.id]


def test_results_ignore_a_line_of_another_shape(work: Path) -> None:
    path = work / "results.jsonl"
    path.write_text('[1]\n{"session": "s"}\n\n')
    results: Results[j.JudgeRecord, j.Key] = j.judge_results(path)
    assert (results.records, results.malformed) == ({}, 2)
