from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from bog.config import Recall
from bog.context import Context
from bog.eval import exposure as x
from bog.eval import injectors as inj
from bog.eval import judge as j
from bog.eval import replay as r
from bog.eval import report as rep
from bog.eval import stats
from bog.eval.run import Sampled
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.prompts import bundled
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.conftest import NOW, StubClaude
from tests.eval.builder import START, T

REPO = "repo:example-org/widget"
ELSEWHERE = "repo:example-org/gadget"
CONTEXT = Contexts(Context((REPO,)))
SYNC = Recall(mode="sync", cap=5, budget_tokens=500)


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def save(store: Store, title: str, scope: str = REPO, days: float = 3, **source: str) -> Memory:
    draft = Draft(
        "learning",
        title,
        title,
        "",
        (scope,),
        created=START - timedelta(days=days),
        source={"type": "explicit", **source},
    )
    return store.save(draft, NOW)


def three_batches(work: Path) -> r.Session:
    s = T(cwd=str(work))
    s.prompt("pump gasket leaking again")
    for k in range(3):
        s.tool("Bash", f"output {k}", command=f"step {k}")
    return r.load_session(s.write(work / "s1.jsonl"))


def new_judge(work: Path, adapter: Adapter) -> j.Judge:
    registry = work / "prompts.jsonl"
    prompts = {stage: bundled(name, registry) for stage, name in j.PROMPT_NAMES.items()}
    return j.Judge(adapter, j.judge_results(work / "run" / "judge.jsonl"), prompts, instructions={"s1": []})


def graded(memory: int, grade: int, step: int | str | None) -> dict[str, object]:
    return {
        "id": memory,
        "topicality": "t",
        "validity": "v",
        "novelty": "n",
        "grade": grade,
        "stale_or_misleading": False,
        "earliest_step": step,
    }


def grades(*items: dict[str, object]) -> str:
    return json.dumps({"grades": list(items)})


def sampled(session: r.Session) -> Sampled:
    return Sampled(session.session_id, str(session.path), 0, r.STRATUM_FIRST, 0.5)


def test_an_injected_memory_outside_the_pool_is_graded_and_enters_precision(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque")
    gadget = save(store, "Pump gasket on the gadget", ELSEWHERE)
    session = three_batches(work)
    turn = session.turns[0]
    adapter = Adapter(store)
    log = x.build(session)
    pool = j.pool(adapter, CONTEXT, session, turn, log)
    assert [m.id for m in pool] == [pump.id]
    judge = new_judge(work, adapter)
    claude_stub.queue(json.dumps({"shortlist": [{"id": pump.id, "reason": "r"}]}), grades(graded(pump.id, 2, 1)))
    list(judge.judge_turn(session, turn, pool, pool))
    claude_stub.queue()
    record = inj.Replay(
        adapter,
        CONTEXT,
        session,
        log,
        inj.Variant("sync", "haiku", SYNC, session_start=False),
        inj.Latency({}),
        inj.queries_results(work / "run" / "queries.jsonl"),
        1,
    ).turn(turn)
    assert sorted(record.deliveries[0].ids) == sorted([pump.id, gadget.id])
    done = rep.judged(judge, sampled(session), session, turn, log)
    assert done is not None
    records = {record.key: record}
    assert rep.variant_stats(adapter, [done], records).scored == 0, "not scored before the injected memory is graded"

    claude_stub.queue(grades(graded(gadget.id, 0, None)))
    (made,) = rep.grade_injected(judge, adapter, done, record)
    assert (made.chunk, made.offered) == (0, [gadget.id])
    done = rep.judged(judge, sampled(session), session, turn, log)
    assert done is not None and set(done.grades) == {pump.id, gadget.id} and done.main == {pump.id}
    figures = rep.variant_stats(adapter, [done], records)
    assert figures.scored == 1
    assert (figures.reach.value, figures.reach.events) == (1.0, 1)
    assert (figures.precision.value, figures.precision.units) == (0.5, 2)
    assert figures.in_time_by_arm == {inj.ARM_SYNC: 1}
    assert rep.grade_injected(judge, adapter, done, record) == []


def test_grades_two_runs_wrote_under_one_chunk_number_are_both_kept(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque")
    gadget = save(store, "Pump gasket on the gadget", ELSEWHERE)
    seal = save(store, "Pump seal on the gadget", ELSEWHERE)
    session = three_batches(work)
    turn = session.turns[0]
    adapter = Adapter(store)
    log = x.build(session)
    pool = j.pool(adapter, CONTEXT, session, turn, log)
    claude_stub.queue(json.dumps({"shortlist": [{"id": pump.id, "reason": "r"}]}), grades(graded(pump.id, 2, 1)))
    list(new_judge(work, adapter).judge_turn(session, turn, pool, pool))
    # Two inject runs load the results at once and each numbers its first chunk 0.
    first, second = new_judge(work, adapter), new_judge(work, adapter)
    claude_stub.queue(grades(graded(gadget.id, 0, None)))
    first.grade(session, turn, [gadget.id], chunk=0)
    claude_stub.queue(grades(graded(seal.id, 0, None)))
    second.grade(session, turn, [seal.id], chunk=0)
    done = rep.judged(new_judge(work, adapter), sampled(session), session, turn, log)
    assert done is not None
    assert set(done.grades) == {pump.id, gadget.id, seal.id}


def test_injection_kinds(work: Path, store: Store) -> None:
    prior = save(store, "Shown by another system", legacy_id="9")
    later = save(store, "Made during the turn", days=-1 / 24 / 60)
    fresh = save(store, "Never shown")
    session = three_batches(work)
    turn = session.turns[0]
    adapter = Adapter(store)
    log = x.build(session, priors=[x.Prior(START, "9")], adapter=adapter, key="legacy_id")
    done = turn.batches[2].done or 0
    record = inj.InjectRecord(
        "s1",
        0,
        "v",
        {},
        inj.OK,
        "",
        [],
        [inj.Delivery(done, [prior.id, later.id, fresh.id], [inj.ARM_WORKER] * 3, 10, 2)],
        "",
    )
    kinds = {i: found.kind for i, found in rep.injections(adapter, log, turn, record).items()}
    assert kinds == {prior.id: rep.DUPLICATE, later.id: rep.DURING, fresh.id: rep.GRADED}


def test_a_seen_pair_is_reached_without_bog(work: Path, store: Store) -> None:
    pump = save(store, "Pump")
    s = T(cwd=str(work))
    s.prompt("pump")
    s.tool("mcp__plugin_bog_bog__search", f"bog:{pump.id}", query="pump")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[0]
    log = x.build(session)
    assert rep.seen(log, turn, pump.id, 1, r.BOG_ONLY) and not rep.seen(log, turn, pump.id, "start", r.BOG_ONLY)
    done = judged_turn(session, turn, log, useful(pump.id, 1))
    figures = rep.variant_stats(Adapter(store), [done], {done_key(done): record(done)})
    assert (figures.reach.value, figures.reach.events, figures.reach.units) == (1.0, 1, 1)
    assert figures.difference.value == 0.0 and figures.unseen.units == 0
    assert (rep.baseline([done]).value, rep.baseline([done]).events) == (1.0, 1)


@pytest.mark.parametrize("tool", ["mcp__plugin_bog_bog__search", "Agent"])
def test_a_memory_or_subagent_step_is_seen_through_its_result(work: Path, store: Store, tool: str) -> None:
    pump = save(store, "Pump")
    s = T(cwd=str(work))
    s.prompt("pump")
    s.tool(tool, f"bog:{pump.id}", query="pump")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[0]
    assert rep.seen(x.build(session), turn, pump.id, 0, r.BOG_ONLY)


def useful(memory: int, step: int | str, grade: int = 2) -> j.Grade:
    return j.Grade(memory, "t", "v", "n", grade, False, step)


def judged_turn(
    session: r.Session, turn: r.Turn, log: x.ExposureLog, *found: j.Grade, probability: float = 0.5
) -> rep.Judged:
    drawn = Sampled(session.session_id, str(session.path), turn.index, r.STRATUM_FIRST, probability)
    return rep.Judged(drawn, session, turn, log, {g.id: g for g in found}, {g.id for g in found}, r.BOG_ONLY)


def done_key(turn: rep.Judged) -> tuple[str, int]:
    return (turn.session.session_id, turn.turn.index)


def record(turn: rep.Judged, *deliveries: inj.Delivery, runs: list[inj.RecallRun] | None = None) -> inj.InjectRecord:
    return inj.InjectRecord(
        turn.session.session_id, turn.turn.index, "v", {}, inj.OK, "", runs or [], list(deliveries), ""
    )


def worker_run(reused: bool) -> inj.RecallRun:
    return inj.RecallRun(inj.ARM_WORKER, 0, [], [], [], [], reused, 0.0, None)


def test_a_delivery_after_the_earliest_useful_step_is_late(work: Path, store: Store) -> None:
    pump = save(store, "Pump")
    session = three_batches(work)
    turn = session.turns[0]
    done = judged_turn(session, turn, x.build(session), useful(pump.id, 1))
    late = inj.Delivery(turn.batches[2].done or 0, [pump.id], [inj.ARM_WORKER], 10, 2)
    figures = rep.variant_stats(Adapter(store), [done], {done_key(done): record(done, late)})
    assert (figures.reach.value, figures.reach.units) == (0.0, 1)
    assert (figures.unseen.value, figures.unseen.units) == (0.0, 1)
    assert figures.in_time_by_arm == {}


def test_a_block_of_several_runs_credits_each_memory_to_its_own_arm(work: Path, store: Store) -> None:
    pump, seal = save(store, "Pump"), save(store, "Seal")
    session = three_batches(work)
    turn = session.turns[0]
    done = judged_turn(session, turn, x.build(session), useful(pump.id, 2), useful(seal.id, 2))
    block = inj.Delivery(turn.batches[1].done or 0, [pump.id, seal.id], [inj.ARM_WORKER, inj.ARM_REQUERY], 10, 1)
    figures = rep.variant_stats(Adapter(store), [done], {done_key(done): record(done, block)})
    assert figures.in_time_by_arm == {inj.ARM_WORKER: 1, inj.ARM_REQUERY: 1}


def test_a_redelivery_after_a_compaction_is_in_time_for_a_later_step(work: Path, store: Store) -> None:
    pump = save(store, "Pump")
    s = T(cwd=str(work))
    s.prompt("pump")
    s.tool("Bash", "ok", command="ls")
    s.compact("summary")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[0]
    done = judged_turn(session, turn, x.build(session), useful(pump.id, 1))
    blocks = [inj.Delivery(p, [pump.id], [inj.ARM_SESSION_START], 10) for p in (0, session.segments[1].position)]
    figures = rep.variant_stats(Adapter(store), [done], {done_key(done): record(done, *blocks)})
    assert (figures.reach.value, figures.reach.events) == (1.0, 1)
    assert figures.in_time_by_arm == {inj.ARM_SESSION_START: 1}
    assert (figures.precision.units, figures.duplicates.value) == (1, 0.0), "the first delivery decides the kind"


def test_figures_weigh_turns_by_their_sampling_probability(work: Path, store: Store) -> None:
    pump = save(store, "Pump")
    old = save(store, "Old seal note")
    noise = save(store, "Noise")
    a = T(cwd=str(work), session="s1")
    a.prompt("pump")
    a.tool("mcp__plugin_bog_bog__search", f"bog:{old.id}", query="seal")
    a.tool("Bash", "ok", command="ls")
    first = r.load_session(a.write(work / "s1.jsonl"))
    b = T(cwd=str(work), session="s2", start=START + timedelta(hours=1))
    b.prompt("pump")
    b.tool("Bash", "ok", command="ls")
    b.tool("Bash", "ok", command="ls")
    b.prompt("other")
    b.tool("Bash", "ok", command="ls")
    second = r.load_session(b.write(work / "s2.jsonl"))
    t1, (t2, t3) = first.turns[0], second.turns
    reached = judged_turn(first, t1, x.build(first), useful(pump.id, "start"), probability=0.25)
    missed = judged_turn(second, t2, x.build(second), useful(pump.id, 0), probability=1.0)
    quiet = judged_turn(second, t3, x.build(second), useful(noise.id, "start", grade=0), probability=1.0)
    records = {
        done_key(reached): record(
            reached,
            inj.Delivery(t1.start, [pump.id], [inj.ARM_SYNC], 10),
            inj.Delivery(t1.batches[1].done or 0, [old.id], [inj.ARM_WORKER], 10, 1),
            runs=[worker_run(reused=True)],
        ),
        done_key(missed): record(
            missed, inj.Delivery(t2.batches[1].done or 0, [pump.id], [inj.ARM_WORKER], 10, 1), runs=[worker_run(False)]
        ),
        done_key(quiet): record(quiet, inj.Delivery(t3.start, [noise.id], [inj.ARM_SYNC], 10)),
    }
    turns = [reached, missed, quiet]
    figures = rep.variant_stats(Adapter(store), turns, records)
    assert figures.scored == 3
    assert (figures.reach.value, figures.reach.events, figures.reach.units) == (pytest.approx(4 / 5), 1, 2)
    assert figures.difference.value == pytest.approx(4 / 5)
    assert figures.unseen.value == pytest.approx(4 / 5)
    assert (rep.baseline(turns).value, rep.baseline(turns).units) == (0.0, 2)
    assert figures.precision.value == pytest.approx(5 / 10)
    assert figures.duplicates.value == pytest.approx(4 / 10), "the old note was in context when delivered"
    assert (figures.false_alarms.value, figures.false_alarms.units) == (1.0, 1)
    assert figures.calls == pytest.approx(4 / 6), "a reused queries call counts"
    assert figures.in_time_by_arm == {inj.ARM_SYNC: 1}


def test_the_previous_turns_delivery_counts_toward_reach_but_not_tokens(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque")
    s = T(cwd=str(work))
    s.prompt("pump gasket")
    s.tool("Bash", "ok", command="ls")
    s.prompt("pump gasket again")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[1]
    adapter = Adapter(store)
    log = x.build(session)
    claude_stub.queue()
    record = inj.Replay(
        adapter,
        CONTEXT,
        session,
        log,
        inj.Variant("sync", "haiku", SYNC, session_start=False),
        inj.Latency({}),
        inj.queries_results(work / "run" / "queries.jsonl"),
        1,
    ).turn(turn)
    done = judged_turn(session, turn, log, useful(pump.id, 0))
    figures = rep.variant_stats(adapter, [done], {done_key(done): record})
    assert (figures.reach.value, figures.reach.events) == (1.0, 1)
    assert figures.in_time_by_arm == {inj.ARM_SYNC: 1}
    assert (figures.tokens, figures.precision.units, figures.duplicates.units) == (0.0, 0, 0)


def test_calls_per_turn_count_only_the_runs_the_turn_started(work: Path, store: Store, claude_stub: StubClaude) -> None:
    save(store, "Pump gasket torque")
    s = T(cwd=str(work))
    s.prompt("pump gasket leaking")
    s.tool("Bash", "ok", command="ls")
    s.text("done")
    s.prompt("what next")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    adapter = Adapter(store)
    worker = Recall(mode="worker", queries=True, pick=False, cap=5, budget_tokens=500, requery_every=None)
    unlanded = 25.0  # seconds: past the turn's one batch, before the next prompt
    claude_stub.queue(json.dumps({"queries": ["pump gasket"]}), json.dumps({"queries": ["what next"]}))
    replaying = inj.Replay(
        adapter,
        CONTEXT,
        session,
        x.build(session),
        inj.Variant("worker", "haiku", worker, session_start=False),
        inj.Latency({"haiku": [unlanded]}),
        inj.queries_results(work / "run" / "queries.jsonl"),
        1,
    )
    records = [replaying.turn(t) for t in session.turns]
    assert records[1].deliveries[0].position == session.turns[1].start, "the first turn's worker lands at the prompt"
    assert [rep._calls(rec) for rec in records] == [1, 1]  # pyright: ignore[reportPrivateUsage]


def figures(reach: float, tokens: float, calls: float) -> rep.VariantStats:
    e = stats.Estimate(reach, None, None, 1, 1)
    return rep.VariantStats(1, e, stats.Difference(None, None, None), e, e, e, 0, tokens, calls, e, {})


def test_the_ranking_keeps_to_the_token_limit_and_breaks_ties_by_calls() -> None:
    found = {
        "over": figures(0.9, rep.TOKEN_LIMIT + 1, 0),
        "dear": figures(0.5, 100, 2),
        "cheap": figures(0.5, 100, 1),
        "best": figures(0.7, rep.TOKEN_LIMIT, 3),
    }
    assert rep.ranking(found) == ["best", "cheap", "dear"]


def test_subagents_share_of_tool_calls(work: Path) -> None:
    session = three_batches(work)
    sub = T(session="s1")
    for k in range(6):
        sub.tool("Read", "x", file_path=f"/work/alpha/f{k}")
    sub.write(work / "s1" / "subagents" / "agent-a1.jsonl")
    assert rep.subagent_calls(session) == (3, 6)
    alone = T(session="s2")
    alone.tool("Bash", "ok", command="ls")
    assert rep.subagent_calls(r.load_session(alone.write(work / "s2.jsonl"))) == (1, 0)


def test_the_report_holds_figures_only(work: Path, store: Store) -> None:
    report = rep.Report(
        "tuning",
        4,
        3,
        2,
        stats.Estimate(0.5, 0.2, 0.8, 1, 2),
        {"a": figures(0.6, 100, 1), "b": figures(0.9, 999, 1)},
        {"a": {"cap": 5}, "b": {"cap": 9}},
        [(3, 1), (4, 0)],
    )
    text = report.text()
    assert "| 1 | a |" in text and "| - | b |" in text
    assert "All calls: 12.5% by subagents." in text
    assert '- a: `{"cap": 5}`' in text
    assert "turns further back are not replayed" in text


def test_chunks_fit_the_budget(store: Store) -> None:
    memories = [save(store, "x" * 40) for _ in range(3)]
    sizes = [len(c) for c in rep.chunks(memories, budget_tokens=40)]
    assert sizes == [2, 1]
