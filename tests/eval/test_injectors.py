from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from bog import render
from bog.config import Recall
from bog.context import Context
from bog.eval import exposure as x
from bog.eval import injectors as inj
from bog.eval import replay as r
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.store.files import Memory
from bog.store.store import Draft, Store
from bog.transcripts import CHARS_PER_TOKEN
from tests.conftest import NOW, StubClaude
from tests.eval.builder import START, T

REPO = "repo:example-org/widget"
CONTEXT = Context((REPO,))
LATENCY = 25.0  # seconds a call takes: more than one batch, less than two
WORKER = Recall(mode="worker", queries=True, pick=False, cap=5, budget_tokens=500, requery_every=None)
SYNC = Recall(mode="sync", cap=5, budget_tokens=500)


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def save(store: Store, title: str, *scope: str, kind: str = "learning", **source: str) -> Memory:
    draft = Draft(
        kind,
        title,
        title,
        "",
        scope or (REPO,),
        status="open" if kind == "checkpoint" else "",
        created=START - timedelta(days=3),
        source={"type": "explicit", **source},
    )
    return store.save(draft, NOW)


def three_batches(work: Path, prompt: str = "pump gasket leaking again") -> r.Session:
    s = T()
    s.prompt(prompt)
    for k in range(3):
        s.tool("Bash", f"output {k}", command=f"step {k}")
    s.text("done")
    return r.load_session(s.write(work / "s1.jsonl"))


def replay(
    work: Path,
    store: Store,
    session: r.Session,
    settings: Recall,
    name: str = "v1",
    seconds: float = LATENCY,
    priors: list[x.Prior] | None = None,
    session_start: bool = False,
    latency: inj.Latency | None = None,
    contexts: Contexts | None = None,
) -> inj.Replay:
    adapter = Adapter(store)
    log = x.build(session, priors=priors, adapter=adapter, key="legacy_id" if priors else None)
    return inj.Replay(
        adapter,
        contexts or Contexts(CONTEXT),
        session,
        log,
        inj.Variant(name, "haiku", settings, session_start),
        latency or inj.Latency({"haiku": [seconds]}),
        inj.queries_results(work / "run" / "queries.jsonl"),
        seed=1,
    )


def queries(*q: str) -> str:
    return json.dumps({"queries": list(q)})


def test_a_worker_lands_at_the_first_batch_after_its_latency(work: Path, store: Store, claude_stub: StubClaude) -> None:
    pump = save(store, "Pump gasket torque")
    session = three_batches(work)
    turn = session.turns[0]
    claude_stub.queue(queries("pump gasket"))
    record = replay(work, store, session, WORKER).turn(turn)
    (run,) = record.runs
    assert (run.arm, len(run.calls), run.latency, run.found) == (inj.ARM_WORKER, 1, LATENCY, [pump.id])
    batches = turn.batches
    prompt_time = inj.entry_time(session, turn.start)
    assert inj.entry_time(session, batches[0].done or 0) < prompt_time + timedelta(seconds=LATENCY)
    (delivery,) = record.deliveries
    assert (delivery.arms, delivery.position, delivery.ids, delivery.batch) == (
        [inj.ARM_WORKER],
        batches[1].done,
        [pump.id],
        1,
    )
    assert run.landed == batches[1].done
    assert inj.in_time(session, turn, delivery.position, 2), "before the useful step's call"
    assert not inj.in_time(session, turn, delivery.position, 1), "after it: late"
    assert not inj.in_time(session, turn, delivery.position, "start"), "a worker is never in time for the start"


def test_a_worker_that_does_not_land_in_the_turn_delivers_nothing(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    save(store, "Pump gasket torque")
    session = three_batches(work)
    claude_stub.queue(queries("pump gasket"))
    record = replay(work, store, session, WORKER, seconds=3600).turn(session.turns[0])
    assert record.deliveries == [] and record.runs[0].landed is None


def test_a_sync_injection_is_in_time_for_the_first_step(work: Path, store: Store, claude_stub: StubClaude) -> None:
    pump = save(store, "Pump gasket torque")
    session = three_batches(work)
    turn = session.turns[0]
    claude_stub.queue()
    record = replay(work, store, session, SYNC).turn(turn)
    (delivery,) = record.deliveries
    assert (delivery.arms, delivery.position, delivery.ids) == ([inj.ARM_SYNC], turn.start, [pump.id])
    assert inj.in_time(session, turn, delivery.position, 0)
    assert inj.in_time(session, turn, delivery.position, "start")
    assert record.runs == [] and claude_stub.calls() == []
    assert inj.background_tokens(record) == delivery.chars / 2.5


def test_session_start_delivers_at_the_segment_and_after_a_compaction(work: Path, store: Store) -> None:
    checkpoint = save(store, "Open work on the pump", kind="checkpoint")
    s = T()
    s.prompt("hello")
    s.tool("Bash", "ok", command="ls")
    s.compact("summary")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    record = replay(work, store, session, replace(SYNC, cap=0), session_start=True).turn(session.turns[0])
    starts = [(d.arms, d.position, d.ids) for d in record.deliveries]
    assert starts == [
        ([inj.ARM_SESSION_START], 0, [checkpoint.id]),
        ([inj.ARM_SESSION_START], session.segments[1].position, [checkpoint.id]),
    ]
    turn = session.turns[0]
    assert inj.in_time(session, turn, 0, "start")
    assert not inj.in_time(session, turn, 0, 1), "the compaction dropped the first block before step 1"
    assert inj.in_time(session, turn, session.segments[1].position, 1)


def test_a_requery_runs_after_every_nth_batch_up_to_its_maximum(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    first = save(store, "Pump gasket torque")
    later = save(store, "Output one means the seal failed")
    session = three_batches(work)
    turn = session.turns[0]
    claude_stub.queue(queries("pump gasket"), queries("seal failed"))
    settings = replace(WORKER, requery_every=1, requery_max=1)
    record = replay(work, store, session, settings, seconds=5).turn(turn)
    assert [(run.arm, run.position) for run in record.runs] == [
        (inj.ARM_WORKER, turn.start),
        (inj.ARM_REQUERY, turn.batches[0].done),
    ]
    assert [(d.arms, d.batch, d.ids) for d in record.deliveries] == [
        ([inj.ARM_WORKER], 0, [first.id]),
        ([inj.ARM_REQUERY], 1, [later.id]),
    ]
    assert "Bash: step 0" in str(claude_stub.calls()[1]["stdin"]), "a requery sees the turn so far"


def test_a_requery_after_the_first_call_into_another_repo_has_its_scope(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    beta = "repo:example-org/beta"
    text = "Pump gasket torque"
    closer = store.save(Draft("learning", text, text, "", (), created=START - timedelta(days=1)), NOW)
    worked = store.save(Draft("learning", text, text, "", (beta,), created=START - timedelta(days=2)), NOW)
    s = T()
    s.prompt("pump gasket leaking again")
    s.tool("Bash", "output 0", command="step 0")
    s.result(s.call("Edit", file_path="/work/beta/src/pump.py"))
    s.tool("Bash", "output 2", command="step 2")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[0]
    claude_stub.queue(*[queries("pump gasket")] * 4)
    # Nothing fits the budget, so no delivery makes a later run hold the memories.
    settings = replace(WORKER, requery_every=1, requery_max=3, budget_tokens=1)
    contexts = Contexts(CONTEXT, session.entries, {"/work/beta/src": [beta]})
    record = replay(work, store, session, settings, contexts=contexts).turn(turn)
    assert [(run.position, run.found) for run in record.runs] == [
        (turn.start, [closer.id, worked.id]),
        (turn.batches[0].done, [closer.id, worked.id]),
        (turn.batches[1].done, [worked.id, closer.id]),
        (turn.batches[2].done, [worked.id, closer.id]),
    ]


BETA = "repo:example-org/beta"


def into_beta_then(work: Path, *steps: str) -> tuple[r.Session, Contexts]:
    """A first turn that edits in another repo, then a second turn; steps
    put a compaction ("compact") or a tool call ("bash") in the second."""
    s = T()
    s.prompt("open the beta checkout")
    s.result(s.call("Edit", file_path="/work/beta/src/pump.py"))
    s.prompt("pump gasket leaking again")
    for step in steps:
        if step == "compact":
            s.compact("summary")
        else:
            s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    return session, Contexts(CONTEXT, session.entries, {"/work/beta/src": [BETA]})


def test_the_sync_arm_keeps_the_sessions_own_scopes_after_a_call_into_another_repo(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    text = "Pump gasket torque"
    closer = store.save(Draft("learning", text, text, "", (), created=START - timedelta(days=1)), NOW)
    worked = store.save(Draft("learning", text, text, "", (BETA,), created=START - timedelta(days=2)), NOW)
    session, contexts = into_beta_then(work, "bash")
    turn = session.turns[1]
    claude_stub.queue(queries("beta checkout"), queries("pump gasket"))
    worker = replay(work, store, session, WORKER, contexts=contexts).turn(turn)
    assert [run.found for run in worker.runs] == [[worked.id, closer.id]], "the worker has the touched scope"
    claude_stub.queue()
    sync = replay(work, store, session, replace(SYNC, cap=1), contexts=contexts).turn(turn)
    assert [(d.arms, d.ids) for d in sync.deliveries] == [([inj.ARM_SYNC], [closer.id])]


def test_session_start_keeps_the_sessions_own_scopes_after_a_call_into_another_repo(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    beta_work = save(store, "Open work on the beta valve", BETA, kind="checkpoint")
    session, contexts = into_beta_then(work, "compact", "bash")
    turn = session.turns[1]
    assert BETA in contexts.at(session.segments[1].position).scopes
    claude_stub.queue()
    record = replay(work, store, session, replace(SYNC, cap=0), session_start=True, contexts=contexts).turn(turn)
    assert all(beta_work.id not in d.ids for d in record.deliveries)


def test_what_the_session_holds_is_not_delivered_but_a_prior_exposure_is(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    shown = save(store, "Pump gasket shown")
    prior = save(store, "Pump gasket prior", legacy_id="77")
    s = T()
    s.prompt("first")
    s.tool("mcp__plugin_bog_bog__search", f"bog:{shown.id}", query="pump")
    s.prompt("pump gasket")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue()
    record = replay(work, store, session, SYNC, priors=[x.Prior(START, "77")]).turn(session.turns[1])
    assert [d.ids for d in record.deliveries] == [[prior.id]]


def test_the_cap_and_the_turns_budget_bound_the_blocks(work: Path, store: Store, claude_stub: StubClaude) -> None:
    for k in range(4):
        save(store, f"Pump gasket note {k}")
    session = three_batches(work)
    claude_stub.queue()
    capped = replay(work, store, session, replace(SYNC, cap=2)).turn(session.turns[0])
    assert len(capped.deliveries[0].ids) == 2
    tight = replay(work, store, session, replace(SYNC, budget_tokens=1)).turn(session.turns[0])
    assert tight.deliveries == []


def test_queries_are_reused_by_a_variant_with_the_same_model(work: Path, store: Store, claude_stub: StubClaude) -> None:
    save(store, "Pump gasket torque")
    session = three_batches(work)
    claude_stub.queue(queries("pump gasket"))
    first = replay(work, store, session, WORKER, name="a").turn(session.turns[0])
    claude_stub.queue()
    second = replay(work, store, session, replace(WORKER, cap=1), name="b").turn(session.turns[0])
    assert claude_stub.calls() == []
    (run,) = second.runs
    assert (run.reused_queries, run.queries, run.calls, run.latency) == (True, ["pump gasket"], [], LATENCY)
    assert first.deliveries[0].position == second.deliveries[0].position


def test_a_failed_queries_call_falls_back_and_marks_the_record(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    save(store, "Pump gasket torque")
    session = three_batches(work, prompt="pump gasket")
    claude_stub.queue("not json", "still not json")
    record = replay(work, store, session, WORKER, seconds=1).turn(session.turns[0])
    assert record.status == inj.FAILED and record.detail.startswith("recall-queries")
    assert record.runs[0].queries == ["pump gasket"]
    assert inj.queries_results(work / "run" / "queries.jsonl").records == {}


def test_records_survive_the_results_file(work: Path, store: Store, claude_stub: StubClaude) -> None:
    save(store, "Pump gasket torque")
    session = three_batches(work)
    claude_stub.queue(queries("pump gasket"))
    record = replay(work, store, session, WORKER).turn(session.turns[0])
    results = inj.inject_results(work / "run" / "inject-v1.jsonl")
    results.append(record)
    again = inj.inject_results(results.path).get(record.key)
    assert again is not None
    assert (again.runs[0].latency, again.deliveries, again.settings["cap"]) == (LATENCY, record.deliveries, 5)


def test_the_latency_file(work: Path) -> None:
    path = work / "latency.jsonl"
    path.write_text('{"model": "haiku", "seconds": 2}\n\n{"model": "haiku", "seconds": 4.5}\n')
    latency = inj.Latency.load(path)
    assert latency.seconds == {"haiku": [2.0, 4.5]}
    assert latency.draw("haiku", 0, inj.seeded(1)) == 0.0
    assert latency.draw("haiku", 3, inj.seeded(1)) == latency.draw("haiku", 3, inj.seeded(1))
    with pytest.raises(ValueError, match="no times for model sonnet"):
        latency.draw("sonnet", 1, inj.seeded(1))
    path.write_text('{"model": "haiku", "seconds": -1}\n')
    with pytest.raises(ValueError, match="line 1: seconds must be"):
        inj.Latency.load(path)


def test_the_arms_see_only_what_the_lag_makes_available(work: Path, store: Store, claude_stub: StubClaude) -> None:
    session = three_batches(work)
    turn = session.turns[0]
    fresh = Draft("learning", "Pump gasket fresh", created=inj.entry_time(session, turn.start) - timedelta(minutes=1))
    store.save(replace(fresh, scope=(REPO,), source={"type": "explicit", "session": "other"}), NOW)
    claude_stub.queue()
    assert replay(work, store, session, SYNC).turn(turn).deliveries == []


def test_a_turn_replays_the_same_whichever_other_turns_were_sampled(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    checkpoint = save(store, "Open work on the pump", kind="checkpoint")
    s = T()
    s.prompt("pump gasket")
    s.tool("Bash", "ok", command="ls")
    s.prompt("pump gasket again")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue()

    def deliveries(order: list[int]) -> dict[int, list[inj.Delivery]]:
        replaying = replay(work, store, session, SYNC, session_start=True)
        return {k: replaying.turn(session.turns[k]).deliveries for k in order}

    alone = {k: deliveries([k])[k] for k in (0, 1)}
    assert [(d.arms, d.position, d.ids) for d in alone[1]] == [([inj.ARM_SESSION_START], 0, [checkpoint.id])]
    assert deliveries([0, 1]) == alone
    assert deliveries([1, 0]) == alone


def test_the_opening_block_is_timed_from_the_first_entry_with_a_time(work: Path, store: Store) -> None:
    checkpoint = save(store, "Open work on the pump", kind="checkpoint")
    s = T()
    s.noise()
    s.prompt("hello")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    record = replay(work, store, session, replace(SYNC, cap=0), session_start=True).turn(session.turns[0])
    assert [(d.arms, d.position, d.ids) for d in record.deliveries] == [([inj.ARM_SESSION_START], 0, [checkpoint.id])]


def test_a_delivery_before_a_compaction_is_not_held_after_it(work: Path, store: Store, claude_stub: StubClaude) -> None:
    pump = save(store, "Pump gasket torque")
    s = T()
    s.prompt("pump gasket leaking again")
    s.tool("Bash", "output 0", command="step 0")
    s.compact("summary")
    for k in (1, 2, 3):
        s.tool("Bash", f"output {k}", command=f"step {k}")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue(queries("pump gasket"), queries("pump gasket"))
    settings = replace(WORKER, requery_every=2, requery_max=1)
    record = replay(work, store, session, settings, seconds=5).turn(session.turns[0])
    assert [(d.arms, d.batch, d.ids) for d in record.deliveries] == [
        ([inj.ARM_WORKER], 0, [pump.id]),
        ([inj.ARM_REQUERY], 2, [pump.id]),
    ]


def two_turns(work: Path) -> r.Session:
    """Each turn one batch: a worker started at a prompt is still running
    when its batch ends, and done before the next prompt, at a latency of
    LATENCY."""
    s = T()
    s.prompt("pump gasket leaking")
    s.tool("Bash", "ok", command="ls")
    s.text("done")
    s.prompt("what next")
    s.tool("Bash", "ok", command="ls")
    return r.load_session(s.write(work / "s1.jsonl"))


def test_a_worker_still_running_when_its_turn_ends_delivers_at_the_next_prompt(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque")
    session = two_turns(work)
    first, turn = session.turns
    claude_stub.queue(queries("pump gasket"), queries("what next"))
    record = replay(work, store, session, WORKER).turn(turn)
    assert [(run.arm, run.position, run.landed) for run in record.previous_runs] == [
        (inj.ARM_WORKER, first.start, turn.start)
    ]
    assert [(run.arm, run.position, run.landed) for run in record.runs] == [(inj.ARM_WORKER, turn.start, None)]
    assert [(d.arms, d.position, d.ids, d.batch) for d in record.deliveries] == [
        ([inj.ARM_WORKER], turn.start, [pump.id], None)
    ]


@pytest.mark.parametrize("seconds", [5, 3600], ids=["landed in its turn", "cancelled by the next prompt"])
def test_a_previous_worker_that_landed_or_was_cancelled_delivers_nothing_at_the_prompt(
    work: Path, store: Store, claude_stub: StubClaude, seconds: float
) -> None:
    save(store, "Pump gasket torque")
    session = two_turns(work)
    turn = session.turns[1]
    claude_stub.queue(queries("pump gasket"), queries("what next"))
    record = replay(work, store, session, WORKER, seconds=seconds).turn(turn)
    assert len(record.previous_runs) == 1, "the previous turn's worker is replayed either way"
    assert [d for d in record.deliveries if d.position == turn.start] == []


def test_a_requery_still_running_when_its_turn_ends_delivers_at_the_next_prompt(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    first = save(store, "Pump gasket torque")
    later = save(store, "Output one means the seal failed")
    s = T()
    s.prompt("pump gasket leaking again")
    for k in range(2):
        s.tool("Bash", f"output {k}", command=f"step {k}")
    s.text("done")
    s.prompt("what next")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    previous, turn = session.turns
    last = previous.batches[1].done or 0
    assert inj.entry_time(session, turn.start) - inj.entry_time(session, last) == timedelta(seconds=20)
    claude_stub.queue(queries("pump gasket"), queries("seal failed"), queries("what next"))
    settings = replace(WORKER, requery_every=2, requery_max=1)
    record = replay(work, store, session, settings, seconds=5).turn(turn)
    assert [(d.arms, d.position, d.ids, d.batch) for d in record.deliveries] == [
        ([inj.ARM_REQUERY], turn.start, [later.id], None)
    ]
    assert [(run.arm, run.position, run.landed) for run in record.previous_runs] == [
        (inj.ARM_WORKER, previous.start, previous.batches[0].done),
        (inj.ARM_REQUERY, last, turn.start),
    ]
    assert [(d.arms, d.ids) for d in record.previous_deliveries] == [([inj.ARM_WORKER], [first.id])]


def test_what_the_previous_turn_delivered_in_the_segment_is_held(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = save(store, "Pump gasket torque")
    s = T()
    s.prompt("pump gasket")
    s.tool("Bash", "ok", command="ls")
    s.prompt("pump gasket again")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue()
    replaying = replay(work, store, session, SYNC)
    first, second = (replaying.turn(t) for t in session.turns)
    assert [d.ids for d in first.deliveries] == [[pump.id]]
    assert inj.background_tokens(first) > 0 and inj.background_tokens(second) == 0
    assert second.deliveries == [] and second.previous_deliveries == first.deliveries


def test_a_previous_delivery_before_a_compaction_is_not_held(work: Path, store: Store, claude_stub: StubClaude) -> None:
    pump = save(store, "Pump gasket torque")
    s = T()
    s.prompt("pump gasket")
    s.tool("Bash", "ok", command="ls")
    s.compact("summary")
    s.prompt("pump gasket again")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue()
    record = replay(work, store, session, SYNC).turn(session.turns[1])
    assert record.previous_deliveries == [] and [d.ids for d in record.deliveries] == [[pump.id]]


def test_a_worker_turn_replays_the_same_whether_or_not_the_previous_turn_was_sampled(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    save(store, "Pump gasket torque")
    session = two_turns(work)
    claude_stub.queue(queries("pump gasket"), queries("what next"))
    both = replay(work, store, session, WORKER, name="both")
    _, after = (both.turn(t) for t in session.turns)
    alone = replay(work, store, session, WORKER, name="both").turn(session.turns[1])

    def figures(record: inj.InjectRecord) -> object:
        def runs(found: list[inj.RecallRun]) -> object:
            return [
                (run.arm, run.position, run.found, run.latency, run.landed, len(run.calls) + run.reused_queries)
                for run in found
            ]

        return (runs(record.runs), runs(record.previous_runs), record.deliveries, record.previous_deliveries)

    assert figures(after) == figures(alone)


def test_what_the_previous_turn_delivered_is_held_before_the_cap(
    work: Path, store: Store, claude_stub: StubClaude
) -> None:
    pump = {save(store, "Pump gasket torque").id, save(store, "Pump gasket seal").id}
    s = T()
    for _ in range(2):
        s.prompt("pump gasket")
        s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    claude_stub.queue()
    record = replay(work, store, session, replace(SYNC, cap=1)).turn(session.turns[1])
    (before,) = [d.ids for d in record.previous_deliveries]
    (now,) = [d.ids for d in record.deliveries]
    assert {*before, *now} == pump, "the held memory does not use up the cap"


class Queued(inj.Latency):
    """The given times in the order the runs draw them; later runs never land."""

    NEVER = 3600.0

    def __init__(self, *seconds: float) -> None:
        super().__init__({})
        self.queue = list(seconds)

    def draw(self, model: str, calls: int, rng: random.Random) -> float:
        return self.queue.pop(0) if self.queue else self.NEVER


WORKER_LATE, REQUERY_LATE = 45.0, 30.0  # worker and requery both done between batch 1 and the next entry


def test_runs_done_by_the_same_prompt_deliver_in_one_block(work: Path, store: Store, claude_stub: StubClaude) -> None:
    pump = save(store, "Pump gasket torque")
    seal = save(store, "Output one means the seal failed")
    s = T()
    s.prompt("pump gasket leaking again")
    for k in range(2):
        s.tool("Bash", f"output {k}", command=f"step {k}")
    s.text("done")
    s.prompt("what next")
    s.tool("Bash", "ok", command="ls")
    session = r.load_session(s.write(work / "s1.jsonl"))
    turn = session.turns[1]
    at = inj.entry_time(session, turn.start)
    one = render.Block((None,), None)
    assert one.add(None, render.line(pump, at)) and one.add(None, render.line(seal, at))
    settings = replace(
        WORKER, requery_every=1, requery_max=1, budget_tokens=math.ceil(len(one.text()) / CHARS_PER_TOKEN)
    )
    claude_stub.queue(queries("pump gasket"), queries("seal failed"), queries("what next"), queries("what next"))
    latency = Queued(WORKER_LATE, REQUERY_LATE)
    record = replay(work, store, session, settings, latency=latency).turn(turn)
    assert [run.landed for run in record.previous_runs] == [turn.start, turn.start]
    (block,) = record.deliveries
    assert (block.position, block.ids, block.arms, block.chars) == (
        turn.start,
        [pump.id, seal.id],
        [inj.ARM_WORKER, inj.ARM_REQUERY],
        len(one.text()),
    )


def test_runs_ready_at_the_same_batch_share_one_cap(work: Path, store: Store, claude_stub: StubClaude) -> None:
    save(store, "Pump gasket torque")
    save(store, "Output one means the seal failed")
    session = three_batches(work)
    turn = session.turns[0]
    claude_stub.queue(queries("pump gasket"), queries("seal failed"))
    settings = replace(WORKER, requery_every=1, requery_max=1, cap=1)
    record = replay(work, store, session, settings, latency=Queued(WORKER_LATE, REQUERY_LATE)).turn(turn)
    assert [(run.arm, run.landed) for run in record.runs] == [
        (inj.ARM_WORKER, turn.batches[2].done),
        (inj.ARM_REQUERY, turn.batches[2].done),
    ]
    assert [(d.batch, len(d.ids)) for d in record.deliveries] == [(2, 1)]
