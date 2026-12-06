from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bog import transcripts as t
from bog.eval import replay as r
from tests.eval.builder import T

# Another memory system, as a run names it: its tool prefix and how its
# SessionStart output begins.
OTHER = r.Hidden(tool_prefixes=("mcp__notes__",), hook_prefixes=("## Notes for project",))
OTHER_CONTEXT = "## Notes for project alpha\n\n### [decision] Use uv (id 7)\n> body"
BOG_CONTEXT = "## Recalled from bog\n\n- bog:7 decision, 2d: Use uv"


def load(work: Path, builder: T, name: str) -> r.Session:
    return r.load_session(builder.write(work / "sessions" / f"{name}.jsonl"))


def steps(turn: r.Turn) -> list[tuple[int, str]]:
    return [(s.index, s.tool_name) for s in turn.steps]


# --- turns and steps ------------------------------------------------------------


def three_prompts() -> T:
    s = T()
    s.noise()
    s.prompt("Fix the parser")
    s.text("Looking.")
    s.tool("Read", "def parse(): pass", file_path="/src/parser.py")
    grep, glob = s.together(("Grep", {"pattern": "parse"}), ("Glob", {"pattern": "*.py"}))
    s.result(glob, "parser.py")
    s.result(grep, "parser.py:1")
    s.text("Fixed.")
    s.noise()
    s.prompt("Run the tests")
    s.tool("Bash", "1 passed", command="pytest -q")
    s.text("All green.")
    s.prompt("Thanks")
    s.text("You're welcome.")
    return s


TURN0 = """## User
Fix the parser

## Assistant
Looking.

## Step 0: Read
Input: {"file_path": "/src/parser.py"}
Result: def parse(): pass

## Step 1: Grep
Input: {"pattern": "parse"}
Result: parser.py:1

## Step 2: Glob
Input: {"pattern": "*.py"}
Result: parser.py

## Assistant
Fixed.
"""


def test_turns_steps_and_their_rendering(work: Path) -> None:
    session = load(work, three_prompts(), "three")
    turns = session.turns
    assert [turn.prompt for turn in turns] == ["Fix the parser", "Run the tests", "Thanks"]
    assert [steps(turn) for turn in turns] == [[(0, "Read"), (1, "Grep"), (2, "Glob")], [(0, "Bash")], []]
    assert [r.result_text(s.result_block) for s in turns[0].steps] == ["def parse(): pass", "parser.py:1", "parser.py"]
    assert turns[0].steps[0].tool_input == {"file_path": "/src/parser.py"}
    for s in [*turns[1].steps, turns[0].steps[0]]:
        assert s.result_position is not None
        assert session.entries[s.position] is s.call_entry and session.entries[s.result_position] is s.result_entry
    assert [turn.stratum for turn in turns] == ["first", "pre-compaction", "pre-compaction"]
    assert (session.session_id, session.entrypoint, session.cwds, session.project) == (
        "three",
        "cli",
        ["/work/alpha"],
        "alpha",
    )
    assert r.render_turn(session, turns[0], budget_tokens=10_000) == TURN0
    assert r.render_turn(session, turns[2], 10_000) == "## User\nThanks\n\n## Assistant\nYou're welcome.\n"


def test_calls_made_together_are_one_batch_done_at_their_last_result(work: Path) -> None:
    turn = load(work, three_prompts(), "batches").turns[0]
    assert [s.batch for s in turn.steps] == [0, 1, 1]
    read, together = turn.batches
    assert [s.index for s in together.steps] == [1, 2]
    assert together.done == max(s.result_position or 0 for s in together.steps)
    assert read.done == turn.steps[0].result_position


def test_a_batch_with_a_call_still_running_is_not_done(work: Path) -> None:
    s = T()
    s.prompt("go")
    s.call("Bash", command="sleep 1000")
    (batch,) = load(work, s, "unanswered").turns[0].batches
    assert batch.done is None


def test_a_resolver_names_the_project(work: Path) -> None:
    session = load(work, three_prompts(), "named")
    asked: list[tuple[str, str]] = []

    def resolve(sid: str, cwd: str) -> str | None:
        asked.append((sid, cwd))
        return "alpha-workspace"

    assert r.build_session(session.path, session.entries, resolve).project == "alpha-workspace"
    assert asked == [("named", "/work/alpha")]


def test_a_call_without_a_result_renders_none(work: Path) -> None:
    s = T()
    s.prompt("go")
    s.call("Bash", command="sleep 1000")
    session = load(work, s, "unanswered")
    assert session.turns[0].steps[0].result_entry is None
    assert r.render_turn(session, session.turns[0], 1000) == (
        '## User\ngo\n\n## Step 0: Bash\nInput: {"command": "sleep 1000"}\nResult: (none)\n'
    )


def test_a_list_result_keeps_its_text_and_names_its_other_items() -> None:
    block: t.Entry = {
        "type": "tool_result",
        "content": [{"type": "text", "text": "line one"}, {"type": "image"}, {"type": "tool_reference"}],
    }
    assert r.result_text(block) == "line one\n[image]\n[tool_reference]"


def test_an_interrupt_ends_the_turn(work: Path) -> None:
    s = T()
    s.prompt("Deploy it")
    tid = s.call("Bash", command="deploy")
    s.result(tid, "The user doesn't want to proceed with this tool use.", is_error=True)
    s.interrupt(for_tool_use=True)
    s.tool("Bash", "late", command="after the interrupt")
    s.prompt("Do not deploy")
    s.text("OK.")
    s.interrupt()
    session = load(work, s, "interrupted")
    assert [steps(turn) for turn in session.turns] == [[(0, "Bash")], []]
    assert [turn.interrupted for turn in session.turns] == [True, True]
    assert r.render_turn(session, session.turns[0], 1000) == (
        '## User\nDeploy it\n\n## Step 0: Bash\nInput: {"command": "deploy"}\n'
        "Result (error): The user doesn't want to proceed with this tool use.\n\n## Interrupted by user\n"
    )


# --- compaction ---------------------------------------------------------------------


def compacted() -> T:
    s = T()
    s.session_start(OTHER_CONTEXT)
    s.prompt("Start")
    s.tool("Bash", "ok", command="a")
    s.prompt("Second")
    s.text("Second reply.")
    s.compact("Summary one")
    s.prompt("After compaction")
    s.tool("Bash", "ok", command="b")
    s.compact("Summary two", trigger="manual")
    s.tool("Bash", "ok", command="c")
    s.text("Done.")
    s.prompt("Last")
    return s


TURN2_COMPACTED = """## User
After compaction

## Step 0: Bash
Input: {"command": "b"}
Result: ok

## Compaction: segment 2 begins

## Step 1: Bash
Input: {"command": "c"}
Result: ok

## Assistant
Done.
"""


def test_compaction_opens_segments_and_strata(work: Path) -> None:
    session = load(work, compacted(), "compacted")
    turns = session.turns
    assert [(g.index, g.trigger, g.summary) for g in session.segments] == [
        (0, None, None),
        (1, "auto", "Summary one"),
        (2, "manual", "Summary two"),
    ]
    assert [(turn.segment, turn.stratum) for turn in turns] == [
        (0, "first"),
        (0, "pre-compaction"),
        (1, "post-compaction"),
        (2, "post-compaction"),
    ]
    assert [s.segment for s in turns[2].steps] == [1, 2]
    assert r.render_turn(session, turns[2], 1000) == TURN2_COMPACTED
    assert session.segment_at(turns[2].steps[1].position) == 2


def test_queued_prompts_and_peer_messages_start_no_turn(work: Path) -> None:
    s = T()
    s.prompt("Build it")
    s.tool("Bash", "built", command="make")
    s.queued("also run the linter")
    s.peer("<peer-message>worker done</peer-message>")
    s.queued("status?", origin="peer")
    s.queued("<task-notification>bg done</task-notification>", origin="task", mode="task-notification")
    s.tool("Bash", "clean", command="make lint")
    s.prompt("Next")
    session = load(work, s, "interjections")
    assert [turn.prompt for turn in session.turns] == ["Build it", "Next"]
    assert r.render_turn(session, session.turns[0], 1000) == (
        '## User\nBuild it\n\n## Step 0: Bash\nInput: {"command": "make"}\nResult: built\n\n'
        "## User, queued mid-turn\nalso run the linter\n\n"
        "## Peer message\n<peer-message>worker done</peer-message>\n\n## Peer message\nstatus?\n\n"
        '## Step 1: Bash\nInput: {"command": "make lint"}\nResult: clean\n'
    )


# --- hidden memory output -----------------------------------------------------------

KEPT = """## Hook SessionStart:startup
## Notes for project alpha

### [decision] Use uv (id 7)
> body

## Hook SessionStart:startup
## Recalled from bog

- bog:7 decision, 2d: Use uv

## Hook SessionStart:startup
env loaded

## User
Set up the venv

## Step 0: mcp__notes__search
Input: {"query": "venv"}
Result: [7] Use uv

## Step 1: Bash
Input: {"command": "uv venv"}
Result: created

## Step 2: mcp__plugin_bog_bog__get
Input: {"id": 7}
Result: Use uv, never pip

## Assistant
Done.
"""

HIDDEN = """## Hook SessionStart:startup
env loaded

## User
Set up the venv

## Step 0: [removed: memory tool call]

## Step 1: Bash
Input: {"command": "uv venv"}
Result: created

## Step 2: [removed: memory tool call]

## Assistant
Done.
"""


def memory_session() -> T:
    s = T()
    s.session_start(OTHER_CONTEXT)
    s.session_start(BOG_CONTEXT)
    s.session_start("env loaded")
    s.prompt("Set up the venv")
    s.tool("mcp__notes__search", "[7] Use uv", query="venv")
    s.tool("Bash", "created", command="uv venv")
    s.tool("mcp__plugin_bog_bog__get", "Use uv, never pip", id=7)
    s.text("Done.")
    return s


def test_memory_output_the_run_names_and_bogs_own_are_hidden(work: Path) -> None:
    session = load(work, memory_session(), "memory")
    turn = session.turns[0]
    everything = r.Hidden()
    assert r.render_turn(session, turn, 1000, OTHER) == HIDDEN
    rendered = r.render_turn(session, turn, 1000, everything)
    assert "## Recalled from bog" not in rendered and "[removed: memory tool call]" in rendered
    assert "## Notes for project alpha" in rendered, "another system is hidden only when the run names it"
    assert '"venv"' not in r.render_turn(session, turn, 1000, OTHER)


def test_without_hiding_rules_only_bog_is_known() -> None:
    assert r.Hidden().tool("mcp__plugin_bog_bog__search") and r.Hidden().tool("mcp__bog__save")
    assert not r.Hidden().tool("mcp__notes__search") and OTHER.tool("mcp__notes__search")
    assert r.Hidden().hook(BOG_CONTEXT) and not r.Hidden().hook(OTHER_CONTEXT)


def test_without_rules_another_systems_output_renders_and_bogs_does_not(work: Path) -> None:
    session = load(work, memory_session(), "kept")
    bog_block = "## Hook SessionStart:startup\n" + BOG_CONTEXT + "\n\n"
    bog_step = '## Step 2: mcp__plugin_bog_bog__get\nInput: {"id": 7}\nResult: Use uv, never pip'
    expected = KEPT.replace(bog_block, "").replace(bog_step, "## Step 2: [removed: memory tool call]")
    assert r.render_turn(session, session.turns[0], 1000) == expected


# --- rendering budget -------------------------------------------------------------

TRUNCATED_MARKER = "[… truncated, 200000 characters in all]"


def test_a_long_result_is_cut_so_the_turn_fills_the_budget(work: Path) -> None:
    s = T()
    s.prompt("run it")
    s.tool("Bash", "x" * 200_000, command="cat big")
    s.text("done")
    session = load(work, s, "big")
    turn = session.turns[0]
    out = r.render_turn(session, turn, budget_tokens=1000)
    expected = (
        '## User\nrun it\n\n## Step 0: Bash\nInput: {"command": "cat big"}\nResult: '
        + "x" * (2410 - len(TRUNCATED_MARKER))
        + TRUNCATED_MARKER
        + "\n\n## Assistant\ndone\n"
    )
    assert (len(out), out) == (2500, expected)
    assert len(r.result_text(turn.steps[0].result_block)) == 200_000
    whole = r.render_turn(session, turn, budget_tokens=100_000)
    assert "x" * 200_000 in whole and "truncated" not in whole


def test_many_texts_shrink_alike_and_every_step_stays(work: Path) -> None:
    s = T()
    s.prompt("go")
    for _ in range(30):
        s.tool("Bash", "y" * 100, command="c")
    session = load(work, s, "many")
    out = r.render_turn(session, session.turns[0], budget_tokens=640)
    assert len(out) <= 1600
    assert [line for line in out.splitlines() if line.startswith("## Step")] == [
        f"## Step {i}: Bash" for i in range(30)
    ]
    assert '## Step 0: Bash\nInput: {"comman…\nResult: yyyyyyyy…\n\n## Step 1' in out


def test_a_budget_below_the_headers_still_holds(work: Path) -> None:
    s = T()
    s.prompt("run it")
    s.tool("Bash", "x" * 2_000, command="cat big")
    session = load(work, s, "tight")
    tight = r.render_turn(session, session.turns[0], budget_tokens=16)
    assert len(tight) <= 40 and tight.endswith("[… rendering cut at the budget]\n")
    for budget in (0, -1):
        with pytest.raises(ValueError, match="at least one token"):
            r.render_turn(session, session.turns[0], budget_tokens=budget)


# --- corpus and sampling ------------------------------------------------------------

FULL = {r.STRATUM_FIRST: 1, r.STRATUM_PRE: 10, r.STRATUM_POST: 10}


def day(d: int) -> datetime:
    return datetime(2026, 3, d, 9, 0, tzinfo=UTC)


def session_with(turns: int, compact_after: int | None = None, **kwargs: object) -> T:
    s = T(**kwargs)  # pyright: ignore[reportArgumentType]
    s.noise()
    for k in range(turns):
        if k == compact_after:
            s.compact(f"summary of {s.session}")
        s.prompt(f"{s.session} prompt {k}")
        s.tool("Bash", "ok", command=f"step {k}")
        s.text("done")
    return s


@pytest.fixture
def root(work: Path) -> Path:
    root = work / "projects"

    def write(project: str, s: T) -> None:
        s.write(root / project / f"{s.session}.jsonl")

    write("-work-alpha", session_with(5, compact_after=3, session="a1", start=day(2)))
    write("-work-alpha", session_with(2, session="a2", start=day(3)))
    write("-work-alpha", session_with(1, session="a3", start=day(4)))
    write("-work-beta", session_with(2, session="b1", cwd="/work/beta", entrypoint="claude-desktop", start=day(5)))
    write("-work-beta", session_with(2, session="b-sdk", cwd="/work/beta", entrypoint="sdk-cli", start=day(5)))
    write("-work-alpha", session_with(2, session="a-noep", entrypoint=None, start=day(5)))
    scratch = "/private/tmp/claude-501/-work-alpha/abc/scratchpad"
    write("-scratch", session_with(2, session="s1", cwd=scratch, start=day(5)))
    write("-work-gamma", session_with(1, session="g1", cwd="/work/gamma", start=day(1)))
    quiet = T(session="a-noprompt", start=day(5))
    quiet.noise()
    quiet.peer("a peer message only")
    quiet.text("reply")
    write("-work-alpha", quiet)
    session_with(2, session="agent-x", start=day(5)).write(root / "-work-alpha" / "a1" / "subagents" / "agent-x.jsonl")
    return root


def strata(first: list[int], pre: list[int], post: list[int]) -> dict[str, list[int]]:
    return {r.STRATUM_FIRST: first, r.STRATUM_PRE: pre, r.STRATUM_POST: post}


def rows(sample: list[r.SampledTurn]) -> list[tuple[str, int, str, float, float, float]]:
    return [(s.session_id, s.turn, s.stratum, s.session_probability, s.turn_probability, s.probability) for s in sample]


def test_the_corpus_keeps_interactive_sessions_with_turns(root: Path) -> None:
    found = r.corpus(root)
    assert [(c.session_id, c.project, c.strata) for c in found] == [
        ("a1", "alpha", strata([0], [1, 2], [3, 4])),
        ("a2", "alpha", strata([0], [1], [])),
        ("a3", "alpha", strata([0], [], [])),
        ("b1", "beta", strata([0], [1], [])),
        ("g1", "gamma", strata([0], [], [])),
    ]
    assert found[0].path == root / "-work-alpha" / "a1.jsonl"
    assert [c.session_id for c in r.corpus(root, since=day(2))] == ["a1", "a2", "a3", "b1"]
    assert [c.session_id for c in r.corpus(root, until=day(4))] == ["a1", "a2", "g1"]
    named = [root / "-work-beta" / "b-sdk.jsonl", root / "-work-alpha" / "a2.jsonl", root / "-work-beta" / "b1.jsonl"]
    assert [c.session_id for c in r.corpus(root, paths=named)] == ["a2", "b1"]


def test_sampling_groups_projects_by_resolved_name_ignoring_case(root: Path) -> None:
    renamed = {"b1": "alpha", "g1": "Alpha"}
    resolved = r.corpus(root, resolve=lambda sid, cwd: renamed.get(sid) or t.offline_resolver(sid, cwd))
    assert dict(Counter(s.project for s in r.sample(resolved, 10, {r.STRATUM_FIRST: 1}, seed=1))) == {"alpha": 5}


def test_sizes_above_the_population_take_every_turn(root: Path) -> None:
    every = r.sample(r.corpus(root), sessions_per_project=10, turns_per_stratum=FULL, seed=7)
    assert all(row[3:] == (1.0, 1.0, 1.0) for row in rows(every))
    assert len(every) == 11


def test_a_sample_is_seeded_and_stratified(root: Path) -> None:
    found = r.corpus(root)
    one_each = {r.STRATUM_FIRST: 1, r.STRATUM_PRE: 1, r.STRATUM_POST: 1}
    drawn = r.sample(found, sessions_per_project=2, turns_per_stratum=one_each, seed=7)
    assert rows(drawn) == rows(r.sample(found, 2, one_each, seed=7))
    by_project: dict[str, set[str]] = {}
    for s in drawn:
        by_project.setdefault(s.project, set()).add(s.session_id)
    assert {p: len(ids) for p, ids in by_project.items()} == {"alpha": 2, "beta": 1, "gamma": 1}
    population = {c.session_id: c.strata for c in found}
    for s in drawn:
        assert s.turn in population[s.session_id][s.stratum]
        assert s.probability == s.session_probability * s.turn_probability
    draws = {
        frozenset(s.session_id for s in r.sample(found, 2, one_each, seed) if s.project == "alpha")
        for seed in range(20)
    }
    assert len(draws) > 1


@pytest.mark.parametrize(("per_project", "sizes"), [(0, FULL), (2, {r.STRATUM_PRE: -1}), (2, {"late": 1})])
def test_bad_sample_sizes_are_errors(root: Path, per_project: int, sizes: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        r.sample(r.corpus(root), per_project, sizes, seed=1)


# --- the split into halves ----------------------------------------------------------


def test_the_split_keeps_every_stratum_in_both_halves_and_each_session_in_one() -> None:
    sessions = {
        "s1": ["first", "pre-compaction"],
        "s2": ["first", "pre-compaction", "post-compaction"],
        "s3": ["first"],
        "s4": ["first", "post-compaction"],
        "s5": ["first", "pre-compaction"],
        "s6": ["first"],
        "s7": ["first", "pre-compaction"],
    }
    half = r.split(sessions, seed=3)
    assert set(half) == set(sessions) and set(half.values()) == set(r.HALVES)
    for stratum in r.STRATA:
        assert {half[s] for s, strata in sessions.items() if stratum in strata} == set(r.HALVES)
    assert half == r.split(sessions, seed=3)
    sizes = Counter(half.values())
    assert abs(sizes[r.TUNING] - sizes[r.REPORT]) <= 1


def test_the_split_changes_with_the_seed() -> None:
    sessions = {f"s{n}": ["first", "pre-compaction"] for n in range(8)}
    assert len({tuple(sorted(r.split(sessions, seed).items())) for seed in range(10)}) > 1


def test_a_stratum_only_one_session_has_is_refused() -> None:
    with pytest.raises(ValueError, match="only one session has a post-compaction turn"):
        r.split({"s1": ["first", "post-compaction"], "s2": ["first"]}, seed=1)
