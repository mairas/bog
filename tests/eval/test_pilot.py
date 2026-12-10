"""The extraction pilot: a time-stratified sample of transcript spans outside
full-1's report half, extracted per model into scratch stores, graded by a
judge, and reported with the history run's extrapolation."""

from __future__ import annotations

import json
import shutil
import signal
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from bog import config, state
from bog.eval import pilot as p
from bog.eval import replay as r
from bog.eval.__main__ import EXIT_ABORT, EXIT_FAILED, EXIT_OK, EXIT_USAGE, main
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.conftest import NOW, StubClaude
from tests.eval.builder import START, T
from tests.test_context import repo

SESSIONS = 8
UUIDS_PER_SESSION = 1000
QUOTA: dict[str, object] = {"result": "usage limit reached", "is_error": True, "exit": 1}
SECRET_PROMPT = "question about the bilge on my-boat.local"
LIVE_TITLE = "Zulu yankee xray"


@dataclass
class Setup:
    work: Path
    runs: Path
    projects: Path
    live: Path
    turns: Path
    config: Path
    live_memory: Memory

    def args(self, *more: str) -> list[str]:
        return ["--runs", str(self.runs), *more]


def write_session(s: Setup, k: int, prompts: int = 1, cwd: Path | None = None) -> Path:
    t = T(cwd=str(cwd or s.work / "alpha"), session=f"s{k}", start=START + timedelta(days=k))
    # Entry uuids are unique across sessions, as Claude Code's are.
    t.n = k * UUIDS_PER_SESSION
    for j in range(prompts):
        t.prompt(f"{SECRET_PROMPT} {k}-{j}")
        t.text(f"answer {k}-{j}")
        t.tool("Bash", f"output {k}-{j}", command="ls")
    return t.write(s.projects / "-alpha" / f"s{k}.jsonl")


@pytest.fixture
def setup(work: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Setup]:
    monkeypatch.setenv("HOME", str(work / "home"))
    (work / "home").mkdir()
    (work / "alpha").mkdir()
    with Store(work / "live") as store:
        draft = Draft("learning", LIVE_TITLE, f"{LIVE_TITLE} summary", scope=("everywhere",), created=START)
        memory = store.save(draft, NOW)
    s = Setup(work, work / "runs", work / "projects", work / "live", work / "turns.jsonl", work / "config.toml", memory)
    for k in range(SESSIONS):
        write_session(s, k)
    # full-1's turns: four sessions, so its split has two in each half.
    lines = [
        json.dumps(
            {"session": f"s{k}", "path": f"/elsewhere/s{k}.jsonl", "turn": 0, "stratum": "first", "probability": 1}
        )
        for k in range(4)
    ]
    s.turns.write_text("\n".join(lines) + "\n")
    s.config.write_text("")
    yield s


def report_half(s: Setup, seed: int = 1) -> set[str]:
    halves = r.split({f"s{k}": ["first"] for k in range(4)}, seed)
    return {session for session, half in halves.items() if half == r.REPORT}


def new(s: Setup, run: str = "p1", *more: str) -> int:
    return main(
        s.args(
            "pilot-new",
            run,
            "--turns",
            str(s.turns),
            "--projects",
            str(s.projects),
            "--store",
            str(s.live),
            "--config",
            str(s.config),
            "--split-seed",
            "1",
            *more,
        )
    )


def go(s: Setup, run: str = "p1", *more: str) -> int:
    return main(s.args("pilot", run, *more))


def opened(s: Setup, run: str = "p1") -> p.Pilot:
    return p.Pilot.open(s.runs, run)


def ids(span: p.SampledSpan, *entries: int) -> list[str]:
    """The uuids of a one-prompt session's entries: 1 its prompt, 2 the reply, 3 the call, 4 the result."""
    return [f"e{int(span.session[1:]) * UUIDS_PER_SESSION + n}" for n in entries]


def first_prompt(span: p.SampledSpan) -> str:
    """The uuid of the prompt a sampled span starts at."""
    uuids = [json.loads(line)["uuid"] for line in Path(span.path).read_text().splitlines()]
    return uuids[0 if span.after is None else uuids.index(span.after) + 1]


def lesson(title: str, cites: list[str]) -> dict[str, object]:
    return {"kind": "learning", "title": title, "summary": title, "body": "", "scope": [], "tags": [], "cites": cites}


def drafted(*lessons: dict[str, object]) -> str:
    return json.dumps({"lessons": list(lessons)})


NEW = json.dumps({"verdict": "new", "ids": []})


def verdicts(*failing: str) -> str:
    return json.dumps(
        {c: {"pass": c not in failing, "reason": "because"} for c in ("true", "cited", "lesson", "novel", "scope")}
    )


def tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {str(f.relative_to(root)): (f.read_bytes(), f.stat().st_mtime_ns) for f in root.rglob("*") if f.is_file()}


# --- sampling -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(1, 9))
def test_a_sample_never_holds_a_session_of_full_1s_report_half(setup: Setup, seed: int) -> None:
    assert new(setup, "p1", "--seed", str(seed), "--spans", str(SESSIONS)) == EXIT_OK
    pilot = opened(setup)
    sampled = {span.session for span in pilot.manifest.sample}
    assert sampled == {f"s{k}" for k in range(SESSIONS)} - report_half(setup)
    assert pilot.manifest.excluded == 2


def test_the_split_seed_names_the_report_half(setup: Setup) -> None:
    seed = next(n for n in range(2, 50) if report_half(setup, n) != report_half(setup))
    assert new(setup, "p1", "--split-seed", str(seed), "--spans", str(SESSIONS)) == EXIT_OK
    assert not {span.session for span in opened(setup).manifest.sample} & report_half(setup, seed)


def test_the_manifest_records_the_split_seed_and_the_sessions_left_out(setup: Setup) -> None:
    seed = next(n for n in range(2, 50) if report_half(setup, n) != report_half(setup))
    assert new(setup, "p1", "--split-seed", str(seed)) == EXIT_OK
    manifest = opened(setup).manifest
    assert (manifest.split_seed, manifest.report_half) == (seed, sorted(report_half(setup, seed)))


def test_pilot_new_needs_the_split_seed(setup: Setup, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        main(setup.args("pilot-new", "p1", "--turns", str(setup.turns), "--config", str(setup.config)))
    assert refused.value.code == EXIT_USAGE and "--split-seed" in capsys.readouterr().err
    assert not setup.runs.exists()


def test_sampling_is_deterministic_per_seed(setup: Setup) -> None:
    for k in range(SESSIONS, SESSIONS + 6):
        write_session(setup, k, prompts=3)
    assert new(setup, "a", "--seed", "7", "--spans", "5") == EXIT_OK
    assert new(setup, "b", "--seed", "7", "--spans", "5") == EXIT_OK
    assert opened(setup, "a").manifest.sample == opened(setup, "b").manifest.sample
    others: list[list[p.SampledSpan]] = []
    for seed in range(8, 14):
        assert new(setup, f"c{seed}", "--seed", str(seed), "--spans", "5") == EXIT_OK
        others.append(opened(setup, f"c{seed}").manifest.sample)
    assert any(sample != opened(setup, "a").manifest.sample for sample in others)


def test_the_sample_is_stratified_by_time(setup: Setup) -> None:
    assert new(setup, "p1", "--spans", "3", "--buckets", "3") == EXIT_OK
    sample = opened(setup).manifest.sample
    assert [span.bucket for span in sample] == [0, 1, 2]
    times = [span.first_at for span in sample]
    assert times == sorted(times)
    # Six sessions outside the report half, two to a bucket: the first and last are apart.
    days = {datetime.fromisoformat(t.replace("Z", "+00:00")).date() for t in times}
    assert len(days) == 3


def test_spans_start_at_prompts_inside_sessions_not_only_at_their_openings(setup: Setup) -> None:
    for k in range(SESSIONS, SESSIONS + 6):
        write_session(setup, k, prompts=4)
    assert new(setup, "p1", "--spans", "10", "--buckets", "2") == EXIT_OK
    sample = opened(setup).manifest.sample
    assert any(span.after is not None for span in sample)
    for span in sample:
        entries = [json.loads(line) for line in Path(span.path).read_text().splitlines()]
        uuids = [e["uuid"] for e in entries]
        first = entries[0] if span.after is None else entries[uuids.index(span.after) + 1]
        assert first["type"] == "user" and isinstance(first["message"]["content"], str)
    assert len({span.session for span in sample}) == len(sample)


def test_a_span_ends_at_the_configured_cap(setup: Setup) -> None:
    for k in range(SESSIONS, SESSIONS + 6):
        write_session(setup, k, prompts=4)
    setup.config.write_text("[extract]\nspan_chars = 1\n")
    assert new(setup, "p1", "--spans", "10") == EXIT_OK
    for span in opened(setup).manifest.sample:
        entries = [json.loads(line) for line in Path(span.path).read_text().splitlines()]
        uuids = [e["uuid"] for e in entries]
        start = 0 if span.after is None else uuids.index(span.after) + 1
        # One turn: a prompt, its reply, a call and its result.
        assert uuids.index(span.end) == start + 3


def test_non_interactive_transcripts_are_not_sampled_or_counted(setup: Setup) -> None:
    t = T(cwd=str(setup.work / "alpha"), session="sdk", entrypoint="sdk-cli", start=START)
    t.prompt("from a script")
    t.text("done")
    t.write(setup.projects / "-alpha" / "sdk.jsonl")
    assert new(setup, "p1", "--spans", str(SESSIONS + 1)) == EXIT_OK
    pilot = opened(setup)
    assert "sdk" not in {span.session for span in pilot.manifest.sample}
    assert (pilot.manifest.eligible, pilot.manifest.history[p.TRANSCRIPTS].spans) == (SESSIONS, SESSIONS)


def test_the_history_counts_every_eligible_span_report_half_included(setup: Setup) -> None:
    write_session(setup, SESSIONS, prompts=3)
    setup.config.write_text("[extract]\nspan_chars = 1\n")
    assert new(setup, "p1") == EXIT_OK
    history = opened(setup).manifest.history[p.TRANSCRIPTS]
    assert (history.transcripts, history.spans) == (SESSIONS + 1, SESSIONS + 3)


@contextmanager
def within(seconds: int) -> Generator[None]:
    """Fail rather than hang: a loop that never ends raises here."""

    def expired(signum: int, frame: object) -> None:
        raise TimeoutError(f"still running after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def twice_written() -> tuple[T, str, str]:
    """A session whose last prompt and its hook context are each written
    twice; with that prompt's uuid and the uuid of the entry before it."""
    t = T(cwd="/work/alpha", session="dup")
    t.prompt("first question")
    before = cast(str, t.text("first answer")["uuid"])
    prompt = cast(str, t.prompt_twice("second question", "injected context")["uuid"])
    return t, prompt, before


def test_the_history_count_ends_on_a_session_ending_in_an_entry_written_twice() -> None:
    t, prompt, _ = twice_written()
    with within(5):
        spans = p.history_spans(t.entries, config.Config(), NOW)
    assert [span.end for span in spans] == [prompt]


def test_a_prompt_written_twice_is_one_start_after_the_entry_before_it() -> None:
    t, prompt, before = twice_written()
    found = p.starts(Path("dup.jsonl"), t.entries)
    assert [(start.uuid, start.after) for start in found if start.uuid == prompt] == [(prompt, before)]


# --- extraction, grading and the report -------------------------------------------------


ADMIN = ["repo:example-org/admin", "dir:~/w/admin"]
BOAT_OPS = ["repo:example-org/boat-ops", "dir:~/w/boat-ops"]


def worked_elsewhere(s: Setup, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every session rewritten to run in the repo admin and edit a file in
    the repo boat-ops: the directory boat-ops is in."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test Author")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")
    w = s.work / "home" / "w"
    for name in ("admin", "boat-ops"):
        (repo(w / name, origin=f"git@git.example:example-org/{name}.git") / "src").mkdir()
    for k in range(SESSIONS):
        t = T(cwd=str(w / "admin"), session=f"s{k}", start=START + timedelta(days=k))
        t.n = k * UUIDS_PER_SESSION
        t.prompt(f"{SECRET_PROMPT} {k}")
        t.tool("Edit", file_path=str(w / "boat-ops" / "src" / "relay.py"))
        t.text(f"answer {k}")
        t.write(s.projects / "-alpha" / f"s{k}.jsonl")
    return w / "boat-ops"


def test_a_sampled_span_records_the_repositories_it_worked_in_and_the_judge_is_told_them(
    setup: Setup, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = worked_elsewhere(setup, monkeypatch)
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "sonnet") == EXIT_OK
    (span,) = opened(setup).manifest.sample
    assert (span.scope, span.touched) == (ADMIN, [*ADMIN, *BOAT_OPS])
    # Grading reads the manifest's resolution, not the disk.
    shutil.rmtree(elsewhere)
    claude_stub.queue(drafted(lesson("alpha", [first_prompt(span)])), verdicts())
    assert go(setup) == EXIT_OK
    judged = cast(str, claude_stub.calls()[-1]["system"]).split("<session>\n")[1].split("</session>")[0]
    assert judged == (
        "The session's project: repo:example-org/admin, dir:~/w/admin\n"
        "Repositories the span worked in: repo:example-org/boat-ops, dir:~/w/boat-ops\n"
    )


def test_a_span_that_worked_only_in_its_own_directory_tells_the_judge_its_project_alone(
    setup: Setup, claude_stub: StubClaude
) -> None:
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "sonnet") == EXIT_OK
    (span,) = opened(setup).manifest.sample
    claude_stub.queue(drafted(lesson("alpha", [first_prompt(span)])), verdicts())
    assert go(setup) == EXIT_OK
    judged = cast(str, claude_stub.calls()[-1]["system"]).split("<session>\n")[1].split("</session>")[0]
    assert judged == f"The session's project: {', '.join(span.scope) or 'none'}\n"


def test_a_manifest_from_before_touched_scopes_loads_with_none(setup: Setup) -> None:
    assert new(setup, "p1", "--spans", "2", "--buckets", "2") == EXIT_OK
    path = opened(setup).dir / p.MANIFEST
    raw = json.loads(path.read_text())
    for span in raw["sample"]:
        del span["touched"]
    path.write_text(json.dumps(raw))
    sample = opened(setup).manifest.sample
    assert len(sample) == 2 and all(span.touched == [] for span in sample)


def run_happy_path(setup: Setup, claude_stub: StubClaude, *more: str) -> int:
    assert new(setup, "p1", "--spans", "2", "--buckets", "2", *more) == EXIT_OK
    a, b = opened(setup).manifest.sample
    claude_stub.queue(
        # sonnet: one lesson, then two (the second reconciled against the first)
        drafted(lesson("alpha", ids(a, 1))),
        drafted(lesson("bravo", ids(b, 4)), lesson("charlie", ids(b, 2))),
        NEW,
        # haiku: nothing, then one
        drafted(),
        drafted(lesson("delta", ids(b, 2))),
        # the judge, sonnet's memories then haiku's
        verdicts("cited"),
        verdicts("lesson"),
        verdicts("novel", "scope"),
        verdicts(),
    )
    return go(setup)


def test_a_graded_sample_yields_per_criterion_rates_per_model(
    setup: Setup, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_happy_path(setup, claude_stub) == EXIT_OK
    assert len(claude_stub.calls()) == 9
    report = p.build_report(opened(setup), "opus", "high")
    sonnet, haiku = report.models["sonnet"], report.models["haiku"]
    assert (sonnet.spans, sonnet.lessons, sonnet.calls) == (2, 3, 3)
    assert {c: sonnet.passed[c] for c in sonnet.passed} == {"true": 3, "cited": 2, "lesson": 2, "novel": 2, "scope": 2}
    assert (sonnet.graded, sonnet.all_but_cited, sonnet.all_passed) == (3, 1, 0)
    assert sonnet.provenance == {"user": 1, "tool": 1, "session": 1}
    assert (haiku.spans, haiku.lessons, haiku.calls, haiku.graded, haiku.all_passed) == (2, 1, 2, 1, 1)
    assert haiku.provenance == {"session": 1}
    assert sonnet.rate("lesson") == pytest.approx(2 / 3) and haiku.rate("lesson") == 1
    assert sonnet.overall == 0 and haiku.overall == 1
    assert sonnet.seconds > 0
    out = capsys.readouterr().out
    text = (opened(setup).dir / p.REPORT_FILE).read_text()
    for shown in (out, text):
        assert SECRET_PROMPT not in shown and "alpha" not in shown.replace("p1", "") and "because" not in shown
    assert "sonnet" in text and "haiku" in text and "67%" in text
    assert "| all but cited | 1/3 (33%) | 1/1 (100%) |" in text and "| all five | 0/3 (0%) | 1/1 (100%) |" in text
    assert "correct" not in text and "all four" not in text
    assert stat.S_IMODE((opened(setup).dir / p.REPORT_FILE).stat().st_mode) == 0o600


def test_grades_under_the_old_judge_prompt_are_left_out_of_the_report(setup: Setup, claude_stub: StubClaude) -> None:
    assert run_happy_path(setup, claude_stub) == EXIT_OK
    before = p.build_report(opened(setup), "opus", "high").models
    grades = opened(setup).dir / p.GRADES
    old: list[str] = []
    for line in grades.read_text().splitlines():
        record = json.loads(line)
        record["prompt_version"] = "extract-grade-1"
        record["criteria"] = {c: {"passed": False, "reason": "old"} for c in ("correct", "lesson", "novel", "scope")}
        old.append(json.dumps(record))
    grades.write_text("\n".join(old) + "\n" + grades.read_text())
    assert p.build_report(opened(setup), "opus", "high").models == before


def test_a_span_with_zero_lessons_counts_in_lessons_per_span(setup: Setup, claude_stub: StubClaude) -> None:
    assert run_happy_path(setup, claude_stub) == EXIT_OK
    haiku = p.build_report(opened(setup), "opus", "high").models["haiku"]
    assert (haiku.lessons_per_span, haiku.calls_per_span) == (0.5, 1)


def test_the_extrapolation_is_the_per_span_figures_times_the_history_span_count(
    setup: Setup, claude_stub: StubClaude
) -> None:
    long = f"s{SESSIONS}"
    write_session(setup, SESSIONS, prompts=3)
    setup.config.write_text("[extract]\nspan_chars = 1\n")
    # The three-span session is in the report half: counted, never sampled.
    listed = {s: ["first"] for s in ("s0", "s1", "s2", long)}
    setup.turns.write_text(
        "".join(
            json.dumps({"session": s, "path": f"/elsewhere/{s}.jsonl", "turn": 0, "stratum": "first", "probability": 1})
            + "\n"
            for s in listed
        )
    )
    seed = next(n for n in range(1, 50) if r.split(listed, n)[long] == r.REPORT)
    assert run_happy_path(setup, claude_stub, "--split-seed", str(seed)) == EXIT_OK
    report = p.build_report(opened(setup), "opus", "high")
    spans = report.history[p.TRANSCRIPTS].spans
    assert spans == SESSIONS + 3
    for figures in report.models.values():
        calls, seconds = report.extrapolated(figures, p.TRANSCRIPTS)
        per_call, per_second = figures.calls_per_span, figures.seconds_per_span
        assert per_call is not None and per_second is not None
        assert calls == pytest.approx(per_call * spans)
        assert seconds == pytest.approx(per_second * spans)
    assert report.extrapolated(report.models["sonnet"], p.TRANSCRIPTS)[0] == pytest.approx(1.5 * spans)


def test_a_span_starting_mid_session_is_extracted_and_graded_from_its_own_turn(
    setup: Setup, claude_stub: StubClaude
) -> None:
    for k in range(SESSIONS):
        write_session(setup, k, prompts=3)
    setup.config.write_text("[extract]\nspan_chars = 1\n")
    run = next(
        f"p{seed}"
        for seed in range(1, 50)
        if new(setup, f"p{seed}", "--seed", str(seed), "--spans", "1", "--buckets", "1", "--models", "sonnet")
        == EXIT_OK
        and opened(setup, f"p{seed}").manifest.sample[0].after is not None
    )
    (span,) = opened(setup, run).manifest.sample
    entries = {e["uuid"]: e for e in map(json.loads, Path(span.path).read_text().splitlines())}
    prompt = first_prompt(span)
    asked = cast(str, entries[prompt]["message"]["content"])
    others = [
        e["message"]["content"]
        for e in entries.values()
        if isinstance(e["message"]["content"], str) and e["uuid"] != prompt
    ]
    claude_stub.queue(drafted(lesson("alpha", [prompt])), verdicts())
    assert go(setup, run) == EXIT_OK
    draft_call, judge_call = claude_stub.calls()
    draft, judge = cast(str, draft_call["stdin"]), cast(str, judge_call["stdin"])
    assert asked in draft and not any(other in draft for other in others)
    judged = cast(str, judge_call["system"]).split("<span>\n")[1].split("</span>")[0]
    assert asked in judged and not any(other in judged for other in others)
    assert judge.split("<cited>")[1].split("</cited>")[0].split() == [prompt]
    pilot = opened(setup, run)
    with Store(pilot.scratch("sonnet")) as store:
        (memory,) = [m for m in store.memories() if m.layer == "extracted"]
    assert memory.source["span_end"] == span.end
    figures = p.build_report(pilot, "opus", "high").models["sonnet"]
    assert (figures.spans, figures.lessons, figures.graded, figures.all_passed) == (1, 1, 1, 1)


def test_an_abort_mid_pilot_resumes_without_re_extracting_or_regrading(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup, "p1", "--spans", "2", "--buckets", "2", "--models", "sonnet") == EXIT_OK
    first, second = opened(setup).manifest.sample
    claude_stub.queue(drafted(lesson("alpha", ids(first, 1))), QUOTA)
    assert go(setup) == EXIT_ABORT
    claude_stub.queue(drafted(lesson("bravo", ids(second, 2))), verdicts(), QUOTA)
    assert go(setup) == EXIT_ABORT
    resumed = cast(str, claude_stub.calls()[0]["stdin"])
    assert f"answer {second.session[1:]}-0" in resumed and f"answer {first.session[1:]}-0" not in resumed
    claude_stub.queue(verdicts("scope"))
    assert go(setup) == EXIT_OK
    assert len(claude_stub.calls()) == 1
    pilot = opened(setup)
    with Store(pilot.scratch("sonnet")) as store:
        titles = sorted(m.title for m in store.memories() if m.layer == "extracted")
    assert titles == ["alpha", "bravo"]
    figures = p.build_report(pilot, "opus", "high").models["sonnet"]
    assert (figures.spans, figures.lessons, figures.graded, figures.all_passed) == (2, 2, 2, 1)


def test_a_failed_reply_is_recorded_and_the_run_goes_on(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup, "p1", "--spans", "2", "--buckets", "2", "--models", "sonnet") == EXIT_OK
    _, second = opened(setup).manifest.sample
    claude_stub.queue("not json", "still not json", drafted(lesson("alpha", ids(second, 1))), verdicts())
    assert go(setup) == EXIT_FAILED
    figures = p.build_report(opened(setup), "opus", "high").models["sonnet"]
    assert (figures.spans, figures.failed, figures.lessons, figures.graded) == (2, 1, 1, 1)
    claude_stub.queue()
    assert go(setup) == EXIT_FAILED
    assert claude_stub.calls() == []


def test_a_failed_grade_is_counted_apart_from_the_rates_and_fails_the_run(
    setup: Setup, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "sonnet") == EXIT_OK
    (span,) = opened(setup).manifest.sample
    claude_stub.queue(
        drafted(lesson("alpha", ids(span, 1)), lesson("bravo", ids(span, 2))),
        NEW,
        "not json",
        "still not json",
        verdicts("lesson"),
    )
    assert go(setup) == EXIT_FAILED
    assert "0 spans and 1 grades failed" in capsys.readouterr().out
    figures = p.build_report(opened(setup), "opus", "high").models["sonnet"]
    assert (figures.lessons, figures.graded, figures.grade_failed, figures.failed) == (2, 1, 1, 0)
    assert (figures.rate("true"), figures.rate("lesson"), figures.overall) == (1, 0, 0)
    text = (opened(setup).dir / p.REPORT_FILE).read_text()
    assert "| grades failed | 1 |" in text and "| all five | 0/1 (0%) |" in text
    claude_stub.queue()
    assert go(setup) == EXIT_FAILED
    assert claude_stub.calls() == []


def test_the_live_store_is_untouched_and_each_scratch_store_starts_from_its_memories(
    setup: Setup, claude_stub: StubClaude
) -> None:
    before = tree(setup.live)
    assert new(setup, "p1", "--spans", "1", "--buckets", "1") == EXIT_OK
    (span,) = opened(setup).manifest.sample
    found = drafted(lesson(LIVE_TITLE, ids(span, 1)))
    claude_stub.queue(found, NEW, found, NEW, verdicts(), verdicts())
    assert go(setup) == EXIT_OK
    assert tree(setup.live) == before
    reconciles = [cast(str, c["stdin"]) for c in claude_stub.calls() if "<candidates>" in cast(str, c["stdin"])]
    assert len(reconciles) == 2 and all(f"bog:{setup.live_memory.id}" in m for m in reconciles)
    pilot = opened(setup)
    for model in ("sonnet", "haiku"):
        root = pilot.scratch(model)
        assert root.is_relative_to(pilot.dir)
        with Store(root) as store:
            assert store.get(setup.live_memory.id) is not None
        assert any((root / "state" / "sessions").rglob(state.SPAN_FILE))
    assert not (setup.live / "state" / "sessions").exists()


def test_each_model_extracts_with_its_own_model(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "haiku", "sonnet") == EXIT_OK
    claude_stub.queue(drafted(), drafted())
    assert go(setup, "p1", "--judge-model", "opus") == EXIT_OK
    models = [cast(list[str], c["argv"]) for c in claude_stub.calls()]
    assert [argv[argv.index("--model") + 1] for argv in models] == ["haiku", "sonnet"]


def test_a_span_extracted_before_its_record_was_lost_is_not_extracted_again(
    setup: Setup, claude_stub: StubClaude
) -> None:
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "sonnet") == EXIT_OK
    pilot = opened(setup)
    (span,) = pilot.manifest.sample
    with Store(pilot.scratch("sonnet")) as store:
        source: dict[str, str | tuple[str, ...]] = {
            "type": "extracted",
            "session": span.session,
            "span_end": span.end,
            "provenance": "user",
            "cites": tuple(ids(span, 1)),
        }
        memory = store.save(Draft("learning", "alpha", "alpha", scope=("everywhere",), source=source), NOW)
    state.save_span(pilot.scratch("sonnet"), span.session, state.SpanState(through=span.end))
    claude_stub.queue(verdicts())
    assert go(setup) == EXIT_OK
    (judged,) = claude_stub.calls()
    assert f'id="bog:{memory.id}"' in cast(str, judged["stdin"])
    figures = p.build_report(opened(setup), "opus", "high").models["sonnet"]
    assert (figures.spans, figures.measured, figures.unrecorded, figures.lessons, figures.graded) == (1, 0, 1, 1, 1)


def test_a_span_killed_between_its_writes_and_its_watermark_is_not_extracted_again(
    setup: Setup, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in range(SESSIONS):
        write_session(setup, k, prompts=2)
    setup.config.write_text("[extract]\nspan_chars = 1\n")
    assert new(setup, "p1", "--spans", "1", "--buckets", "1", "--models", "sonnet") == EXIT_OK
    (span,) = opened(setup).manifest.sample
    save_span = state.save_span

    def killed(root: Path, session: str, span_state: state.SpanState) -> None:
        if span_state.through == span.end:
            raise KeyboardInterrupt
        save_span(root, session, span_state)

    monkeypatch.setattr(state, "save_span", killed)
    claude_stub.queue(drafted(lesson("alpha", [first_prompt(span)])))
    with pytest.raises(KeyboardInterrupt):
        go(setup)
    monkeypatch.setattr(state, "save_span", save_span)
    claude_stub.queue(verdicts())
    assert go(setup) == EXIT_OK
    (judged,) = claude_stub.calls()
    assert "<memory" in cast(str, judged["stdin"])
    figures = p.build_report(opened(setup), "opus", "high").models["sonnet"]
    assert (figures.spans, figures.unrecorded, figures.lessons, figures.graded) == (1, 1, 1, 1)


# --- the command line -------------------------------------------------------------------


def test_pilot_new_names_figures_only(setup: Setup, capsys: pytest.CaptureFixture[str]) -> None:
    assert new(setup, "p1", "--spans", "3") == EXIT_OK
    out = capsys.readouterr().out
    assert "3 spans" in out and SECRET_PROMPT not in out and "s1" not in out
    assert stat.S_IMODE((opened(setup).dir / p.MANIFEST).stat().st_mode) == 0o600
    for directory in (opened(setup).dir / p.STORES, opened(setup).scratch("sonnet")):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_a_pilot_new_killed_mid_copy_leaves_no_run_and_blocks_no_later_one(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    building: list[tuple[Path, int]] = []

    def killed(source: Path, target: Path) -> None:
        directory = target.parents[2]
        building.append((directory, stat.S_IMODE(directory.stat().st_mode)))
        raise KeyboardInterrupt

    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(p.shutil, "copytree", killed)
        new(setup)
    ((temporary, mode),) = building
    assert temporary.parent == setup.runs and temporary.name != "p1" and mode == 0o700
    assert not (setup.runs / "p1").exists()
    # A kill the cleanup did not see leaves the directory behind.
    temporary.mkdir(mode=0o700)
    assert new(setup) == EXIT_OK
    assert opened(setup).manifest.sample and temporary.is_dir()


def test_usage_errors(setup: Setup, capsys: pytest.CaptureFixture[str]) -> None:
    assert go(setup, "nope") == EXIT_USAGE
    assert new(setup, "p1") == EXIT_OK
    assert new(setup, "p1") == EXIT_USAGE
    assert new(setup, "p2", "--models", "../x") == EXIT_USAGE
    with pytest.raises(SystemExit) as refused:
        new(setup, "p3", "--spans", "0")
    assert refused.value.code == EXIT_USAGE
    missing = replace(setup, live=setup.work / "absent")
    assert new(missing, "p4") == EXIT_USAGE
    assert "error" in capsys.readouterr().err
