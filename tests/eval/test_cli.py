from __future__ import annotations

import json
import shutil
import stat
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from bog.context import Context
from bog.eval import replay as r
from bog.eval.__main__ import EXIT_ABORT, EXIT_OK, EXIT_USAGE, main
from bog.eval.run import MANIFEST, Run, UsageError
from bog.eval.store_adapter import Adapter
from bog.importer import import_file
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.conftest import NOW, StubClaude
from tests.eval.builder import START, T, stamp
from tests.test_context import repo

SECRET_PROMPT = "pump gasket leaking on my-boat.local"
TITLE = "Pump gasket torque on the widget"
SOURCE_KEY, EXTERNAL_ID = "legacy_id", "1412"


class Setup:
    def __init__(self, work: Path) -> None:
        self.work = work
        self.runs = work / "runs"
        self.store_dir = work / "store"
        self.turns = work / "turns.jsonl"
        self.instructions = work / "instructions.json"
        self.latency = work / "latency.jsonl"
        self.config = work / "config.toml"
        self.priors = work / "priors.jsonl"
        self.memory: Memory | None = None

    def args(self, *more: str) -> list[str]:
        return ["--runs", str(self.runs), *more]


@pytest.fixture
def setup(work: Path) -> Iterator[Setup]:
    s = Setup(work)
    project = work / "alpha"
    project.mkdir()
    lines: list[str] = []
    pinned: dict[str, list[dict[str, str]]] = {}
    for k, session in enumerate(("s1", "s2")):
        t = T(cwd=str(project), session=session, start=START + timedelta(hours=k))
        t.prompt(SECRET_PROMPT)
        t.tool("Bash", "output", command="make test")
        path = t.write(work / "sessions" / f"{session}.jsonl")
        lines.append(
            json.dumps({"session": session, "path": str(path), "turn": 0, "stratum": "first", "probability": 0.5})
        )
        pinned[session] = [{"path": "/pinned/CLAUDE.md", "text": "RULES"}]
    s.turns.write_text("\n".join(lines) + "\n")
    s.instructions.write_text(json.dumps(pinned))
    s.latency.write_text('{"model": "haiku", "seconds": 3}\n')
    record = {
        "kind": "learning",
        "title": TITLE,
        "body": TITLE,
        "scope": ["everywhere"],
        "created": (START - timedelta(days=3)).isoformat(),
        "source": {SOURCE_KEY: EXTERNAL_ID},
    }
    exported = work / "export.jsonl"
    exported.write_text(json.dumps(record) + "\n")
    with Store(s.store_dir) as store:
        import_file(store, exported, NOW)
        (s.memory,) = Adapter(store).everything()
    # Another system showed the memory to s1 before its prompt.
    s.priors.write_text(json.dumps({"session": "s1", "time": stamp(START), "id": EXTERNAL_ID}) + "\n")
    yield s


def new(s: Setup, *more: str) -> int:
    return main(
        s.args(
            "new",
            "r1",
            "--store",
            str(s.store_dir),
            "--turns",
            str(s.turns),
            "--instructions",
            str(s.instructions),
            "--config",
            str(s.config),
            *more,
        )
    )


def shortlist(*ids: int) -> str:
    return json.dumps({"shortlist": [{"id": i, "reason": "r"} for i in ids]})


def grade(memory: Memory, value: int, step: int | None) -> str:
    entry = {
        "id": memory.id,
        "topicality": "t",
        "validity": "v",
        "novelty": "n",
        "grade": value,
        "stale_or_misleading": False,
        "earliest_step": step,
    }
    return json.dumps({"grades": [entry]})


def modes(root: Path) -> set[str]:
    return {oct(stat.S_IMODE(p.stat().st_mode)) for p in [root, *root.rglob("*")]}


def test_a_run_end_to_end(setup: Setup, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]) -> None:
    memory = setup.memory
    assert memory is not None
    assert new(setup, "--priors", str(setup.priors), "--source-key", SOURCE_KEY) == EXIT_OK
    run = Run.open(setup.runs, "r1")
    assert sorted(run.manifest.halves.values()) == ["report", "tuning"]
    assert run.manifest.scopes["s1"] == run.manifest.scopes["s2"]

    claude_stub.queue(shortlist(memory.id), grade(memory, 2, 0), shortlist())
    assert main(setup.args("judge", "r1")) == EXIT_OK
    calls = claude_stub.calls()
    assert len(calls) == 3
    assert "RULES" in str(calls[0]["system"]) and "my-boat.local" in str(calls[0]["stdin"])

    claude_stub.queue(grade(memory, 0, None))
    assert (
        main(
            setup.args(
                "inject",
                "r1",
                "--variant",
                "sync5",
                "--mode",
                "sync",
                "--latency",
                str(setup.latency),
                "--half",
                "all",
                "--no-session-start",
            )
        )
        == EXIT_OK
    )
    assert len(claude_stub.calls()) == 1, "the memory delivered where the judge did not grade it gets its own grade"

    assert main(setup.args("report", "r1", "--half", "all")) == EXIT_OK
    report = (run.dir / "report-all.md").read_text()
    assert "Seen without bog (the baseline's reach): 100.0% [100.0%, 100.0%] (1/1)." in report
    (row,) = [line for line in report.splitlines() if line.startswith("| 1 | sync5 |")]
    cells = [c.strip() for c in row.strip("|").split("|")]
    head = ["rank", "variant", "turns", "reach", "vs baseline", "unseen in time", "precision", "duplicates"]
    found = dict(
        zip([*head, "during", "tokens/turn", "calls/turn", "false alarms", "in time by arm"], cells, strict=True)
    )
    assert found["turns"] == "2"
    assert found["reach"] == "100.0% [100.0%, 100.0%] (1/1)"
    assert found["vs baseline"] == "+0.0 pp", "the prior exposure had the memory seen already"
    assert found["unseen in time"] == "-"
    assert found["precision"].startswith("50.0%") and found["precision"].endswith("(1/2)")
    assert found["duplicates"].startswith("50.0%") and found["duplicates"].endswith("(1/2)")
    assert (found["during"], found["calls/turn"]) == ("0", "0.0")
    assert found["false alarms"] == "100.0% [100.0%, 100.0%] (1/1)"
    assert found["in time by arm"] == "sync 1"

    out = capsys.readouterr()
    for text in (out.out, out.err, report):
        assert TITLE not in text and "my-boat.local" not in text and "pump gasket" not in text
    assert modes(setup.runs) <= {"0o700", "0o600"}


def test_inject_refuses_a_variant_name_with_other_settings(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup) == EXIT_OK
    claude_stub.queue()
    base = ["inject", "r1", "--variant", "v", "--mode", "sync", "--latency", str(setup.latency), "--half", "all"]
    assert main(setup.args(*base)) == EXIT_OK
    assert main(setup.args(*base, "--cap", "2")) == EXIT_USAGE
    setup.latency.write_text('{"model": "haiku", "seconds": 30}\n')
    assert main(setup.args(*base)) == EXIT_USAGE, "another latency file would mix two distributions"


def test_inject_resumes_a_variant_with_the_same_settings(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup) == EXIT_OK
    claude_stub.queue()
    inject = ["inject", "r1", "--variant", "v", "--mode", "sync", "--latency", str(setup.latency), "--half", "all"]
    assert main(setup.args(*inject)) == EXIT_OK
    assert main(setup.args(*inject)) == EXIT_OK


def test_inject_resumes_records_made_with_no_subagents(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup) == EXIT_OK
    claude_stub.queue()
    inject = ["inject", "r1", "--variant", "v", "--mode", "sync", "--latency", str(setup.latency), "--half", "all"]
    assert main(setup.args(*inject)) == EXIT_OK
    path = Run.open(setup.runs, "r1").inject_path("v")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        record["settings"]["subagents"] = []
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert main(setup.args(*inject)) == EXIT_OK, "the replay never reads subagents"


def test_inject_replays_with_no_requery_unless_asked(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup) == EXIT_OK
    claude_stub.queue()
    inject = ["inject", "r1", "--variant", "v", "--mode", "sync", "--latency", str(setup.latency), "--half", "all"]
    assert main(setup.args(*inject)) == EXIT_OK
    lines = Run.open(setup.runs, "r1").inject_path("v").read_text().splitlines()
    assert lines
    assert all(json.loads(line)["settings"]["requery_every"] is None for line in lines)


def test_a_quota_failure_stops_the_run(setup: Setup, claude_stub: StubClaude) -> None:
    assert new(setup) == EXIT_OK
    claude_stub.queue({"result": "limited", "is_error": True, "exit": 1, "extra": {"api_error_status": 429}})
    assert main(setup.args("judge", "r1")) == EXIT_ABORT


@pytest.mark.parametrize(
    ("more", "message"),
    [
        (["--priors", "p.jsonl"], "--priors needs --source-key"),
        (["--layer", "summary", "--lag-minutes", "-1"], None),
    ],
)
def test_usage_errors(setup: Setup, more: list[str], message: str | None, capsys: pytest.CaptureFixture[str]) -> None:
    if message is None:
        with pytest.raises(SystemExit):
            new(setup, *more)
        return
    assert new(setup, *more) == EXIT_USAGE
    assert message in capsys.readouterr().err


def test_a_run_is_made_once_and_its_turns_file_is_checked(setup: Setup, capsys: pytest.CaptureFixture[str]) -> None:
    assert new(setup) == EXIT_OK
    assert new(setup) == EXIT_USAGE
    setup.turns.write_text('{"session": "s1", "path": "x", "turn": 0, "stratum": "middle", "probability": 0.5}\n')
    assert main(setup.args("new", "r2", "--store", str(setup.store_dir), "--turns", str(setup.turns))) == EXIT_USAGE
    assert "line 1: stratum must be one of" in capsys.readouterr().err


def test_one_session_per_stratum_cannot_be_split(setup: Setup, capsys: pytest.CaptureFixture[str]) -> None:
    first = setup.turns.read_text().splitlines()[0]
    setup.turns.write_text(first + "\n")
    assert new(setup) == EXIT_USAGE
    assert "cannot be in both halves" in capsys.readouterr().err


# --- repositories a session worked in -----------------------------------------------

BETA = "repo:example-org/beta"
BETA_TITLE = "Beta driver timing"


class Worked:
    def __init__(self, setup: Setup, alpha: Path, beta: Path, sessions: dict[str, Path]) -> None:
        self.setup, self.alpha, self.beta, self.sessions = setup, alpha, beta, sessions


@pytest.fixture
def worked(setup: Setup, work: Path, monkeypatch: pytest.MonkeyPatch) -> Worked:
    """Two sessions in the repo alpha whose first turn edits a file in the
    repo beta, and a memory scoped to beta."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test Author")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")
    home = work / "home" / "w"
    alpha = repo(home / "alpha", origin="git@git.example:example-org/alpha.git")
    beta = repo(home / "beta", origin="git@git.example:example-org/beta.git")
    (beta / "src").mkdir()
    lines: list[str] = []
    sessions: dict[str, Path] = {}
    for k, session in enumerate(("s1", "s2")):
        t = T(cwd=str(alpha), session=session, start=START + timedelta(hours=k))
        t.prompt("fix the pump driver")
        t.result(t.call("Edit", file_path=str(beta / "src" / "pump.py")))
        t.prompt("how is the driver timed?")
        sessions[session] = t.write(work / "worked" / f"{session}.jsonl")
        for turn, stratum in ((0, "first"), (1, "pre-compaction")):
            line = {"session": session, "path": str(sessions[session]), "turn": turn, "stratum": stratum}
            lines.append(json.dumps({**line, "probability": 0.5}))
    setup.turns.write_text("\n".join(lines) + "\n")
    with Store(setup.store_dir) as store:
        store.save(Draft("learning", BETA_TITLE, BETA_TITLE, "", (BETA,), created=START - timedelta(days=3)), NOW)
    return Worked(setup, alpha, beta, sessions)


def test_new_records_the_directories_a_session_worked_in(worked: Worked) -> None:
    assert new(worked.setup) == EXIT_OK
    touched = Run.open(worked.setup.runs, "r1").manifest.touched
    assert touched is not None
    assert BETA in touched["s1"][str(worked.beta / "src")]


def test_a_replayed_context_reads_the_manifest_not_the_disk(worked: Worked) -> None:
    assert new(worked.setup) == EXIT_OK
    shutil.rmtree(worked.beta)
    run = Run.open(worked.setup.runs, "r1")
    session = r.load_session(worked.sessions["s1"])
    first, second = session.turns
    contexts = run.contexts(session)
    assert BETA not in contexts.at(first.start).scopes
    assert BETA in contexts.at(second.start).scopes


def test_the_judge_pools_a_worked_in_repos_memory_from_the_next_turn_on(
    worked: Worked, claude_stub: StubClaude
) -> None:
    assert new(worked.setup) == EXIT_OK
    claude_stub.queue(shortlist(), shortlist(), shortlist(), shortlist())
    assert main(worked.setup.args("judge", "r1")) == EXIT_OK
    calls = claude_stub.calls()
    assert len(calls) == 4
    seen = [BETA_TITLE in str(c["system"]) + str(c["stdin"]) for c in calls]
    assert seen == [False, True, False, True]


def test_a_manifest_without_the_map_gives_the_sessions_own_context(worked: Worked) -> None:
    assert new(worked.setup) == EXIT_OK
    run = Run.open(worked.setup.runs, "r1")
    path = run.dir / MANIFEST
    raw = json.loads(path.read_text())
    del raw["touched"], raw["skip_tools"]
    path.write_text(json.dumps(raw))
    run = Run.open(worked.setup.runs, "r1")
    assert run.manifest.touched is None
    session = r.load_session(worked.sessions["s1"])
    own = Context(tuple(run.manifest.scopes["s1"]))
    contexts = run.contexts(session)
    assert {contexts.at(k) for k in range(len(session.entries))} == {own}


@pytest.mark.parametrize("touched", ["x", {"s1": ["x"]}, {"s1": {"/d": "x"}}, {"s1": {"/d": [1]}}])
def test_a_malformed_map_makes_the_manifest_unreadable(worked: Worked, touched: object) -> None:
    assert new(worked.setup) == EXIT_OK
    path = Run.open(worked.setup.runs, "r1").dir / MANIFEST
    raw = json.loads(path.read_text())
    raw["touched"] = touched
    path.write_text(json.dumps(raw))
    with pytest.raises(UsageError, match="manifest is unreadable"):
        Run.open(worked.setup.runs, "r1")
