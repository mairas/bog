from __future__ import annotations

import io
import os
import stat
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from bog import failures, state
from bog.cli import main
from bog.store.store import Store
from tests.conftest import StubClaude
from tests.eval.builder import T as BuiltT
from tests.test_extract import QUOTA_REPLY, SESSION, drafted, lesson, session, transcript, twice_written, uuid_of
from tests.test_mask import GITHUB_TOKEN, tok
from tests.test_transcripts import MAIN_AFTER_E9, MAIN_CONDENSED, T, build_search_root, main_fixture, write_session


@pytest.fixture(autouse=True)
def keep_umask() -> Iterator[None]:
    """main() sets the process umask, as the CLI's process should."""
    old = os.umask(0o022)
    os.umask(old)
    try:
        yield
    finally:
        os.umask(old)


@pytest.fixture
def root(work: Path) -> Path:
    return work / "bog"


def bog(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = main(["--root", str(root), *args])
    out, err = capsys.readouterr()
    return code, out, err


def test_save_get_search_and_list(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = bog(
        root,
        capsys,
        *("save", "--kind", "learning", "--title", "Exporter port"),
        *("--summary", "Scrape node_exporter on port nine", "--body", "Details."),
        *("--scope", "repo:a/x", "--scope", "lang:python", "--tag", "metrics"),
    )
    assert (code, out) == (0, "bog:1\n")
    code, out, _ = bog(root, capsys, "get", "bog:1")
    assert code == 0
    assert out.startswith("---\nid: 1\nkind: learning\ntitle: Exporter port\n")
    assert "scope: ['repo:a/x', 'lang:python']\n" in out and out.endswith("---\nDetails.\n")
    code, out, _ = bog(root, capsys, "search", "exporter")
    assert code == 0
    assert out.splitlines()[0].startswith("bog:1  ")
    assert "Exporter port" in out and "Scrape node_exporter on port nine" in out
    code, out, _ = bog(root, capsys, "list")
    assert code == 0 and out.splitlines()[0].startswith("bog:1  ")


def test_a_dir_scope_with_spaces_round_trips(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scope = "dir:~/My Projects/sääntö toimikunta"
    bog(root, capsys, "save", "--kind", "note", "--title", "Meeting notes", "--scope", scope)
    code, out, _ = bog(root, capsys, "get", "1")
    assert code == 0 and f"scope: ['{scope}']\n" in out
    revised = bog(root, capsys, "supersede", "1", "--title", "Meeting notes, revised")
    assert revised == (0, "bog:2 supersedes bog:1\n", "")
    assert f"scope: ['{scope}']\n" in bog(root, capsys, "get", "2")[1]


def test_a_body_from_stdin(root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("From stdin.\n"))
    bog(root, capsys, "save", "--kind", "note", "--title", "t", "--body", "-")
    assert bog(root, capsys, "get", "1")[1].endswith("---\nFrom stdin.\n")


def test_supersede_takes_what_it_is_not_given_from_the_old_memory(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bog(root, capsys, "save", "--kind", "decision", "--title", "Old", "--summary", "alpha")
    code, out, _ = bog(root, capsys, "supersede", "1", "--summary", "beta")
    assert (code, out) == (0, "bog:2 supersedes bog:1\n")
    new = bog(root, capsys, "get", "2")[1]
    assert "kind: decision\ntitle: Old\nsummary: beta\n" in new
    assert bog(root, capsys, "search", "alpha")[1] == ""
    code, out, _ = bog(root, capsys, "search", "alpha", "--at", "2000-01-01T00:00:00Z")
    assert (code, out) == (0, "")


def test_supersede_of_an_older_id_builds_on_the_chains_head(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bog(root, capsys, "save", "--kind", "decision", "--title", "Old", "--summary", "alpha", "--body", "first")
    bog(root, capsys, "supersede", "1", "--body", "second")
    code, out, _ = bog(root, capsys, "supersede", "1", "--summary", "gamma")
    assert (code, out) == (0, "bog:3 supersedes bog:2\n")
    new = bog(root, capsys, "get", "3")[1]
    assert "summary: gamma\n" in new and new.endswith("---\nsecond\n"), "the head's edit is kept"


def test_restore(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bog(root, capsys, "save", "--kind", "note", "--title", "t", "--summary", "alpha")
    bog(root, capsys, "supersede", "1", "--summary", "beta")
    code, out, _ = bog(root, capsys, "restore", "1")
    assert (code, out) == (0, "bog:3 supersedes bog:2\n")
    assert bog(root, capsys, "search", "alpha")[1].startswith("bog:3  ")


def test_a_backdated_update_reports_it_was_written_superseded(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bog(root, capsys, "save", "--kind", "note", "--title", "t")
    code, out, _ = bog(root, capsys, "supersede", "1", "--created", "2000-01-01T00:00:00Z")
    assert (code, out) == (0, "bog:2 is superseded by bog:1, which is later\n")


def test_a_save_whose_head_cannot_be_marked_warns_and_exits_0(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bog(root, capsys, "save", "--kind", "note", "--title", "t")

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Store, "_mark_superseded", fail)
    code, out, err = bog(root, capsys, "supersede", "1", "--title", "t")
    assert (code, out) == (0, "bog:2 supersedes bog:1\n")
    assert err == "bog: warning: bog:2 is saved, but bog:1 is not marked superseded by it: disk full\n"


def test_status_and_reindex(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bog(root, capsys, "save", "--kind", "note", "--title", "t")
    broken = root / "memories" / "note" / "9-broken.md"
    broken.write_text("no frontmatter\n")
    code, out, _ = bog(root, capsys, "status")
    assert code == 0
    assert out.splitlines() == [
        "1 memories, 1 current",
        "1 file with errors:",
        f"  {broken}: no frontmatter: the file must start with '---'",
    ]
    code, out, _ = bog(root, capsys, "reindex")
    assert code == 0 and out.startswith("indexed 1 memories in ")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("get", "7"), "no memory bog:7"),
        (("restore", "7"), "no memory bog:7"),
        (("supersede", "7", "--title", "t"), "no memory bog:7"),
        (("save", "--kind", "rumour", "--title", "t"), "kind must be one of"),
        (
            ("save", "--kind", "note", "--title", "t", "--scope", "dir:~/w/../x"),
            "is not dir:~/<path> with no trailing slash",
        ),
        (("save", "--kind", "note", "--title", "t", "--scope", "dir:/srv/x"), "dir:~/<path>"),
    ],
)
def test_errors_exit_1_with_a_message(
    root: Path, capsys: pytest.CaptureFixture[str], args: tuple[str, ...], message: str
) -> None:
    code, out, err = bog(root, capsys, *args)
    assert (code, out) == (1, "")
    assert message in err


def test_a_bad_id_or_time_is_a_usage_error(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        bog(root, capsys, "get", "bog:x")
    assert exit_info.value.code == 2
    for at in ("yesterday", "2026-01-01T00:00:00", "0001-01-01T00:00:00+01:00"):
        with pytest.raises(SystemExit):
            bog(root, capsys, "search", "a", "--at", at)
    assert "with a timezone" in capsys.readouterr().err


def test_the_config_never_store_patterns_apply(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root.mkdir(mode=0o700)
    (root / "config.toml").write_text("never_store = ['(?i)acme corp']\n")
    bog(root, capsys, "save", "--kind", "note", "--title", "For Acme Corp")
    out = bog(root, capsys, "get", "1")[1]
    assert "[withheld]" in out and "acme" not in out.lower()


def test_status_names_hidden_memories_and_cycles(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for _ in range(5):
        bog(root, capsys, "save", "--kind", "note", "--title", "t")
    with Store(root) as store:
        for memory_id, supersedes in ((2, (1,)), (3, (1,)), (4, (4,))):
            path = store.index.path(memory_id)
            assert path is not None
            path.write_text(path.read_text().replace("supersedes: []", f"supersedes: {list(supersedes)}"))
    code, out, _ = bog(root, capsys, "status")
    assert code == 0
    assert out.splitlines()[:5] == [
        "5 memories, 3 current",
        "1 memory superseded only by another memory's supersedes list:",
        "  bog:1, listed by bog:2, bog:3",
        "1 supersession cycle:",
        "  bog:4",
    ]


def test_status_lists_parked_sessions(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from bog import sweep

    when = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
    entries = {
        "s-bad": sweep.Entry(attempts=5, parked=True, failed_through=when, error="summary has no Terms: line"),
        "s-backing-off": sweep.Entry(attempts=2, failed_through=when),
        "s-done": sweep.Entry(handled_through=when),
    }
    root.mkdir(mode=0o700)
    sweep.save_state(root, sweep.State(entries))
    code, out, _ = bog(root, capsys, "status")
    assert code == 0
    assert out.splitlines() == [
        "0 memories, 0 current",
        "1 session parked by the sweep, each until its transcript grows:",
        "  s-bad: summary has no Terms: line",
    ]


def test_status_reports_an_unreadable_sweep_state(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "state").mkdir(parents=True)
    (root / "state" / "sweep.json").write_text("[]")
    code, out, _ = bog(root, capsys, "status")
    assert code == 0 and out.splitlines()[1].startswith("the sweep state ")


def test_a_broken_config_exits_1(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root.mkdir(mode=0o700)
    (root / "config.toml").write_text("never_store = 1\n")
    code, _, err = bog(root, capsys, "status")
    assert code == 1 and "never_store" in err


def test_the_cli_runs_under_umask_077(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    os.umask(0)
    bog(root, capsys, "status")
    assert os.umask(0o022) == 0o077


# --- transcripts --------------------------------------------------------------


def test_transcripts_search_prints_result_lines(work: Path, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    projects = build_search_root(work)
    found = bog(root, capsys, "transcripts", "search", "widget", "--projects", str(projects), "--project", "beta")
    assert found == (0, "sb\t2026-02-01\tmain\twidget question\t1\n", "")
    assert not root.exists(), "a transcript command neither needs nor creates a store"


def test_transcripts_search_leaves_out_the_excluded_session(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = str(build_search_root(work))
    args = ("transcripts", "search", "selfquery", "--projects", projects)
    assert bog(root, capsys, *args)[1].startswith("s-live\t")
    assert bog(root, capsys, *args, "--exclude-session", "s-live") == (0, "no matches\n", "")


def test_transcripts_search_refuses_an_empty_query(work: Path, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    projects = str(build_search_root(work))
    assert bog(root, capsys, "transcripts", "search", "", "--projects", projects) == (1, "", "bog: empty query\n")


def test_transcripts_condense_prints_the_condensed_text(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(main_fixture().write(work / "cli" / "main.jsonl"))
    assert bog(root, capsys, "transcripts", "condense", path) == (0, MAIN_CONDENSED, "")
    assert bog(root, capsys, "transcripts", "condense", path, "--after", "e9") == (0, MAIN_AFTER_E9, "")
    unknown = bog(root, capsys, "transcripts", "condense", path, "--after", "nope")
    assert unknown == (1, "", "bog: unknown entry: nope\n")


def test_transcripts_condense_writes_private_chunk_files(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(main_fixture().write(work / "cli" / "main.jsonl"))
    out_dir = work / "cli" / "out"
    args = ("transcripts", "condense", path, "--out-dir", str(out_dir), "--budget-tokens", "30")
    code, out, _ = bog(root, capsys, *args)
    files = sorted(out_dir.iterdir())
    assert (code, out) == (0, "".join(f"{f}\n" for f in files))
    assert len(files) > 1
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert {stat.S_IMODE(f.stat().st_mode) for f in files} == {0o600}
    assert "".join(f.read_text() for f in files).replace("\n", "") == MAIN_CONDENSED.replace("\n", "")


def test_transcripts_condense_refuses_a_directory_others_can_read(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(main_fixture().write(work / "cli" / "main.jsonl"))
    loose = work / "cli" / "loose"
    loose.mkdir(mode=0o755)
    loose.chmod(0o755)
    code, _, err = bog(root, capsys, "transcripts", "condense", path, "--out-dir", str(loose))
    assert (code, err) == (1, f"bog: not a private directory: {loose}\n")


@pytest.mark.parametrize("budget", ["0", "-3", "x"])
def test_transcripts_condense_refuses_a_budget_below_one(
    work: Path, budget: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(main_fixture().write(work / "cli" / "main.jsonl"))
    with pytest.raises(SystemExit):
        main(["transcripts", "condense", path, "--out-dir", str(work / "z"), "--budget-tokens", budget])
    assert "must be a positive integer" in capsys.readouterr().err
    assert not (work / "z").exists()


def test_transcripts_condense_reports_a_missing_transcript(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = bog(root, capsys, "transcripts", "condense", str(work / "nope.jsonl"))
    assert (code, out) == (1, "") and err.startswith("bog: ") and "nope.jsonl" in err


def test_transcripts_search_filters_by_inclusive_utc_dates(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = str(build_search_root(work))
    since = bog(root, capsys, "transcripts", "search", "widget", "--projects", projects, "--since", "2026-02-15")
    assert [row.split("\t")[0] for row in since[1].splitlines()] == ["sa"]
    until = bog(root, capsys, "transcripts", "search", "widget", "--projects", projects, "--until", "2026-02-01")
    assert [row.split("\t")[0] for row in until[1].splitlines()] == ["sb"]


@pytest.mark.parametrize("date", ["2026-3-1", "2026-02-30", "yesterday", "2026-02-01T00:00"])
def test_transcripts_search_refuses_a_date_not_written_yyyy_mm_dd(
    work: Path, date: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["transcripts", "search", "widget", "--projects", str(work), "--since", date])
    assert "not a date as YYYY-MM-DD" in capsys.readouterr().err


def test_transcript_text_is_masked_in_search_and_condense(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = T(cwd="/work/alpha")
    session.user(f"use the lantern token {GITHUB_TOKEN}", "2026-03-01T10:00:00.000Z")
    session.text("2026-03-01T10:01:00.000Z", f"Set {GITHUB_TOKEN} as the lantern secret.")
    path = write_session(work / "projects", "-work-alpha", "s1", session)

    found = bog(root, capsys, "transcripts", "search", "lantern", "--projects", str(work / "projects"))
    condensed = bog(root, capsys, "transcripts", "condense", str(path))
    out_dir = work / "chunks"
    bog(root, capsys, "transcripts", "condense", str(path), "--out-dir", str(out_dir))
    chunks = "".join(f.read_text() for f in out_dir.iterdir())
    for text in (found[1], condensed[1], chunks):
        assert GITHUB_TOKEN not in text and "[REDACTED]" in text


def test_a_credential_cut_by_a_line_limit_is_masked_before_the_cut(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    aws_secret = tok("wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY")
    session = T(cwd="/work/alpha")
    # The first prompt is cut at 120 characters and a tool target at 200: each token straddles its cut.
    session.user("lantern " + "x" * 100 + " " + GITHUB_TOKEN, "2026-03-01T10:00:00.000Z")
    session.tool("2026-03-01T10:01:00.000Z", "Bash", command="y" * 160 + " aws secret " + aws_secret)
    path = write_session(work / "projects", "-work-alpha", "s1", session)

    found = bog(root, capsys, "transcripts", "search", "lantern", "--projects", str(work / "projects"))[1]
    condensed = bog(root, capsys, "transcripts", "condense", str(path))[1]
    assert "ghp_" not in found and "[REDACTED]" in found
    assert aws_secret[:12] not in condensed and "[REDACTED]" in condensed


def test_a_key_on_the_line_after_its_keyword_is_masked_before_the_cut(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    aws_secret = tok("wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY")
    session = T(cwd="/work/alpha")
    # The AWS rule needs its keyword on the key's line: the lines are joined before masking.
    # Each key straddles its cut.
    session.user("lantern " + "x" * 80 + " AWS secret access key\n" + aws_secret, "2026-03-01T10:00:00.000Z")
    session.tool(
        "2026-03-01T10:01:00.000Z",
        "Bash",
        command="y" * 130 + " && aws configure set aws_secret_access_key \\\n  " + aws_secret,
    )
    path = write_session(work / "projects", "-work-alpha", "s1", session)

    found = bog(root, capsys, "transcripts", "search", "lantern", "--projects", str(work / "projects"))[1]
    condensed = bog(root, capsys, "transcripts", "condense", str(path))[1]
    assert aws_secret[:8] not in found
    tool = next(line for line in condensed.splitlines() if "Bash:" in line)
    assert aws_secret[:8] not in tool and "[REDACTED]" in tool


def extract_fixture(work: Path) -> tuple[Path, str]:
    s = session()
    return transcript(work, s), uuid_of(s, "bilge relay")


def test_extract_writes_a_sessions_lessons_and_names_them(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, cause = extract_fixture(work)
    claude_stub.queue(drafted(lesson([cause])))
    code, out, err = bog(root, capsys, "extract", str(path))
    assert (code, err) == (0, "")
    assert out == "extracted: 1 written, 0 duplicates, 0 dropped, 1 model call\nbog:1\n"
    claude_stub.queue()
    code, out, _ = bog(root, capsys, "extract", str(path))
    assert (code, out) == (0, "no-span: 0 written, 0 duplicates, 0 dropped, 0 model calls\n")


def test_extract_runs_span_after_span_until_none_is_left(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, cause = extract_fixture(work)
    root.mkdir()
    (root / "config.toml").write_text("[extract]\nspan_chars = 1\n")
    claude_stub.queue(drafted(lesson([cause])), drafted())
    code, out, _ = bog(root, capsys, "extract", str(path))
    assert (code, out) == (
        0,
        "extracted: 1 written, 0 duplicates, 0 dropped, 1 model call\nbog:1\n"
        "nothing: 0 written, 0 duplicates, 0 dropped, 1 model call\n",
    )


def test_extract_ends_on_a_session_whose_last_prompt_is_written_twice(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path = transcript(work, twice_written(reply=False))
    claude_stub.queue(drafted())
    code, out, _ = bog(root, capsys, "extract", str(path))
    assert (code, out) == (0, "nothing: 0 written, 0 duplicates, 0 dropped, 1 model call\n")
    assert len(claude_stub.calls()) == 1


def test_extract_stops_at_a_span_that_fails(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    root.mkdir()
    (root / "config.toml").write_text("[extract]\nspan_chars = 1\n")
    claude_stub.queue("not json", "still not json")
    code, out, _ = bog(root, capsys, "extract", str(path))
    assert code == 1 and out.startswith("failed: 0 written") and out.count("\n") == 1
    assert len(claude_stub.calls()) == 2


def test_extract_finds_a_session_by_its_id(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    extract_fixture(work)
    claude_stub.queue(drafted())
    code, out, _ = bog(root, capsys, "extract", SESSION, "--projects", str(work / "projects"))
    assert (code, out) == (0, "nothing: 0 written, 0 duplicates, 0 dropped, 1 model call\n")


def test_extract_refuses_an_unknown_session(work: Path, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = bog(root, capsys, "extract", "no-such-session", "--projects", str(work / "projects"))
    assert (code, out) == (1, "")
    assert err == "bog: no transcript for no-such-session\n"


def test_extract_reports_an_abort_and_records_nothing(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    claude_stub.queue(QUOTA_REPLY)
    code, out, err = bog(root, capsys, "extract", str(path))
    assert (code, out) == (1, "")
    assert err.startswith("bog: stopped: quota: ")
    code, out, _ = bog(root, capsys, "failures")
    assert out == "no failures outstanding\n"


LIVE = "[extract]\nlive = true\n"


def live_root(root: Path, text: str = LIVE) -> Path:
    root.mkdir(exist_ok=True)
    (root / "config.toml").write_text(text)
    return root


def outstanding(root: Path) -> dict[tuple[str, str], str]:
    return {(f.job, f.unit): f.detail for f in failures.outstanding(root)}


def test_a_live_extract_with_live_capture_off_does_nothing(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    claude_stub.queue()
    assert bog(live_root(root, "[extract]\nlive = false\n"), capsys, "extract", str(path), "--live") == (0, "", "")
    assert claude_stub.calls() == [] and state.load_span(root, SESSION).through is None


def test_a_live_extract_writes_the_sessions_lessons(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, cause = extract_fixture(work)
    claude_stub.queue(drafted(lesson([cause])))
    code, out, _ = bog(live_root(root), capsys, "extract", str(path), "--live")
    assert (code, out) == (0, "extracted: 1 written, 0 duplicates, 0 dropped, 1 model call\nbog:1\n")


@pytest.mark.parametrize("entrypoint", ["sdk-cli", None])
def test_a_live_extract_leaves_a_session_no_person_ran(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude, entrypoint: str | None
) -> None:
    path = transcript(work, session(BuiltT(cwd="/work/boat-ops", session=SESSION, entrypoint=entrypoint)))
    claude_stub.queue()
    code, out, err = bog(live_root(root), capsys, "extract", str(path), "--live")
    assert (code, out) == (0, "") and "not extracted" in err
    assert claude_stub.calls() == [] and state.load_span(root, SESSION).through is None


def test_a_due_extract_leaves_a_span_the_rules_do_not_call_due(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    recent = datetime.now(UTC) - timedelta(minutes=5)
    path = transcript(work, session(BuiltT(cwd="/work/boat-ops", session=SESSION, start=recent)))
    claude_stub.queue()
    code, out, _ = bog(live_root(root), capsys, "extract", str(path), "--live", "--due", "--complete")
    assert (code, out) == (0, "not-due: 0 written, 0 duplicates, 0 dropped, 0 model calls\n")
    claude_stub.queue(drafted())
    code, out, _ = bog(root, capsys, "extract", str(path), "--live", "--complete")
    assert (code, out) == (0, "nothing: 0 written, 0 duplicates, 0 dropped, 1 model call\n"), "forced, it is extracted"


def test_a_live_extract_records_a_failed_span_until_the_session_next_succeeds(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    claude_stub.queue("not json", "still not json")
    code, out, _ = bog(live_root(root), capsys, "extract", str(path), "--live")
    assert code == 1 and out.startswith("failed: ")
    assert ("extract", SESSION) in outstanding(root)
    claude_stub.queue(drafted())
    assert bog(root, capsys, "extract", str(path), "--live")[0] == 0
    assert outstanding(root) == {}


def test_a_live_extract_that_parks_the_session_keeps_parkings_failure(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    live_root(root)
    for _ in range(5):
        claude_stub.queue("not json", "still not json")
        assert bog(root, capsys, "extract", str(path), "--live")[0] == 1
    assert state.load_span(root, SESSION).parked
    [failure] = failures.outstanding(root)
    assert (failure.job, failure.unit) == ("extract", SESSION)
    assert failure.detail.startswith("parked after 5 attempts: ")


def test_a_live_extract_records_an_abort_and_pauses_background_work(
    work: Path, root: Path, capsys: pytest.CaptureFixture[str], claude_stub: StubClaude
) -> None:
    path, _ = extract_fixture(work)
    claude_stub.queue(QUOTA_REPLY)
    code, _, err = bog(live_root(root), capsys, "extract", str(path), "--live")
    assert code == 1 and err.startswith("bog: stopped: quota: ")
    assert outstanding(root)[("extract", SESSION)].startswith("quota: ")
    assert failures.paused_until(root, datetime.now(UTC)) is not None
    claude_stub.queue()
    assert bog(root, capsys, "extract", str(path), "--live") == (0, "", ""), "a paused live extract does nothing"
    assert claude_stub.calls() == []


def test_rescope_rewrites_and_counts_by_kind(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for kind, title in (("learning", "One"), ("learning", "Two"), ("decision", "Three")):
        bog(root, capsys, "save", "--kind", kind, "--title", title, "--scope", "dir:~/w/widget")
    bog(root, capsys, "save", "--kind", "learning", "--title", "Elsewhere", "--scope", "repo:example-org/other")
    counts = "kind\tdecision\t1\nkind\tlearning\t2\n"
    dry = bog(root, capsys, "rescope", "dir:~/w/widget", "repo:example-org/widget", "--dry-run")
    assert dry == (0, "would rewrite\t3\n" + counts, "")
    assert bog(root, capsys, "list")[1].count("bog:") == 4
    done = bog(root, capsys, "rescope", "dir:~/w/widget", "repo:example-org/widget")
    assert done == (0, "rewrote\t3\n" + counts, "")
    assert "scope: ['repo:example-org/widget']\n" in bog(root, capsys, "get", "5")[1]
    assert bog(root, capsys, "rescope", "dir:~/w/widget", "repo:example-org/widget") == (0, "rewrote\t0\n", "")


def test_rescope_refuses_an_invalid_scope(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = bog(root, capsys, "rescope", "widget", "repo:example-org/widget")
    assert (code, out) == (1, "")
    assert err == "bog: the old scope must be a full scope: write it as repo:widget\n"


def test_rescope_refuses_while_a_rebuild_is_in_progress(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bog(root, capsys, "save", "--kind", "learning", "--title", "One", "--scope", "dir:~/w/widget")
    state.start_rebuild(root, datetime(2026, 3, 10, tzinfo=UTC))
    code, out, err = bog(root, capsys, "rescope", "dir:~/w/widget", "repo:example-org/widget")
    assert (code, out) == (1, "")
    assert "rebuild of generation 2 is in progress" in err
    assert "dir:~/w/widget" in bog(root, capsys, "get", "1")[1]
