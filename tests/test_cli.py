from __future__ import annotations

import io
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bog.cli import main
from bog.store.store import Store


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
