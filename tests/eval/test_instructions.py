"""Claude Code's launch-time loading of CLAUDE.md, CLAUDE.local.md and
AGENTS.md files for a working directory, with @path imports expanded."""

from __future__ import annotations

from pathlib import Path

import pytest

from bog.eval.instructions import instruction_files


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def loaded(cwd: Path, home: Path, base: Path) -> list[tuple[str, str]]:
    return [(str(path.relative_to(base)), text) for path, text in instruction_files(str(cwd), home)]


def paths(cwd: Path, home: Path, base: Path) -> list[str]:
    return [p for p, _ in loaded(cwd, home, base)]


@pytest.fixture
def base(work: Path) -> Path:
    return work / "inst"


@pytest.fixture
def home(base: Path) -> Path:
    return tree(base / "home", {".claude/CLAUDE.md": "GLOBAL\n", "notes.md": "HOME NOTES\n"})


def test_a_claude_md_importing_agents_md(base: Path, home: Path) -> None:
    repo = tree(base / "agents", {"CLAUDE.md": "@AGENTS.md\n", "AGENTS.md": "AGENT RULES\n"})
    assert loaded(repo, home, base) == [
        ("home/.claude/CLAUDE.md", "GLOBAL\n"),
        ("agents/CLAUDE.md", "@AGENTS.md\n"),
        ("agents/AGENTS.md", "AGENT RULES\n"),
    ]
    assert paths(repo, base / "nohome", base) == ["agents/CLAUDE.md", "agents/AGENTS.md"]


def test_imports_nest_four_hops_deep(base: Path) -> None:
    chain = {
        "CLAUDE.md": "@one.md\n",
        **{
            f"{n}.md": f"{n.upper()}\n@{a}.md\n"
            for n, a in [("one", "two"), ("two", "three"), ("three", "four"), ("four", "five")]
        },
        "five.md": "FIVE\n",
    }
    repo = tree(base / "chain", chain)
    assert paths(repo, base / "nohome", base) == [
        "chain/CLAUDE.md",
        "chain/one.md",
        "chain/two.md",
        "chain/three.md",
        "chain/four.md",
    ]


def test_an_import_cycle_loads_each_file_once(base: Path) -> None:
    repo = tree(base / "cycle", {"CLAUDE.md": "@a.md @b.md\n", "a.md": "A\n@b.md\n", "b.md": "B\n@a.md\n@CLAUDE.md\n"})
    assert paths(repo, base / "nohome", base) == ["cycle/CLAUDE.md", "cycle/a.md", "cycle/b.md"]


def test_imports_in_code_quoted_or_inside_a_word_are_not_expanded(base: Path) -> None:
    repo = tree(
        base / "code",
        {
            "CLAUDE.md": "Mention `see @span.md` and ``a `x` @span2.md\nb`` in spans.\n\n```\n@fenced.md\n```\n\n"
            "  ~~~text\n@tilde.md\n  ~~~\n"
            'Then @real.md but not "@quoted.md", @"quoted.md", me@mail.md or @real.md, either.\n',
            "span.md": "SPAN\n",
            "span2.md": "SPAN2\n",
            "fenced.md": "FENCED\n",
            "tilde.md": "TILDE\n",
            "real.md": "REAL\n",
            "quoted.md": "Q\n",
            "mail.md": "MAIL\n",
        },
    )
    assert paths(repo, base / "nohome", base) == ["code/CLAUDE.md", "code/real.md"]


def test_escaped_spaces_home_and_absolute_paths(base: Path, home: Path) -> None:
    repo = tree(
        base / "paths",
        {
            "CLAUDE.md": "- @Design\\ Docs/api.md\n- @~/notes.md\n- @missing.md\n- @sub\n- @sub/inner.md\n"
            f"- @{base}/abs.md\n",
            "Design Docs/api.md": "API\n",
            "sub/inner.md": "INNER\n@sibling.md\n",
            "sub/sibling.md": "SIBLING\n",
        },
    )
    tree(base, {"abs.md": "ABS\n"})
    assert paths(repo, home, base) == [
        "home/.claude/CLAUDE.md",
        "paths/CLAUDE.md",
        "paths/Design Docs/api.md",
        "home/notes.md",
        "paths/sub/inner.md",
        "paths/sub/sibling.md",
        "abs.md",
    ]


def test_from_the_root_down_and_agents_md_not_beside_claude_md(base: Path) -> None:
    nested = tree(
        base / "outer",
        {
            "CLAUDE.md": "OUTER\n",
            "CLAUDE.local.md": "OUTER LOCAL\n",
            "inner/CLAUDE.local.md": "INNER LOCAL\n",
            "inner/.claude/CLAUDE.md": "INNER DOT\n",
            "inner/CLAUDE.md": "INNER\n",
            "inner/AGENTS.md": "INNER AGENTS\n",
        },
    )
    assert paths(nested / "inner", base / "nohome", base) == [
        "outer/CLAUDE.md",
        "outer/CLAUDE.local.md",
        "outer/inner/CLAUDE.md",
        "outer/inner/.claude/CLAUDE.md",
        "outer/inner/CLAUDE.local.md",
    ]


def test_agents_md_stands_in_when_no_claude_file_is_on_the_way(base: Path, home: Path) -> None:
    fallback = tree(
        base / "fb",
        {"AGENTS.md": "FB AGENTS\n", "proj/AGENTS.md": "PROJ AGENTS\n", "proj/.claude/AGENTS.md": "PROJ DOT AGENTS\n"},
    )
    assert paths(fallback / "proj", home, base) == [
        "home/.claude/CLAUDE.md",
        "fb/AGENTS.md",
        "fb/proj/AGENTS.md",
        "fb/proj/.claude/AGENTS.md",
    ]
    tree(fallback, {"CLAUDE.local.md": "FB LOCAL\n"})
    assert paths(fallback / "proj", base / "nohome", base) == ["fb/CLAUDE.local.md"]
    under_home = tree(home / "w" / "proj", {"AGENTS.md": "HOME PROJ AGENTS\n"})
    assert paths(under_home, home, base) == ["home/.claude/CLAUDE.md", "home/w/proj/AGENTS.md"]


def test_block_html_comments_are_stripped(base: Path) -> None:
    repo = tree(
        base / "comments",
        {
            "CLAUDE.md": "KEEP\n<!-- maintainer note @hidden.md -->\n  <!--\nmulti\nline\n-->\nAFTER <!-- inline -->\n"
            "```\n<!-- fenced comment -->\n```\n<!-- unclosed\n",
            "hidden.md": "HIDDEN\n",
        },
    )
    assert loaded(repo, base / "nohome", base) == [
        ("comments/CLAUDE.md", "KEEP\nAFTER <!-- inline -->\n```\n<!-- fenced comment -->\n```\n<!-- unclosed\n")
    ]


def test_a_file_is_loaded_once_and_no_cwd_gives_the_global_file(base: Path, home: Path) -> None:
    repo = tree(base / "shared", {"CLAUDE.md": "@~/.claude/CLAUDE.md\n@AGENTS.md\n", "AGENTS.md": "SHARED\n"})
    assert paths(repo, home, base) == ["home/.claude/CLAUDE.md", "shared/CLAUDE.md", "shared/AGENTS.md"]
    assert instruction_files(None, home) == [(home / ".claude" / "CLAUDE.md", "GLOBAL\n")]


def test_a_deleted_worktree_reads_its_repos_files(base: Path) -> None:
    repo = tree(base / "proj", {"CLAUDE.md": "PROJECT RULES\n"})
    gone = repo / ".worktrees" / "gone"
    assert paths(gone, base / "nohome", base) == ["proj/CLAUDE.md"]
