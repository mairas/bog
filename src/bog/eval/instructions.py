"""The instruction files Claude Code loads at launch in a working directory,
which the judge reads as the session read them: CLAUDE.md, CLAUDE.local.md
and AGENTS.md, with their @path imports expanded."""

from __future__ import annotations

import os
import re
from pathlib import Path

from bog.transcripts import effective_cwd

CLAUDE_MD, CLAUDE_LOCAL_MD, AGENTS_MD, DOT_CLAUDE = "CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", ".claude"
CLAUDE_FILES = (CLAUDE_MD, f"{DOT_CLAUDE}/{CLAUDE_MD}", CLAUDE_LOCAL_MD)  # in a directory, in load order
AGENTS_FILES = (AGENTS_MD, f"{DOT_CLAUDE}/{AGENTS_MD}")
MAX_IMPORT_HOPS = 4
IMPORT_RE = re.compile(r"(?<!\S)@((?:[^\s\\]|\\ )+)")
HOME_MARK = "~"
MD_FENCE_OPEN_RE = re.compile(r"[ \t]*(?:(`{3,})[^`\n]*|(~{3,}).*)$")
MD_FENCE_CLOSE_RE = re.compile(r"[ \t]*(`{3,}|~{3,})[ \t]*$")
CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)\1(?!`)", re.S)  # within a paragraph
HTML_COMMENT_OPEN, HTML_COMMENT_CLOSE = "<!--", "-->"
HTML_COMMENT_START_RE = re.compile(r" {0,3}<!--")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)

Loaded = list[tuple[Path, str]]


def _fenced(text: str) -> list[tuple[bool, str]]:
    """The text in runs of lines, each inside fenced code blocks or not."""
    fence: str | None = None  # the open fence's run of backticks or tildes
    runs: list[tuple[bool, list[str]]] = []
    for line in text.splitlines(keepends=True):
        if fence is None:
            opening = MD_FENCE_OPEN_RE.match(line)
            fence = (opening.group(1) or opening.group(2)) if opening else None
            inside = fence is not None
        else:
            inside = True
            closing = MD_FENCE_CLOSE_RE.match(line)
            if closing and closing.group(1)[0] == fence[0] and len(closing.group(1)) >= len(fence):
                fence = None
        if runs and runs[-1][0] == inside:
            runs[-1][1].append(line)
        else:
            runs.append((inside, [line]))
    return [(inside, "".join(lines)) for inside, lines in runs]


def _strip_comment_blocks(text: str) -> str:
    """Text outside fences without its block-level HTML comments: the lines
    from one opening a comment to the one closing it go, but for any text
    beside the comments."""
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    k = 0
    while k < len(lines):
        if HTML_COMMENT_START_RE.match(lines[k]):
            opened = lines[k].index(HTML_COMMENT_OPEN) + len(HTML_COMMENT_OPEN)
            rest = [lines[k][opened:], *lines[k + 1 :]]
            end = next((n for n, line in enumerate(rest) if HTML_COMMENT_CLOSE in line), None)
            if end is not None:
                residue = HTML_COMMENT_RE.sub("", "".join(lines[k : k + end + 1]))
                if residue.strip():
                    kept.append(residue)
                k += end + 1
                continue
        kept.append(lines[k])
        k += 1
    return "".join(kept)


def strip_html_comments(text: str) -> str:
    return "".join(run if inside else _strip_comment_blocks(run) for inside, run in _fenced(text))


def imports(text: str, directory: Path, home: Path) -> list[Path]:
    """The files text imports with @path, in order: outside fenced code
    blocks and code spans, a backslash escaping a space; a relative path from
    directory, ~ from home. A quoted path keeps its quotes, so it names no
    file."""
    found: list[Path] = []
    for inside, run in _fenced(text):
        if inside:
            continue
        for match in IMPORT_RE.finditer(CODE_SPAN_RE.sub(" ", run)):
            target = match.group(1).replace("\\ ", " ")
            if target == HOME_MARK or target.startswith(HOME_MARK + "/"):
                path = home / target[len(HOME_MARK) + 1 :]
            else:
                path = directory / target
            found.append(Path(os.path.normpath(path)))
    return found


def _load(path: Path, hops: int, home: Path, seen: set[Path], loaded: Loaded) -> None:
    """The file, then the files it imports, each once, a hop deeper."""
    resolved = path.resolve()
    if hops > MAX_IMPORT_HOPS or resolved in seen:
        return
    try:
        text = strip_html_comments(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:  # missing, a directory or unreadable: Claude Code skips it
        return
    seen.add(resolved)
    loaded.append((path, text))
    for target in imports(text, path.parent, home):
        _load(target, hops + 1, home, seen, loaded)


def instruction_files(cwd: str | None, home: Path) -> Loaded:
    """The instruction files Claude Code loads at launch in cwd (a deleted
    worktree's stands for its repo), with their text: ~/.claude/CLAUDE.md;
    then from the filesystem root down to cwd, each directory's CLAUDE.md,
    .claude/CLAUDE.md and CLAUDE.local.md, or, when there is none of those on
    the way, each directory's AGENTS.md and .claude/AGENTS.md. Each file is
    followed by the files it imports, and loaded once."""
    user = home / DOT_CLAUDE / CLAUDE_MD
    here = Path(effective_cwd(cwd)) if cwd else None
    directories = [*reversed(here.parents), here] if here else []
    user_file = user.resolve()

    def present(names: tuple[str, ...]) -> list[Path]:
        return [
            d / name
            for d in directories
            for name in names
            if (d / name).is_file() and (d / name).resolve() != user_file
        ]

    project = present(CLAUDE_FILES) or present(AGENTS_FILES)
    seen: set[Path] = set()
    loaded: Loaded = []
    for path in [user, *project]:
        _load(path, 0, home, seen, loaded)
    return loaded
