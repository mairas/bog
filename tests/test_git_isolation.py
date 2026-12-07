"""The suite run inside a git process, as by `git rebase --exec`, a hook or
`git bisect run`, leaves the enclosing repository alone."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Tests that create repositories, bare ones and worktrees, add remotes and
# commit: the operations that once rewrote an enclosing clone.
GIT_TESTS = (
    "tests/test_context.py",
    "tests/test_sweep.py::test_a_session_in_a_repo_with_a_remote_is_scoped_by_the_repo",
    "tests/test_sweep.py::test_a_session_from_a_deleted_worktree_is_scoped_by_its_repo",
    "tests/test_mcp_server.py::test_save_defaults_the_scope_to_the_sessions",
)
SELECTION = "bare or worktree or remote or redirect or save_defaults"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout


def state(repo: Path) -> dict[str, str]:
    return {
        "config": (repo / ".git" / "config").read_text(),
        "refs": git(repo, "for-each-ref"),
        "worktrees": git(repo, "worktree", "list", "--porcelain"),
        "remotes": git(repo, "remote", "-v"),
    }


def test_the_tests_git_calls_leave_an_enclosing_repo_untouched(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    sentinel = work / "sentinel"
    sentinel.mkdir()
    git(sentinel, "init", "-q", "-b", "main")
    git(sentinel, "remote", "add", "origin", "https://git.example/example-org/sentinel")
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    git(sentinel, *identity, "commit", "-q", "--allow-empty", "-m", "start")
    before = state(sentinel)
    env = {
        **os.environ,
        "GIT_DIR": str(sentinel / ".git"),
        "GIT_WORK_TREE": str(sentinel),
        "GIT_INDEX_FILE": str(sentinel / ".git" / "index"),
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-k", SELECTION, *GIT_TESTS],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-2000:]
    assert state(sentinel) == before
