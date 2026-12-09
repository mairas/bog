"""The session-wide guard that keeps the suite from running a real `claude`."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import GUARD, guard_calls, make_guard

pytest_plugins = ["pytester"]


def test_a_test_that_restores_the_session_path_resolves_claude_to_the_guard(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.undo()
    found = shutil.which("claude")
    assert found is not None
    assert Path(found).parent == request.config.stash[GUARD]


def test_the_guard_records_each_call_and_fails(work: Path) -> None:
    claude = make_guard(work)
    run = subprocess.run([claude, "-p", "--model", "x"], cwd=work, capture_output=True, text=True, check=False)
    assert run.returncode != 0
    assert "claude_stub" in run.stderr
    assert guard_calls(work) == [f"{os.environ['PYTEST_CURRENT_TEST']}: ['-p', '--model', 'x'] in {work}"]


def test_a_run_whose_test_reaches_the_guard_fails(pytester: pytest.Pytester) -> None:
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text())
    pytester.makepyfile("import subprocess\n\ndef test_calls():\n    subprocess.run(['claude', '-p'], check=False)\n")
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*claude ran outside claude_stub*", "*['-p'] in *"])
