"""Shared fixtures: a throwaway directory under /tmp, a fixed clock, and a
stub `claude` on PATH that records each call and replies from a queue."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from bog.context import GIT_LOCAL_ENV_VARS

NOW = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)

GUARD = pytest.StashKey[Path]()
GUARD_LOG = "calls.log"
GUARD_SOURCE = rf"""
import os, sys
with open(os.path.join(os.path.dirname(__file__), "{GUARD_LOG}"), "a") as f:
    f.write(f"{{os.environ.get('PYTEST_CURRENT_TEST')}}: {{sys.argv[1:]}} in {{os.getcwd()}}\n")
sys.exit("claude ran outside claude_stub: the suite must not reach a real model")
"""


def make_guard(directory: Path) -> Path:
    """A `claude` that logs each call into its directory and fails."""
    script = directory / "claude"
    script.write_text(f"#!{sys.executable}\n{GUARD_SOURCE}")
    script.chmod(0o755)
    return script


def guard_calls(directory: Path) -> list[str]:
    log = directory / GUARD_LOG
    return log.read_text().splitlines() if log.exists() else []


def pytest_configure(config: pytest.Config) -> None:
    # Set on os.environ, not through monkeypatch: monkeypatch.undo() restores
    # this PATH, so the guard stays ahead of any real `claude`.
    guard = Path(tempfile.mkdtemp(prefix="bog-guard-"))
    make_guard(guard)
    os.environ["PATH"] = f"{guard}{os.pathsep}{os.environ['PATH']}"
    config.stash[GUARD] = guard


def pytest_sessionfinish(session: pytest.Session) -> None:
    # bog's hooks and workers record or ignore a failed call, so a guard hit
    # can leave every test passing; fail the run instead.
    calls = guard_calls(session.config.stash[GUARD])
    if calls:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        writer = session.config.get_terminal_writer()
        writer.line("claude ran outside claude_stub:", red=True)
        for call in calls:
            writer.line(f"  {call}")


def pytest_unconfigure(config: pytest.Config) -> None:
    shutil.rmtree(config.stash[GUARD], ignore_errors=True)


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run under `git rebase --exec`, a hook or `git bisect run`, the suite
    inherits variables that would point the tests' git at that repository."""
    for name in GIT_LOCAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def work() -> Iterator[Path]:
    """A throwaway directory under /tmp, not $TMPDIR: inside a Claude Code
    session that is a scratchpad path, which transcripts.SCRATCHPAD_RE
    excludes."""
    path = Path(tempfile.mkdtemp(prefix="bog-test-", dir="/tmp")).resolve()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def now() -> datetime:
    """The tests' clock: functions that judge time take it as an argument."""
    return NOW


# The stub records its argv, cwd, the worker marker, whether an API key
# reached it, its stdin and system prompt with their modes, and the private
# temp tree, then replies from reply-NNN.json, or with keyed.json from the
# first reply whose key its stdin holds: "result" for a successful reply, or
# "raw" stdout; "is_error", "exit", "stderr", "sleep" and "extra"
# (merged into the JSON envelope) shape it.
STUB_SOURCE = r"""
import json, os, sys, time
from pathlib import Path
d = Path(os.environ["FAKE_CLAUDE_DIR"])
tmp = Path(os.environ["TMPDIR"])
mode = lambda st: oct(st.st_mode & 0o777)
def tree():  # calls made at once remove their own temp files mid-walk
    found = {}
    for p in sorted(tmp.rglob("*")):
        try:
            found[str(p.relative_to(tmp))] = mode(p.stat())
        except FileNotFoundError:
            pass
    return found
system = None
if "--system-prompt-file" in sys.argv:
    system = Path(sys.argv[sys.argv.index("--system-prompt-file") + 1])
record = {"argv": sys.argv[1:], "cwd": os.getcwd(), "cwd_entries": os.listdir("."), "cwd_mode": mode(os.stat(".")),
          "marker": os.environ.get("BOG_WORKER"), "api_key": "ANTHROPIC_API_KEY" in os.environ,
          "stdin_mode": mode(os.fstat(0)), "stdin": sys.stdin.read(),
          "system": system.read_text() if system else None, "system_mode": mode(system.stat()) if system else None,
          "tmp_tree": tree(), "pid": os.getpid()}
n = len(list(d.glob("call-*.json")))
while True:  # calls made at once each take a number of their own
    n += 1
    try:
        with open(d / f"call-{n:03d}.json", "x") as f:
            f.write(json.dumps(record))
        break
    except FileExistsError:
        pass
reply, keyed = d / f"reply-{n:03d}.json", d / "keyed.json"
spec = json.loads(reply.read_text()) if reply.exists() else {"raw": "no reply queued", "exit": 1}
if keyed.exists():
    found = [s for needle, s in json.loads(keyed.read_text()) if needle in record["stdin"]]
    spec = found[0] if found else {"raw": "no reply matches", "exit": 1}
if spec.get("sleep"):
    time.sleep(spec["sleep"])
if "raw" in spec:
    sys.stdout.write(spec["raw"])
else:
    model = sys.argv[sys.argv.index("--model") + 1]
    sys.stdout.write(json.dumps({
        "type": "result", "subtype": "success", "is_error": spec.get("is_error", False), "result": spec["result"],
        "duration_ms": 1234, "total_cost_usd": 0.5, "modelUsage": {model: {"inputTokens": 11}},
        "usage": {"input_tokens": 11, "output_tokens": 22, "cache_creation_input_tokens": 33,
                  "cache_read_input_tokens": 44, "service_tier": "standard"}, **spec.get("extra", {})}))
sys.stderr.write(spec.get("stderr", ""))
sys.exit(spec.get("exit", 0))
"""


class StubClaude:
    def __init__(self, root: Path) -> None:
        self.dir = root / "stub"
        self.bin = root / "bin"
        self.tmp = root / "tmp"
        for d in (self.dir, self.bin, self.tmp):
            d.mkdir()
        script = self.bin / "claude"
        script.write_text(f"#!{sys.executable}\n{STUB_SOURCE}")
        script.chmod(0o755)

    def queue(self, *replies: str | dict[str, object]) -> None:
        """Clear the recorded calls and queue replies: a string is a successful
        result, a dict a full reply spec."""
        for p in self.dir.iterdir():
            p.unlink()
        for i, reply in enumerate(replies, 1):
            spec = {"result": reply} if isinstance(reply, str) else reply
            (self.dir / f"reply-{i:03d}.json").write_text(json.dumps(spec))

    def queue_keyed(self, *replies: tuple[str, str | dict[str, object]]) -> None:
        """Clear the recorded calls and answer each call with the first reply
        whose text its stdin holds, whatever order calls made at once come in."""
        self.queue()
        specs = [(needle, {"result": r} if isinstance(r, str) else r) for needle, r in replies]
        (self.dir / "keyed.json").write_text(json.dumps(specs))

    def calls(self) -> list[dict[str, object]]:
        return [cast(dict[str, object], json.loads(p.read_text())) for p in sorted(self.dir.glob("call-*.json"))]

    def tmp_entries(self) -> list[str]:
        return sorted(p.name for p in self.tmp.iterdir())


@pytest.fixture
def claude_stub(work: Path, monkeypatch: pytest.MonkeyPatch) -> StubClaude:
    stub = StubClaude(work)
    # Replaced, not prepended: no test can reach a real `claude`.
    monkeypatch.setenv("PATH", f"{stub.bin}:/usr/bin:/bin")
    monkeypatch.setenv("TMPDIR", str(stub.tmp))
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(stub.dir))
    monkeypatch.delenv("BOG_WORKER", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(stub.tmp))
    return stub
