"""The sweep over a synthetic transcript root, with the stub `claude`."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from itertools import chain, repeat
from pathlib import Path

import pytest

from bog import claude, config, failures, summarize, sweep, transcripts
from bog.state import LOG_DIR, STATE_DIR
from bog.store.files import Memory
from bog.store.store import Store, StoreError
from bog.transcripts import parse_time
from bog.transcripts import top_level_transcripts as listed
from tests.conftest import NOW, StubClaude
from tests.test_summarize import FIRST, QUOTA_REPLY, SECOND
from tests.test_transcripts import T, ts

BAD_REPLY = "not a summary"
# Live capture is on by default; the summary tests keep the sweep to summaries.
LIVE_OFF = "[extract]\nlive = false\n"


@dataclass
class Env:
    root: Path
    transcripts: Path
    home: Path
    project: Path

    def config(self, text: str) -> None:
        (self.root / "config.toml").write_text(text)

    def session(self, sid: str, builder: T) -> Path:
        return builder.write(self.transcripts / "-w-boat-ops" / f"{sid}.jsonl")

    def run(self, now: datetime = NOW) -> sweep.Report | None:
        return sweep.run(self.root, self.transcripts, lambda: now)

    def summaries(self, at: datetime | None = None) -> list[Memory]:
        with Store(self.root) as store:
            return store.memories(at=at, kind="summary")

    def state(self) -> sweep.State:
        return sweep.load_state(self.root)

    def log(self) -> list[dict[str, object]]:
        path = self.root / LOG_DIR / sweep.SWEEP_LOG
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def env(work: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    home = work / "home"
    project = home / "w" / "boat-ops"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    e = Env(work / "bog", work / "projects", home, project)
    e.root.mkdir()
    e.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\n{LIVE_OFF}")
    return e


def conversation(cwd: Path | str, last: float = 40, prompts: int = 3, entrypoint: str = "cli") -> T:
    """A session of `prompts` prompts whose last entry is `last` minutes before NOW."""
    s = T(cwd=str(cwd), entrypoint=entrypoint)
    for i in range(prompts):
        at = last + 2 * (prompts - i)
        s.user(f"Prompt {i} about the bilge pump relay", ts(at))
        s.text(ts(at - 1), f"Reply {i}.")
    s.text(ts(last), "Done.")
    return s


def git(cwd: Path, *args: str) -> None:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    subprocess.run(["git", "-C", str(cwd), *identity, *args], check=True, capture_output=True)


# --- happy paths --------------------------------------------------------------


def test_a_quiet_session_gets_one_summary_for_its_session_dated_to_its_last_entry(
    env: Env, claude_stub: StubClaude
) -> None:
    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST)
    report = env.run()
    assert report is not None and (report.summarized, report.calls, report.left) == (1, 1, 0)
    [memory] = env.summaries()
    assert memory.source["session"] == "s-quiet"
    assert memory.created == parse_time(ts(40))
    assert memory.scope == ("dir:~/w/boat-ops",)
    assert env.state().sessions["s-quiet"].handled_through == parse_time(ts(40))
    assert [(line["session"], line["outcome"]) for line in env.log()] == [("s-quiet", summarize.STORED)]

    claude_stub.queue()
    again = env.run(NOW + timedelta(hours=1))
    assert again is not None and again.calls == 0 and claude_stub.calls() == [], "an unchanged session is done"
    assert len(env.summaries()) == 1


def test_a_continued_session_gets_a_second_summary_that_supersedes_the_first(env: Env, claude_stub: StubClaude) -> None:
    builder = conversation(env.project, last=120)
    env.session("s-1", builder)
    claude_stub.queue(FIRST)
    env.run()
    [first] = env.summaries()

    builder.user("Now add a float switch alarm", ts(50))
    builder.text(ts(45), "Added.")
    env.session("s-1", builder)
    claude_stub.queue(SECOND)
    env.run()
    [second] = env.summaries()
    assert second.supersedes == (first.id,) and second.source["session"] == "s-1"
    assert second.created == parse_time(ts(45))
    assert [m.id for m in env.summaries(at=parse_time(ts(80)))] == [first.id], "as of between them, the first"


def test_a_session_in_a_repo_with_a_remote_is_scoped_by_the_repo(env: Env, claude_stub: StubClaude) -> None:
    git(env.project, "init", "-q", "-b", "main")
    git(env.project, "remote", "add", "origin", "git@git.example:example-org/boat-ops.git")
    env.session("s-repo", conversation(env.project))
    claude_stub.queue(FIRST)
    env.run()
    [memory] = env.summaries()
    assert memory.scope == ("repo:example-org/boat-ops", "dir:~/w/boat-ops")


@pytest.mark.parametrize("worktree", ["boat-ops-worktrees/feat", "boat-ops/.claude/worktrees/feat"])
def test_a_session_from_a_deleted_worktree_is_scoped_by_its_repo(
    env: Env, claude_stub: StubClaude, worktree: str
) -> None:
    git(env.project, "init", "-q", "-b", "main")
    git(env.project, "commit", "-q", "--allow-empty", "-m", "init")
    checkout = env.home / "w" / worktree
    git(env.project, "worktree", "add", "-q", str(checkout))
    env.session("s-wt", conversation(checkout))
    git(env.project, "worktree", "remove", str(checkout))
    claude_stub.queue(FIRST)
    env.run()
    [memory] = env.summaries()
    assert memory.scope == ("dir:~/w/boat-ops",)


def test_sessions_go_oldest_first_and_the_cap_leaves_the_rest_for_the_next_run(
    env: Env, claude_stub: StubClaude
) -> None:
    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\ncap = 2\n{LIVE_OFF}")
    env.session("s-newest", conversation(env.project, last=40))
    env.session("s-oldest", conversation(env.project, last=200))
    env.session("s-middle", conversation(env.project, last=100))
    claude_stub.queue(FIRST, FIRST)
    report = env.run()
    assert report is not None and (report.summarized, report.left) == (2, 1)
    assert [line["session"] for line in env.log()] == ["s-oldest", "s-middle"]
    claude_stub.queue(FIRST)
    env.run()
    assert sorted(str(m.source["session"]) for m in env.summaries()) == ["s-middle", "s-newest", "s-oldest"]


# --- what is left alone -------------------------------------------------------


def test_active_non_interactive_and_pre_watermark_sessions_are_skipped(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-active", conversation(env.project, last=10))
    env.session("s-sdk", conversation(env.project, entrypoint="sdk-cli"))
    no_entrypoint = conversation(env.project)
    for e in no_entrypoint.entries:
        del e["entrypoint"]
    env.session("s-noep", no_entrypoint)
    env.session("s-old", conversation(env.project, last=2 * 24 * 60))
    claude_stub.queue()
    report = env.run()
    assert report is not None and (report.summarized, report.calls) == (0, 0)
    assert claude_stub.calls() == [] and env.summaries() == []
    assert env.state().sessions == {}, "nothing to remember about them"

    claude_stub.queue(FIRST)
    env.run(NOW + timedelta(minutes=30))
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-active"], "quiet now"


def test_with_no_watermark_configured_the_first_run_sets_it(env: Env, claude_stub: StubClaude) -> None:
    env.config(LIVE_OFF)
    env.session("s-before", conversation(env.project, last=40))
    claude_stub.queue()
    env.run()
    assert sweep.load_watermark(env.root) == NOW and claude_stub.calls() == []

    later = NOW + timedelta(hours=2)
    builder = conversation(env.project, last=-60)  # an hour after NOW
    env.session("s-after", builder)
    claude_stub.queue(FIRST)
    env.run(later)
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-after"]
    assert sweep.load_watermark(env.root) == NOW, "set once"


def test_a_lost_state_keeps_the_watermark_the_first_run_set(env: Env, claude_stub: StubClaude) -> None:
    env.config(LIVE_OFF)
    claude_stub.queue()
    env.run()
    (env.root / STATE_DIR / sweep.STATE_FILE).unlink(missing_ok=True)
    env.session("s-after", conversation(env.project, last=-60))  # an hour after NOW
    claude_stub.queue(FIRST)
    env.run(NOW + timedelta(hours=2))
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-after"]
    assert sweep.load_watermark(env.root) == NOW


def test_a_configured_since_wins_over_the_watermark(env: Env, claude_stub: StubClaude) -> None:
    env.config(LIVE_OFF)
    env.session("s-before", conversation(env.project, last=40))
    claude_stub.queue()
    env.run()
    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\n{LIVE_OFF}")
    claude_stub.queue(FIRST)
    env.run(NOW + timedelta(minutes=30))
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-before"]


def test_a_trivial_session_is_handled_without_a_model_call(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-short", conversation(env.project, prompts=2))
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and env.summaries() == []
    assert env.state().sessions["s-short"].handled_through == parse_time(ts(40))
    assert [line["outcome"] for line in env.log()] == [summarize.TRIVIAL]


def test_a_session_with_no_repo_or_dir_scope_is_skipped(env: Env, claude_stub: StubClaude, work: Path) -> None:
    outside = work / "outside-home"
    outside.mkdir()
    env.session("s-outside", conversation(outside))
    claude_stub.queue()
    report = env.run()
    assert report is not None and report.calls == 0 and claude_stub.calls() == []
    entry = env.state().sessions["s-outside"]
    assert (entry.skipped, entry.handled_through) == (sweep.NO_SCOPE, parse_time(ts(40)))


# --- failures -----------------------------------------------------------------


def test_failed_attempts_back_off_and_the_fifth_parks_the_session(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-bad", conversation(env.project))
    when = NOW
    for attempt in range(1, sweep.MAX_ATTEMPTS + 1):
        claude_stub.queue(BAD_REPLY, BAD_REPLY)
        env.run(when)
        entry = env.state().sessions["s-bad"]
        assert entry.attempts == attempt
        backoff = sweep.BACKOFF_BASE * 2 ** (attempt - 1)
        assert entry.next_attempt_at == when + backoff
        claude_stub.queue()
        env.run(when + backoff - timedelta(minutes=1))
        assert claude_stub.calls() == [], "not again before the backoff ends"
        when += backoff
    entry = env.state().sessions["s-bad"]
    assert entry.parked and "summary does not start with Goal:" in (entry.error or "")
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, "s-bad") and "parked" in failure.detail
    assert [sid for sid, _ in sweep.parked(env.root)] == ["s-bad"]

    claude_stub.queue()
    env.run(when + timedelta(days=30))
    assert claude_stub.calls() == [], "a parked session stays parked"


def test_a_parked_session_whose_transcript_grows_starts_over(env: Env, claude_stub: StubClaude) -> None:
    builder = conversation(env.project, last=300)
    env.session("s-bad", builder)
    when = NOW
    for attempt in range(sweep.MAX_ATTEMPTS):
        claude_stub.queue(BAD_REPLY, BAD_REPLY)
        env.run(when)
        when += sweep.BACKOFF_BASE * 2**attempt
    assert env.state().sessions["s-bad"].parked

    builder.user("One more thing", ts(50))
    builder.text(ts(45), "Done.")
    env.session("s-bad", builder)
    claude_stub.queue(FIRST)
    env.run(when)
    entry = env.state().sessions["s-bad"]
    assert (entry.parked, entry.attempts, entry.handled_through) == (False, 0, parse_time(ts(45)))
    assert len(env.summaries()) == 1
    assert failures.outstanding(env.root) == [], "its failure ends with the summary"


def test_a_quota_abort_stops_the_sweep_without_counting_an_attempt(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-first", conversation(env.project, last=100))
    env.session("s-second", conversation(env.project, last=40))
    claude_stub.queue(QUOTA_REPLY)
    report = env.run()
    assert report is not None and report.stopped is not None and "quota" in report.stopped
    assert len(claude_stub.calls()) == 1, "the second session is not tried"
    assert env.state().sessions.get("s-first", sweep.Entry()).attempts == 0
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, sweep.RUN_UNIT)
    assert failures.paused_until(env.root, NOW) is not None

    claude_stub.queue()
    env.run(NOW + timedelta(minutes=5))
    assert claude_stub.calls() == [], "paused"

    claude_stub.queue(FIRST, FIRST)
    env.run(NOW + timedelta(hours=2))
    assert len(env.summaries()) == 2
    assert failures.outstanding(env.root) == [], "a run with no abort ends the sweep's failure"


def timing_out(
    store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
) -> summarize.Outcome:
    raise claude.Abort(claude.TIMEOUT, "model call timed out after 600 s")


def test_a_sessions_second_timeout_is_a_failed_attempt_instead_of_another_abort(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    summarizing = summarize.summarize

    def huge_times_out(
        store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
    ) -> summarize.Outcome:
        if path.stem == "s-huge":
            return timing_out(store, path, scope, model, clock)
        return summarizing(store, path, scope, model, clock)

    monkeypatch.setattr(summarize, "summarize", huge_times_out)
    env.session("s-huge", conversation(env.project, last=100))
    env.session("s-next", conversation(env.project, last=40))
    claude_stub.queue()
    report = env.run()
    assert report is not None and report.stopped is not None and "timeout" in report.stopped
    entry = env.state().sessions["s-huge"]
    assert (entry.timeouts, entry.attempts) == (1, 0)

    claude_stub.queue(FIRST)
    report = env.run(NOW + timedelta(hours=2))
    assert report is not None and report.stopped is None, "the second timeout does not stop the run"
    entry = env.state().sessions["s-huge"]
    assert (entry.timeouts, entry.attempts) == (2, 1) and "timeout" in (entry.error or "")
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-next"]


def test_a_session_that_always_times_out_pauses_background_work_once(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(summarize, "summarize", timing_out)
    env.session("s-huge", conversation(env.project))
    env.run()
    assert failures.paused_until(env.root, NOW) is not None
    when = NOW + failures.DEFAULT_PAUSE
    for attempt in range(1, sweep.MAX_ATTEMPTS + 1):
        report = env.run(when)
        assert report is not None and report.stopped is None
        assert failures.paused_until(env.root, when) is None, f"attempt {attempt} does not pause"
        entry = env.state().sessions["s-huge"]
        assert entry.attempts == attempt
        assert entry.next_attempt_at is not None
        when = entry.next_attempt_at
    assert env.state().sessions["s-huge"].parked


def test_a_session_resumed_while_the_sweep_runs_is_summarized_through_its_new_entry(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = conversation(env.project)
    env.session("s-resumed", builder)
    summarizing = summarize.summarize

    def resumed_first(
        store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
    ) -> summarize.Outcome:
        builder.user("One more thing about the relay", ts(-1))
        env.session("s-resumed", builder)
        return summarizing(store, path, scope, model, clock)

    monkeypatch.setattr(summarize, "summarize", resumed_first)
    later = NOW + timedelta(minutes=2)
    claude_stub.queue(FIRST)
    report = sweep.run(env.root, env.transcripts, partial(next, chain([NOW], repeat(later))))
    assert report is not None and report.stopped is None and report.summarized == 1
    [memory] = env.summaries(at=later)
    assert memory.created == parse_time(ts(-1)) and memory.written_at == later


def test_a_store_error_in_one_session_is_its_failed_attempt_and_the_run_goes_on(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.config(f"never_store = ['(?i)acme corp']\n[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\n{LIVE_OFF}")
    env.session("s-broken", conversation(env.project, last=100))
    env.session("s-fine", conversation(env.project, last=40))
    summarizing = summarize.summarize

    def broken_first(
        store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
    ) -> summarize.Outcome:
        if path.stem == "s-broken":
            raise StoreError("the store refused the summary: scope 'dir:~/w/Acme Corp' holds never_store text")
        return summarizing(store, path, scope, model, clock)

    monkeypatch.setattr(summarize, "summarize", broken_first)
    claude_stub.queue(FIRST)
    report = env.run()
    assert report is not None and report.stopped is None and report.summarized == 1
    entry = env.state().sessions["s-broken"]
    assert entry.attempts == 1 and "refused" in (entry.error or "")
    assert [(line["session"], line["outcome"]) for line in env.log()] == [
        ("s-broken", summarize.FAILED),
        ("s-fine", summarize.STORED),
    ]
    assert "Acme Corp" not in (entry.error or "") and "Acme Corp" not in str(env.log()[0]["detail"])


def test_an_error_not_of_one_sessions_write_ends_the_run_and_charges_no_session(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.session("s-first", conversation(env.project, last=100))
    env.session("s-second", conversation(env.project, last=40))
    tried: list[str] = []

    def disk_full(
        store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
    ) -> summarize.Outcome:
        tried.append(path.stem)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(summarize, "summarize", disk_full)
    assert sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)]) == 1
    assert tried == ["s-first"]
    assert all(e.attempts == 0 for e in env.state().sessions.values())
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, sweep.RUN_UNIT) and "No space" in failure.detail


LATER = NOW + timedelta(minutes=20)


def moving_clock() -> summarize.Clock:
    """NOW at the run's start, LATER for everything after it."""
    return partial(next, chain([NOW], repeat(LATER)))


def seed(env: Env, sid: str, entry: sweep.Entry) -> None:
    sweep.save_state(env.root, sweep.State(sessions={sid: entry}))


def test_a_failed_attempt_takes_its_backoff_failure_and_log_times_from_when_it_failed(
    env: Env, claude_stub: StubClaude
) -> None:
    env.session("s-bad", conversation(env.project))
    seed(env, "s-bad", sweep.Entry(attempts=sweep.MAX_ATTEMPTS - 1, failed_through=parse_time(ts(40))))
    claude_stub.queue(BAD_REPLY, BAD_REPLY)
    sweep.run(env.root, env.transcripts, moving_clock())
    entry = env.state().sessions["s-bad"]
    assert entry.parked
    assert entry.next_attempt_at == LATER + sweep.BACKOFF_BASE * 2 ** (sweep.MAX_ATTEMPTS - 1)
    [failure] = failures.outstanding(env.root)
    assert failure.first == LATER
    assert env.log()[0]["at"] == LATER.isoformat()


def test_a_timeout_abort_takes_its_failure_and_pause_times_from_when_it_happened(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(summarize, "summarize", timing_out)
    env.session("s-huge", conversation(env.project))
    sweep.run(env.root, env.transcripts, moving_clock())
    [failure] = failures.outstanding(env.root)
    assert failure.first == LATER
    assert failures.paused_until(env.root, NOW) == LATER + failures.DEFAULT_PAUSE


def test_a_counted_timeout_backs_off_from_when_it_happened(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(summarize, "summarize", timing_out)
    env.session("s-huge", conversation(env.project))
    seed(env, "s-huge", sweep.Entry(timeouts=sweep.TIMEOUTS_BEFORE_FAILED - 1, failed_through=parse_time(ts(40))))
    sweep.run(env.root, env.transcripts, moving_clock())
    assert env.state().sessions["s-huge"].next_attempt_at == LATER + sweep.BACKOFF_BASE


def test_a_timeout_after_the_transcript_grows_stops_the_run_again(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(summarize, "summarize", timing_out)
    builder = conversation(env.project, last=100)
    env.session("s-huge", builder)
    env.run()
    builder.user("One more thing", ts(50))
    builder.text(ts(45), "Done.")
    env.session("s-huge", builder)
    report = env.run(NOW + failures.DEFAULT_PAUSE)
    assert report is not None and report.stopped is not None, "the count starts over"
    entry = env.state().sessions["s-huge"]
    assert (entry.timeouts, entry.attempts) == (1, 0)


def test_a_sessions_timeout_count_survives_its_ordinary_failed_attempts(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes = iter(["timeout", "failed", "timeout"])

    def timeout_then_failure(
        store: Store, path: Path, scope: tuple[str, ...], model: str, clock: summarize.Clock
    ) -> summarize.Outcome:
        if next(outcomes) == "timeout":
            return timing_out(store, path, scope, model, clock)
        return summarize.Outcome(summarize.FAILED, "summary does not start with Goal:")

    monkeypatch.setattr(summarize, "summarize", timeout_then_failure)
    env.session("s-huge", conversation(env.project))
    env.run()
    when = NOW + failures.DEFAULT_PAUSE
    env.run(when)
    assert env.state().sessions["s-huge"].attempts == 1
    report = env.run(when + sweep.BACKOFF_BASE)
    assert report is not None and report.stopped is None, "its second timeout is counted, not another abort"
    entry = env.state().sessions["s-huge"]
    assert (entry.timeouts, entry.attempts) == (sweep.TIMEOUTS_BEFORE_FAILED, 2)


def test_an_invalid_config_ends_the_run_with_a_failure_recorded(env: Env) -> None:
    env.config("never_store = [\n")
    assert sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)]) == 1
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, sweep.RUN_UNIT) and "invalid TOML" in failure.detail


def test_a_session_whose_scope_git_could_not_find_is_left_for_the_next_run(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.session("s-quiet", conversation(env.project))
    monkeypatch.setenv("PATH", str(claude_stub.bin))  # no git
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and "s-quiet" not in env.state().sessions

    monkeypatch.setenv("PATH", f"{claude_stub.bin}:/usr/bin:/bin")
    claude_stub.queue(FIRST)
    env.run(NOW + timedelta(hours=1))
    assert [str(m.source["session"]) for m in env.summaries()] == ["s-quiet"]


def test_a_transcript_removed_after_the_listing_is_skipped(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.session("s-quiet", conversation(env.project))

    def with_one_gone(root: Path) -> list[Path]:
        return [*listed(root), Path(root) / "-w-boat-ops" / "s-gone.jsonl"]

    monkeypatch.setattr(transcripts, "top_level_transcripts", with_one_gone)
    claude_stub.queue(FIRST)
    report = env.run()
    assert report is not None and report.summarized == 1


def test_an_error_that_ends_the_run_is_recorded_with_never_store_text_withheld(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.config(f"never_store = ['(?i)acme corp']\n{LIVE_OFF}")

    def unreadable(root: Path) -> sweep.State:
        raise RuntimeError("cannot read the state kept for Acme Corp")

    monkeypatch.setattr(sweep, "load_state", unreadable)
    assert sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)]) == 1
    [failure] = failures.outstanding(env.root)
    assert "cannot read the state" in failure.detail and "Acme Corp" not in failure.detail


def test_a_sweep_already_running_makes_another_exit_at_once(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-quiet", conversation(env.project))
    state = env.root / STATE_DIR
    state.mkdir(exist_ok=True)
    fd = os.open(state / sweep.LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        claude_stub.queue()
        assert env.run() is None
        assert claude_stub.calls() == []
    finally:
        os.close(fd)


def test_an_unreadable_state_file_stops_the_sweep_and_is_left_as_it_is(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-quiet", conversation(env.project))
    path = env.root / STATE_DIR / sweep.STATE_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text("{not json")
    claude_stub.queue()
    assert sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)]) == 1
    assert path.read_text() == "{not json" and claude_stub.calls() == []
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, sweep.RUN_UNIT) and "state" in failure.detail


def test_an_unreadable_watermark_stops_the_sweep_and_is_left_as_it_is(env: Env, claude_stub: StubClaude) -> None:
    env.config(LIVE_OFF)
    env.session("s-quiet", conversation(env.project))
    path = env.root / STATE_DIR / sweep.WATERMARK_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text("{not json")
    claude_stub.queue()
    assert sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)]) == 1
    assert path.read_text() == "{not json" and claude_stub.calls() == []
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.JOB, sweep.RUN_UNIT) and str(path) in failure.detail


def test_the_state_and_log_are_private(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST)
    previous = os.umask(0o022)
    try:
        sweep.main(["--root", str(env.root), "--transcripts", str(env.transcripts)])
    finally:
        os.umask(previous)
    for path in (env.root / STATE_DIR / sweep.STATE_FILE, env.root / LOG_DIR / sweep.SWEEP_LOG):
        assert oct(path.stat().st_mode & 0o777) == "0o600"


def test_a_lost_state_makes_no_model_call_for_a_session_already_summarized(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST)
    env.run()
    (env.root / STATE_DIR / sweep.STATE_FILE).unlink()
    claude_stub.queue()
    env.run(NOW + timedelta(hours=1))
    assert claude_stub.calls() == [], "its summary ends at its last entry: nothing new to fold in"
    assert len(env.summaries()) == 1
    assert env.state().sessions["s-quiet"].handled_through == parse_time(ts(40))


def test_a_sweep_summary_is_among_the_recent_sessions_at_the_next_start_in_its_repo(
    env: Env, claude_stub: StubClaude
) -> None:
    from bog.config import Config
    from bog.context import detect
    from bog.session_start import SESSIONS, session_start

    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST)
    env.run()
    [memory] = env.summaries()
    with Store(env.root) as store:
        text = session_start(store, detect(env.project, Config()), NOW + timedelta(hours=1))
    assert f"{SESSIONS}\n\n- bog:{memory.id} summary, 0d: Fix the bilge pump relay" in text


# --- live capture: extracting quiet sessions ------------------------------------

LESSONS_NONE = json.dumps({"lessons": []})


def live(env: Env, extra: str = "") -> None:
    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\n\n[extract]\nlive = true\n{extra}")


def drafts(claude_stub: StubClaude) -> list[str]:
    """The draft calls' messages, in the order they were made."""
    return [str(c["stdin"]) for c in claude_stub.calls() if "<span part=" in str(c["stdin"])]


def extracted(env: Env) -> list[str]:
    return [str(line["session"]) for line in env.log() if str(line["outcome"]).startswith("extract ")]


def through(env: Env, sid: str) -> str | None:
    from bog import state

    return state.load_span(env.root, sid).through


def test_with_live_capture_off_the_sweep_extracts_nothing(env: Env, claude_stub: StubClaude) -> None:
    env.session("s-quiet", conversation(env.project, prompts=2))
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and through(env, "s-quiet") is None


def test_the_sweep_extracts_quiet_sessions_oldest_first(env: Env, claude_stub: StubClaude) -> None:
    live(env)
    newer = conversation(env.project, last=40, prompts=2)
    older = conversation(env.project, last=120, prompts=2)
    env.session("s-newer", newer)
    env.session("s-older", older)
    claude_stub.queue(LESSONS_NONE, LESSONS_NONE)
    report = env.run()
    assert report is not None and report.extracted == 2
    assert extracted(env) == ["s-older", "s-newer"]
    assert (through(env, "s-older"), through(env, "s-newer")) == (older.entries[-1]["uuid"], newer.entries[-1]["uuid"])

    claude_stub.queue()
    env.run(NOW + timedelta(hours=1))
    assert claude_stub.calls() == [], "a session already fully extracted is skipped"


def test_the_sweep_summarizes_and_extracts_a_session(env: Env, claude_stub: StubClaude) -> None:
    live(env)
    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST, LESSONS_NONE)
    env.run()
    assert len(env.summaries()) == 1 and len(drafts(claude_stub)) == 1


def test_the_sweep_leaves_a_session_active_within_the_extract_quiet_window(env: Env, claude_stub: StubClaude) -> None:
    live(env, "quiet_minutes = 60\n")
    env.session("s-recent", conversation(env.project, last=40, prompts=2))
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and through(env, "s-recent") is None
    claude_stub.queue(LESSONS_NONE)
    env.run(NOW + timedelta(minutes=30))
    assert len(drafts(claude_stub)) == 1


@pytest.mark.parametrize("entrypoint", ["sdk-cli", None])
def test_the_sweep_never_extracts_a_session_no_person_ran(
    env: Env, claude_stub: StubClaude, entrypoint: str | None
) -> None:
    live(env)
    s = conversation(env.project, prompts=2, entrypoint=entrypoint or "cli")
    if entrypoint is None:
        for e in s.entries:
            del e["entrypoint"]
    env.session("s-other", s)
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and through(env, "s-other") is None


def test_during_a_rebuild_the_sweep_extracts_nothing(env: Env, claude_stub: StubClaude) -> None:
    from bog import state

    live(env)
    env.session("s-quiet", conversation(env.project, prompts=2))
    state.start_rebuild(env.root, NOW)
    claude_stub.queue()
    env.run()
    assert claude_stub.calls() == [] and through(env, "s-quiet") is None


def test_a_failed_extraction_in_the_sweep_is_recorded_until_the_session_next_succeeds(
    env: Env, claude_stub: StubClaude
) -> None:
    live(env)
    env.session("s-quiet", conversation(env.project, prompts=2))
    claude_stub.queue(BAD_REPLY, BAD_REPLY)
    env.run()
    assert {(f.job, f.unit) for f in failures.outstanding(env.root)} == {("extract", "s-quiet")}
    claude_stub.queue(LESSONS_NONE)
    env.run(NOW + timedelta(minutes=20))
    assert failures.outstanding(env.root) == []


def test_an_extraction_abort_stops_the_sweep_and_pauses(env: Env, claude_stub: StubClaude) -> None:
    live(env)
    env.session("s-first", conversation(env.project, last=100, prompts=2))
    env.session("s-second", conversation(env.project, last=40, prompts=2))
    claude_stub.queue(QUOTA_REPLY)
    report = env.run()
    assert report is not None and report.stopped is not None and "quota" in report.stopped
    assert len(claude_stub.calls()) == 1, "the second session is not tried"
    assert {(f.job, f.unit) for f in failures.outstanding(env.root)} == {("extract", "s-first")}
    assert failures.paused_until(env.root, NOW) is not None


def test_the_sweep_extracts_at_most_its_cap_of_sessions_and_leaves_the_rest_for_the_next_run(
    env: Env, claude_stub: StubClaude
) -> None:
    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\ncap = 1\n\n[extract]\nlive = true\n")
    env.session("s-older", conversation(env.project, last=120, prompts=2))
    env.session("s-newer", conversation(env.project, last=40, prompts=2))
    claude_stub.queue(LESSONS_NONE)
    env.run()
    assert extracted(env) == ["s-older"]
    claude_stub.queue(LESSONS_NONE)
    env.run(NOW + timedelta(minutes=20))
    assert extracted(env) == ["s-older", "s-newer"]


def test_a_session_parked_at_its_last_entry_takes_no_cap_slot(env: Env, claude_stub: StubClaude) -> None:
    from bog import state

    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\ncap = 1\n\n[extract]\nlive = true\n")
    older = conversation(env.project, last=120, prompts=2)
    env.session("s-parked", older)
    env.session("s-newer", conversation(env.project, last=40, prompts=2))
    last = str(older.entries[-1]["uuid"])
    state.save_span(env.root, "s-parked", state.SpanState(attempts=5, parked=True, parked_at=last, error="bad"))
    claude_stub.queue(LESSONS_NONE)
    report = env.run()
    assert report is not None and report.extracted == 1
    assert extracted(env) == ["s-newer"]


def test_the_sweep_extracts_no_session_whose_last_message_is_before_its_watermark_start(
    env: Env, claude_stub: StubClaude
) -> None:
    live(env)
    env.session("s-before", conversation(env.project, last=2 * 24 * 60, prompts=2))
    env.session("s-after", conversation(env.project, last=40, prompts=2))
    claude_stub.queue(LESSONS_NONE)
    env.run()
    assert extracted(env) == ["s-after"]
    assert through(env, "s-before") is None and len(drafts(claude_stub)) == 1


def test_a_session_parked_behind_its_last_entry_is_extracted_and_takes_a_cap_slot(
    env: Env, claude_stub: StubClaude
) -> None:
    from bog import state

    env.config(f"[sweep]\nsince = {(NOW - timedelta(days=1)).isoformat()}\ncap = 1\n\n[extract]\nlive = true\n")
    grown = conversation(env.project, last=120, prompts=2)
    env.session("s-grown", grown)
    env.session("s-newer", conversation(env.project, last=40, prompts=2))
    earlier = str(grown.entries[-2]["uuid"])
    state.save_span(env.root, "s-grown", state.SpanState(attempts=5, parked=True, parked_at=earlier, error="bad"))
    claude_stub.queue(LESSONS_NONE)
    report = env.run()
    assert report is not None and report.extracted == 1
    assert extracted(env) == ["s-grown"]
    assert through(env, "s-grown") == grown.entries[-1]["uuid"] and not state.load_span(env.root, "s-grown").parked


# --- retention ----------------------------------------------------------------


def old_session(env: Env, sid: str = "s-closed") -> Path:
    from bog.state import SPAN_FILE, session_dir

    directory = session_dir(env.root, sid)
    directory.mkdir(parents=True)
    (directory / "request.json").write_text("{}")
    (directory / SPAN_FILE).write_text("{}")
    at = (NOW - timedelta(hours=25)).timestamp()
    for path in (directory / "request.json", directory / SPAN_FILE, directory):
        os.utime(path, (at, at))
    return directory


def old_log_line(env: Env) -> Path:
    path = env.root / LOG_DIR / "injections.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"at": (NOW - timedelta(days=400)).isoformat()}) + "\n")
    return path


def retention_stamp(env: Env) -> dict[str, object] | None:
    from bog.state import read_json

    return read_json(env.root / STATE_DIR / sweep.RETENTION_STAMP)


def test_a_sweep_with_no_retention_stamp_prunes_trims_and_writes_it(env: Env, claude_stub: StubClaude) -> None:
    directory = old_session(env)
    log = old_log_line(env)
    env.run()
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json"]
    assert log.read_text() == ""
    assert retention_stamp(env) == {"at": NOW.isoformat()}


def test_a_sweep_within_a_day_of_the_stamp_does_not_prune(env: Env, claude_stub: StubClaude) -> None:
    env.run(NOW - timedelta(hours=23))
    directory = old_session(env)
    log = old_log_line(env)
    env.run()
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json", "request.json"]
    assert log.read_text() != ""
    env.run(NOW + timedelta(hours=1))
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json"]
    assert retention_stamp(env) == {"at": (NOW + timedelta(hours=1)).isoformat()}


def test_retention_runs_while_background_work_is_paused(env: Env, claude_stub: StubClaude) -> None:
    failures.pause(env.root, NOW, "usage limit reached")
    directory = old_session(env)
    report = env.run()
    assert report is not None and report.stopped == "paused"
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json"]


def test_a_session_open_in_claude_code_beside_the_transcripts_is_not_pruned(env: Env, claude_stub: StubClaude) -> None:
    from tests.test_running import STARTED, Processes, instance

    directory = old_session(env)
    instances = env.transcripts.parent / "sessions"
    instances.mkdir()
    instance(instances, 101, session="s-closed")
    processes = Processes({101: STARTED})
    sweep.run(env.root, env.transcripts, lambda: NOW, processes)
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json", "request.json"]
    assert processes.asked == [{101}]


def test_a_failed_retention_is_recorded_and_the_sweep_goes_on(
    env: Env, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bog import retention

    trim, broken = retention.trim_logs, [True]

    def trim_logs(root: Path, now: datetime, keep: timedelta) -> None:
        if broken:
            raise OSError(errno.EACCES, "Permission denied")
        trim(root, now, keep)

    monkeypatch.setattr(retention, "trim_logs", trim_logs)
    env.session("s-quiet", conversation(env.project))
    claude_stub.queue(FIRST)
    report = env.run()
    assert report is not None and report.summarized == 1
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.RETENTION_JOB, sweep.RUN_UNIT)
    assert "Permission denied" in failure.detail

    broken.clear()
    claude_stub.queue()
    env.run(NOW + timedelta(hours=1))
    assert failures.outstanding(env.root) != [], "retried a day later, not at the next sweep"
    env.run(NOW + timedelta(days=1))
    assert failures.outstanding(env.root) == []


def test_an_instance_check_that_fails_is_recorded_and_cleared_once_it_works(env: Env, claude_stub: StubClaude) -> None:
    from tests.test_running import STARTED, Processes

    directory = old_session(env)
    instances = env.transcripts.parent / "sessions"
    instances.mkdir()
    unknown = instances / "101.json"
    unknown.write_text(json.dumps({"process": 101, "session": "s-closed", "state": "idle"}))
    processes = Processes({101: STARTED})
    sweep.run(env.root, env.transcripts, lambda: NOW, processes)
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json", "request.json"]
    [failure] = failures.outstanding(env.root)
    assert (failure.job, failure.unit) == (sweep.RETENTION_JOB, sweep.RUN_UNIT)
    assert "cannot tell which sessions are open, so pruning has stopped" in failure.detail
    assert "101.json" in failure.detail

    unknown.unlink()
    sweep.run(env.root, env.transcripts, lambda: NOW + timedelta(hours=1), processes)
    assert failures.outstanding(env.root) != [], "retried a day later, not at the next sweep"
    sweep.run(env.root, env.transcripts, lambda: NOW + timedelta(days=1), processes)
    assert failures.outstanding(env.root) == []
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json"]


def test_an_invalid_config_skips_retention_until_it_is_fixed(env: Env, claude_stub: StubClaude) -> None:
    directory = old_session(env)
    env.config("[retention]\nsession_hours = 0\n")
    with pytest.raises(config.ConfigError, match=r"retention\.session_hours"):
        env.run()
    assert retention_stamp(env) is None
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json", "request.json"]
    env.config(LIVE_OFF)
    env.run(NOW + timedelta(minutes=15))
    assert sorted(p.name for p in directory.iterdir()) == ["extract.json"]
