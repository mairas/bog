"""A synthetic root and projects directory for `bog serve` that reach every
state of its page: a running session with auto, explicit and captured
entries and subagent runs, one of them given an auto-recall, one where bog delivered nothing, one where bog was
not active, one with hundreds of subagent runs, one whose transcript is gone
and whose subagent delivery has no run, a summary, a superseded, a retired and a missing memory, and enough sessions
for "Show older". A sessions directory holds a Claude Code instance busy in
one session and idle ones in two others, the running session among them; the
session where bog delivered nothing was active minutes ago but has none, so it
is closed. From the command line every instance names pid 1, which is always
alive, with its start time, so they count as running.

Times are relative to the moment it runs, so the running session shows Live
and its pending search "waiting for result" for five minutes after a build:

    .venv/bin/python -m tests.serve_data /tmp/bog-ui
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from bog import injection_log, render
from bog.cli import line as cli_line
from bog.running import process_starts
from bog.store.files import Memory
from bog.store.store import Draft, Store
from tests.eval.builder import STEP
from tests.eval.builder import T as Transcript

MCP = "mcp__plugin_bog_bog__"
# What the MCP server answered a save missing its title with its scope a string,
# from before save took one scope as a string.
VALIDATION_ERROR = (
    "Error executing tool save: 2 validation errors for saveArguments\n"
    "title\n"
    "  Field required [type=missing, input_value={'kind': 'decision'}, input_type=dict]\n"
    "    For further information visit https://errors.pydantic.dev/2.14/v/missing\n"
    "scope\n"
    "  Input should be a valid list [type=list_type, input_value='repo:example/harbor-api', input_type=str]\n"
    "    For further information visit https://errors.pydantic.dev/2.14/v/list_type\n"
)
# Longer than the feed's cap, with no break to wrap at.
LONG_PATH = "/work/example/harbor-api/" + "-".join(["tide-table-cache-shard"] * 12) + ".sqlite"

HARBOR = "7f3c2a91-4b1d-4e0a-9c55-0d2f6a8b1c01"
CHART = "3b9e0c77-8a2f-4c61-b0d4-5e7f9a1b2c02"
PCB = "6d2e9a10-1c3b-4f5e-8a7d-9b0c2d4e6f03"
SIGNAL = "c0d1e5b4-2a6f-4b8c-9d1e-3f5a7b9c0d04"
NOTES = "19ab44fe-5c7d-4e9f-a1b3-c5d7e9f1a305"
STATION = "5e6f7a8b-9c0d-4e1f-a2b3-c4d5e6f7a806"
GONE = "0a0b0c0d-1e2f-4a3b-8c4d-5e6f7a8b9c07"
# The instances' process in a test, which stubs the process table.
INSTANCE_PID = 4242
INSTANCE_START = "Wed Dec  9 17:36:20 2026"
FILLER_SESSIONS = 60
SIGNAL_RUNS = 320
SIGNAL_RECALL_EVERY = 40


@dataclass(frozen=True)
class Built:
    root: Path
    projects: Path
    sessions: Path
    memories: dict[str, int]


def build(directory: Path, now: datetime, process: tuple[int, str] = (INSTANCE_PID, INSTANCE_START)) -> Built:
    """`process` is the pid and start time the running instances name."""
    root, projects, sessions = directory / "bog", directory / "projects", directory / "sessions"
    projects.mkdir(parents=True)
    sessions.mkdir()
    _instance(sessions, process, 1, PCB, "/work/example/pcb-notes", "idle")
    _instance(sessions, process, 2, SIGNAL, "/work/example/signal-dash", "busy")
    _instance(sessions, process, 3, HARBOR, "/work/example/harbor-api", "idle")
    m = _memories(root, now)
    _harbor(root, projects, now, m)
    _chart(root, projects, now)
    _pcb(projects, now)
    _signal(root, projects, now, m)
    _notes(root, projects, now, m)
    _station(root, projects, now, m)
    _gone(root, now, m)
    _filler(projects, now)
    with Store(root) as store:
        store.retire([m["paging"].id])
    return Built(root, projects, sessions, {name: memory.id for name, memory in m.items()})


def _instance(sessions: Path, process: tuple[int, str], n: int, sid: str, cwd: str, status: str) -> None:
    pid, started = process
    data = {"pid": pid, "sessionId": sid, "cwd": cwd, "entrypoint": "cli", "procStart": started, "status": status}
    (sessions / f"{n}.json").write_text(json.dumps(data))


# --- the store -------------------------------------------------------------------------


def _memories(root: Path, now: datetime) -> dict[str, Memory]:
    harbor = ("repo:example/harbor-api",)
    with Store(root) as store:

        def save(name: str, draft: Draft) -> tuple[str, Memory]:
            return name, store.save(draft, now)

        def extracted(session: str, provenance: str) -> dict[str, str | tuple[str, ...]]:
            return {
                "type": "extracted",
                "session": session,
                "span_end": "e40",
                "generation": "1",
                "provenance": provenance,
                "cites": ("e38",),
                "prompt": "extract-v1",
            }

        m = dict(
            [
                save(
                    "rate",
                    Draft(
                        "note",
                        "Tide provider rate limit",
                        "Tide provider rate limit is 60 requests a minute per key.",
                        "Rate limit documented on the provider status page.",
                        scope=("everywhere",),
                        created=now - timedelta(days=90),
                        source={"type": "imported"},
                    ),
                ),
                save(
                    "stdlib",
                    Draft(
                        "preference",
                        "Stdlib caches over a caching dependency",
                        "Prefer stdlib functools caches over adding a caching dependency.",
                        "A dependency needs a licence check; lru_cache and a TTL wrapper cover the cases so far.",
                        scope=("lang:python",),
                        created=now - timedelta(days=40),
                    ),
                ),
                save(
                    "cache6h",
                    Draft(
                        "decision",
                        "Cache tide tables for 6 hours",
                        "Cache tide tables per station for 6 hours; the provider updates them twice a day.",
                        "Six hours keeps at most one stale window per update. Invalidate on station list change.",
                        scope=harbor,
                        created=now - timedelta(days=12),
                    ),
                ),
                save(
                    "paging",
                    Draft(
                        "learning",
                        "Station list pages silently",
                        "The station list endpoint paginates at 200 entries without saying so.",
                        "Found while counting stations; the response has no next link.",
                        scope=harbor,
                        created=now - timedelta(days=61),
                        source=extracted(GONE, "tool"),
                    ),
                ),
                save(
                    "tide_int",
                    Draft(
                        "learning",
                        "Station ids are integers",
                        "Station ids are integers in the tide feed.",
                        "Station ids come as integers.",
                        scope=harbor,
                        created=now - timedelta(days=9),
                        source=extracted(GONE, "session"),
                    ),
                ),
            ]
        )
        m["tide_text"] = store.supersede(
            m["tide_int"].id,
            Draft(
                "learning",
                "Station ids are text",
                "The tide feed returns station ids as strings with leading zeros; "
                "parse them as text, never as integers.",
                "The parser cast station ids to int and dropped the zeros, so 0042 and 42 collided.\n"
                "Keep them as text end to end; the database column is TEXT.",
                scope=harbor,
                created=now - timedelta(hours=28),
                source=extracted(STATION, "tool"),
            ),
            now,
        )
        m["saved"] = store.save(
            Draft(
                "decision",
                "Invalidate the tide cache on station list updates",
                "Invalidate the tide cache from the station list update, not on a timer alone.",
                "The station list changes rarely but breaks every cached table when it does.",
                scope=harbor,
                created=now - timedelta(hours=4, minutes=14),
            ),
            now,
        )
        for name, title, summary, provenance in (
            (
                "ext1",
                "Tide provider honours If-Modified-Since",
                "The tide provider sends a 304 for unchanged tables when given If-Modified-Since.",
                "tool",
            ),
            (
                "ext2",
                "lru_cache has no expiry",
                "functools.lru_cache holds tables past their 6-hour window unless wrapped with a TTL.",
                "session",
            ),
        ):
            m[name] = store.save(
                Draft(
                    "learning",
                    title,
                    summary,
                    f"{summary}\nSeen while measuring the cache.",
                    scope=harbor,
                    created=now - timedelta(hours=1, minutes=57),
                    source=extracted(HARBOR, provenance),
                ),
                now,
            )
        m["summary"] = store.save(
            Draft(
                "summary",
                "Windlass wiring checklist",
                "Turned the anchor windlass wiring notes into a checklist; the breaker size is still open.",
                "Goal: a checklist from the windlass notes.\nDone: the checklist.\nOpen: the breaker size.",
                scope=("dir:~/notes",),
                created=now - timedelta(hours=26, minutes=13),
                source={"type": "summary", "session": NOTES, "through": "e12", "prompt": "summary-v1"},
            ),
            now,
        )
    return m


# --- transcripts -----------------------------------------------------------------------


def _session(sid: str, cwd: str, start: datetime, prompt: str) -> Transcript:
    s = Transcript(cwd=cwd, session=sid, start=start - STEP)
    s.prompt(prompt)
    return s


def _at(s: Transcript, when: datetime) -> None:
    """The next entry is written at `when`."""
    s.clock = when - STEP


def _write(projects: Path, s: Transcript, written: datetime, branch: str = "main") -> Path:
    for entry in s.entries:
        entry["gitBranch"] = branch
    project = s.cwd.replace("/", "-")
    path = s.write(projects / project / f"{s.session}.jsonl")
    _pin(path, written)
    return path


def _pin(path: Path, written: datetime) -> None:
    os.utime(path, (written.timestamp(), written.timestamp()))


def _run(
    main: Path,
    n: int,
    start: datetime,
    agent_type: str,
    description: str,
    finished: bool = True,
) -> tuple[Transcript, Path]:
    """A subagent run's builder and transcript path; its meta file is written now."""
    run = Transcript(cwd="/work", session=main.stem, start=start - STEP)
    # Uuids and call ids are unique across a session's transcripts; the builder's restart at 1.
    run.n = run.tools = 1000 * n
    run.prompt(description)
    directory = main.with_suffix("") / "subagents"
    directory.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {"agentType": agent_type, "description": description}
    if finished:
        meta["finished"] = True
    meta_path = directory / f"agent-a{n:04d}.meta.json"
    meta_path.write_text(json.dumps(meta))
    return run, directory / f"agent-a{n:04d}.jsonl"


def _end_run(run: Transcript, path: Path, written: datetime) -> None:
    run.write(path)
    _pin(path, written)
    _pin(path.with_name(path.name.removesuffix(".jsonl") + ".meta.json"), written)


def _search_result(memories: list[Memory], now: datetime) -> list[object]:
    return [{"type": "text", "text": render.recall_block(memories, now)}]


def _get_result(memory: Memory, now: datetime, successor: int | None) -> list[object]:
    return [{"type": "text", "text": render.detail(memory, now, successor)}]


def _log(root: Path, at: datetime, sid: str, event: str, ids: tuple[int, ...] = (), ms: int = 30) -> None:
    since = None if event == "SessionStart" else ms
    injection_log.append(root, at, sid, "p1", event, ids, ms if event == "SessionStart" else 12, since)


def _agent_log(root: Path, at: datetime, sid: str, agent: str, ids: tuple[int, ...]) -> None:
    """A delivery to a general-purpose subagent after its tools."""
    injection_log.append(root, at, sid, "p1", "PostToolBatch", ids, 14, None, agent=agent, agent_type="general-purpose")


def _harbor(root: Path, projects: Path, now: datetime, m: dict[str, Memory]) -> None:
    start = now - timedelta(hours=5)
    s = _session(
        HARBOR,
        "/work/example/harbor-api",
        start,
        "Add a cache for the tide table lookups and invalidate it when the station list changes",
    )
    _log(
        root, start + timedelta(seconds=4), HARBOR, "SessionStart", (m["cache6h"].id, m["stdlib"].id, m["rate"].id), 48
    )
    _log(root, start + timedelta(seconds=40), HARBOR, "PostToolBatch", (m["tide_text"].id,), 6100)
    _at(s, now - timedelta(hours=4, minutes=58))
    tid = s.call(MCP + "search", query="tide cache invalidation")
    s.result(tid, _search_result([m["cache6h"], m["paging"]], now))
    _log(root, now - timedelta(hours=4, minutes=41), HARBOR, "UserPromptSubmit", (m["stdlib"].id,), 22)
    for minutes in (4 * 60 + 40, 4 * 60 + 20, 3 * 60, 2 * 60 + 10, 90, 45):
        _log(root, now - timedelta(minutes=minutes), HARBOR, "PostToolBatch")
        _log(root, now - timedelta(minutes=minutes - 1), HARBOR, "UserPromptSubmit")

    main_path = projects / "-work-example-harbor-api" / f"{HARBOR}.jsonl"
    explore_start = now - timedelta(hours=4, minutes=32)
    _at(s, explore_start - STEP)
    s.call("Agent", description="Find where tide tables are fetched", subagent_type="Explore", prompt="p")
    run, path = _run(main_path, 1, explore_start, "Explore", "Find where tide tables are fetched")
    _at(run, explore_start + timedelta(minutes=2))
    run.text("Fetched in tides/client.py.")
    _end_run(run, path, explore_start + timedelta(minutes=2))

    _at(s, now - timedelta(hours=4, minutes=15))
    s.result(s.call(MCP + "save", kind="decision", scope="repo:example/harbor-api"), VALIDATION_ERROR, is_error=True)
    _at(s, now - timedelta(hours=4, minutes=14))
    s.result(
        s.call(MCP + "save", kind="decision", title="Invalidate"),
        [{"type": "text", "text": f"bog:{m['saved'].id} saved"}],
    )
    _at(s, now - timedelta(hours=4, minutes=12))
    s.result(s.call(MCP + "search", query="tide table path"), f"index unreadable: {LONG_PATH}", is_error=True)
    _at(s, now - timedelta(hours=4, minutes=10))
    tid = s.call(MCP + "get", id=str(m["tide_int"].id))
    s.result(tid, _get_result(m["tide_int"], now, m["tide_text"].id))

    recall_start = now - timedelta(hours=4, minutes=7)
    run, path = _run(main_path, 2, recall_start, "bog:bog-recall", "Earlier findings on station list paging")
    _at(run, recall_start + timedelta(seconds=13))
    ghost = Memory(
        id=99999,
        kind="learning",
        title="Gone",
        summary="A memory the store no longer has.",
        created=now - timedelta(days=70),
        written_at=now - timedelta(days=70),
        source={"type": "explicit"},
    )
    tid = run.call(MCP + "search", query="station list pagination")
    run.result(tid, _search_result([m["paging"], ghost], now))
    tid = run.call(MCP + "get", id=str(m["paging"].id))
    run.result(tid, _get_result(m["paging"], now, None))
    run.result(run.call(MCP + "get", id="77777"), "Error executing tool get: no memory bog:77777", is_error=True)
    _end_run(run, path, recall_start + timedelta(seconds=50))

    review_start = now - timedelta(hours=3, minutes=52)
    run, path = _run(main_path, 3, review_start, "correctness-reviewer", "Review the tide cache change")
    _at(run, review_start + timedelta(minutes=6))
    run.text("No findings.")
    _end_run(run, path, review_start + timedelta(minutes=6))

    implement_start = now - timedelta(hours=3, minutes=30)
    _at(s, implement_start - STEP)
    description = "Invalidate the tide cache on station list updates"
    s.call("Agent", description=description, subagent_type="general-purpose", prompt="p")
    run, path = _run(main_path, 5, implement_start, "general-purpose", description)
    _at(run, implement_start + timedelta(seconds=40))
    tid = run.call(MCP + "search", query="station list update")
    run.result(tid, _search_result([m["saved"]], now))
    _agent_log(
        root, implement_start + timedelta(minutes=1, seconds=10), HARBOR, "a0005", (m["cache6h"].id, m["stdlib"].id)
    )
    _at(run, implement_start + timedelta(minutes=3))
    tid = run.call(MCP + "get", id=str(m["cache6h"].id))
    run.result(tid, _get_result(m["cache6h"], now, None))
    _end_run(run, path, implement_start + timedelta(minutes=6))

    _at(s, now - timedelta(hours=2, minutes=32))
    s.result(s.call("Bash", command='bog transcripts search "station ids"'), "2 sessions match.")
    _log(root, now - timedelta(minutes=30), HARBOR, "PostToolBatch", (m["rate"].id,), 7800)
    _at(s, now - timedelta(seconds=90))
    s.call(MCP + "search", query="cache hit rate")

    bench_start = now - timedelta(seconds=60)
    run, path = _run(main_path, 4, bench_start, "general-purpose", "Benchmark the cache hit rate", finished=False)
    _end_run(run, path, now - timedelta(seconds=20))
    _write(projects, s, now - timedelta(seconds=30), "feat/tide-cache")


def _chart(root: Path, projects: Path, now: datetime) -> None:
    start = now - timedelta(minutes=50)
    s = _session(CHART, "/work/example/chart-tiles", start, "Regenerate the chart tiles for the new survey area")
    _log(root, start + timedelta(seconds=3), CHART, "SessionStart", (), 41)
    for minutes in (48, 30, 12, 3):
        _log(root, now - timedelta(minutes=minutes), CHART, "UserPromptSubmit")
        _log(root, now - timedelta(minutes=minutes - 1), CHART, "PostToolBatch")
    _at(s, now - timedelta(minutes=2))
    s.text("Tiles regenerated.")
    _write(projects, s, now - timedelta(minutes=2))


def _pcb(projects: Path, now: datetime) -> None:
    start = now - timedelta(hours=2)
    s = _session(PCB, "/work/example/pcb-notes", start, "Check the footprint of the new TVS diode")
    _at(s, now - timedelta(hours=1, minutes=30))
    s.text("The footprint matches SMB.")
    _write(projects, s, now - timedelta(hours=1, minutes=30))


def _signal(root: Path, projects: Path, now: datetime, m: dict[str, Memory]) -> None:
    start = now - timedelta(hours=7)
    s = _session(
        SIGNAL, "/work/example/signal-dash", start, "Why does the depth gauge flicker when the sensor drops out?"
    )
    _log(root, start + timedelta(seconds=5), SIGNAL, "SessionStart", (m["rate"].id,), 52)
    main_path = projects / "-work-example-signal-dash" / f"{SIGNAL}.jsonl"
    last = start
    for n in range(1, SIGNAL_RUNS + 1):
        at = start + timedelta(minutes=1) + timedelta(seconds=45) * n
        kind = "bog:bog-recall" if n % SIGNAL_RECALL_EVERY == 0 else "general-purpose"
        run, path = _run(main_path, n, at, kind, f"Check sensor sample batch {n}")
        if kind == "bog:bog-recall":
            run.result(run.call(MCP + "search", query=f"sensor dropout {n}"), _search_result([m["rate"]], now))
        else:
            run.text("Nothing unusual.")
        last = at + timedelta(seconds=30)
        _end_run(run, path, last)
    _at(s, last)
    s.text("The gauge flickers when the sample batch is empty.")
    _write(projects, s, last)


def _notes(root: Path, projects: Path, now: datetime, m: dict[str, Memory]) -> None:
    start = now - timedelta(hours=27)
    s = _session(NOTES, "/work/notes", start, "Summarise the anchor windlass wiring notes into a checklist")
    _log(root, start + timedelta(seconds=4), NOTES, "SessionStart", (m["rate"].id,), 39)
    _at(s, now - timedelta(hours=26, minutes=13))
    s.text("Checklist written.")
    _write(projects, s, now - timedelta(hours=26, minutes=13))


def _station(root: Path, projects: Path, now: datetime, m: dict[str, Memory]) -> None:
    start = now - timedelta(hours=30)
    s = _session(
        STATION, "/work/example/harbor-api", start, "Station ids from the new feed have leading zeros, fix the parser"
    )
    _log(root, start + timedelta(seconds=4), STATION, "SessionStart", (m["cache6h"].id,), 45)
    _log(root, start + timedelta(minutes=3), STATION, "PostToolBatch", (m["tide_text"].id,), 5400)
    _at(s, start + timedelta(minutes=5))
    s.result(s.call("Bash", command="bog search station ids | head -20"), cli_line(m["tide_int"]) + "\n")
    _at(s, now - timedelta(hours=28))
    s.text("Parser fixed.")
    _write(projects, s, now - timedelta(hours=28), "fix/station-ids")


def _gone(root: Path, now: datetime, m: dict[str, Memory]) -> None:
    """A session the log names whose transcript is gone."""
    at = now - timedelta(days=3)
    _log(root, at, GONE, "SessionStart", (m["cache6h"].id,), 44)
    _log(root, at + timedelta(minutes=4), GONE, "PostToolBatch", (m["tide_int"].id,), 3900)
    _agent_log(root, at + timedelta(minutes=7), GONE, "a0001", (m["paging"].id,))


def _filler(projects: Path, now: datetime) -> None:
    for n in range(FILLER_SESSIONS):
        sid = f"f111{n:04d}-0000-4000-8000-{n:012d}"
        start = now - timedelta(days=2, hours=n)
        s = _session(sid, f"/work/example/archive-{n:02d}", start, f"Tidy the archive notes, part {n}")
        _at(s, start + timedelta(minutes=20))
        s.text("Done.")
        _write(projects, s, start + timedelta(minutes=20))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m tests.serve_data <new directory>", file=sys.stderr)
        return 2
    directory = Path(argv[0]).resolve()
    if directory.exists():
        print(f"{directory} exists; give a new directory", file=sys.stderr)
        return 1
    started = process_starts([1]).get(1, INSTANCE_START)
    built = build(directory, datetime.now(UTC), (1, started))
    print(f"bog --root {built.root} serve --no-browser --projects {built.projects} --sessions {built.sessions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
