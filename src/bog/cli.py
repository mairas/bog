"""The bog command line."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

from bog import config, failures, state, transcripts
from bog.importer import ImportFileError, Result, import_file
from bog.mask import mask
from bog.render import written
from bog.running import SESSIONS_ROOT
from bog.store.files import MAX_ID, Memory, parse_time, render
from bog.store.index import SEARCH_LIMIT
from bog.store.store import Changes, Draft, Store, StoreError, StoreWarning
from bog.transcripts import PROJECTS_ROOT, one_line

PRIVATE_UMASK = 0o077
ERROR_CHARS = 200
DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# 264 spells bog on a phone keypad. The port is unassigned, below the
# ephemeral ranges of macOS (49152) and Linux (32768) so no outgoing
# connection is given it, and clear of the usual dev-server ports.
SERVE_PORT = 26400
MAX_PORT = 65535


def memory_id(text: str) -> int:
    digits = text.removeprefix("bog:")
    if not digits.isascii() or not digits.isdigit():
        raise argparse.ArgumentTypeError(f"not a memory id: {text}")
    return int(digits)


def timestamp(text: str) -> datetime:
    try:
        return parse_time(text)
    # Converting a time near year 1 or 9999 to UTC overflows.
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f"not an ISO 8601 time with a timezone: {text}") from None


def id_floor(text: str) -> int:
    if not text.isascii() or not text.isdigit() or not 0 < int(text) <= MAX_ID:
        raise argparse.ArgumentTypeError(f"not an id: {text}")
    return int(text)


def port(text: str) -> int:
    if not text.isascii() or not text.isdigit() or int(text) > MAX_PORT:
        raise argparse.ArgumentTypeError(f"not a port: {text}")
    return int(text)


def utc_date(text: str) -> str:
    """A UTC date as YYYY-MM-DD: the search compares dates as text, so no other form will do."""
    if DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
            return text
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"not a date as YYYY-MM-DD: {text}")


def line(memory: Memory) -> str:
    return f"bog:{memory.id}  {memory.created.date().isoformat()}  {memory.kind}  {memory.title}\n    {memory.summary}"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bog", description="A local memory service for Claude Code.")
    p.add_argument("--root", type=Path, default=Path.home() / ".bog", help="the store (default: ~/.bog)")
    commands = p.add_subparsers(dest="command", required=True)

    get = commands.add_parser("get", help="print a memory's file")
    get.add_argument("id", type=memory_id)

    search = commands.add_parser("search", help="search current memories, or those valid at a time")
    search.add_argument("query", nargs="+")
    search.add_argument("--at", type=timestamp)
    search.add_argument("--limit", type=int, default=SEARCH_LIMIT)

    listing = commands.add_parser("list", help="list current memories, or those valid at a time, newest first")
    listing.add_argument("--at", type=timestamp)
    listing.add_argument("--kind")

    def content(command: argparse.ArgumentParser, required: bool) -> None:
        command.add_argument("--kind", required=required)
        command.add_argument("--title", required=required)
        command.add_argument("--summary")
        command.add_argument("--body", help="the body, or - to read it from stdin")
        command.add_argument("--scope", action="append", help="repo:, dir:~/, umbrella:, lang:, tool: or everywhere")
        command.add_argument("--tag", action="append")
        command.add_argument("--status", help="a checkpoint's open or done")
        command.add_argument("--created", type=timestamp, help="valid time (default: now)")

    content(commands.add_parser("save", help="save a memory that starts a new chain"), True)
    supersede = commands.add_parser(
        "supersede", help="save a memory that replaces the head of a memory's chain; fields not given are the head's"
    )
    supersede.add_argument("id", type=memory_id)
    content(supersede, False)

    restore = commands.add_parser("restore", help="save a copy of an older memory as the current one")
    restore.add_argument("id", type=memory_id)

    imports = commands.add_parser(
        "import", help="import memories with their history from a JSON Lines file, once, into an empty store"
    )
    imports.add_argument("file", type=Path, help="one JSON record per line, as the README describes")
    imports.add_argument("--id-floor", type=id_floor, metavar="N", help="the lowest id the import may give")
    imports.add_argument("--dry-run", action="store_true", help="count what would be imported; write nothing")

    rescoping = commands.add_parser(
        "rescope",
        help="move current memories from an old repo: or dir: scope to the current one, each by a copy that"
        " supersedes it",
    )
    rescoping.add_argument("old", help="the scope as the memories hold it: repo:[<owner>/]<name> or dir:~/<path>")
    rescoping.add_argument("new", help="the scope to hold instead: repo:[<owner>/]<name> or dir:~/<path>")
    rescoping.add_argument("--dry-run", action="store_true", help="count what would be rewritten; write nothing")

    commands.add_parser("reindex", help="rebuild the index from the files")
    commands.add_parser("status", help="count the memories and list the files that cannot be read")
    commands.add_parser("mcp", help="run the MCP server over stdio, as Claude Code starts it")
    serving = commands.add_parser("serve", help="serve a read-only web view of recall and capture on 127.0.0.1")
    serving.add_argument("--port", type=port, default=SERVE_PORT, help=f"default: {SERVE_PORT}; 0 for any free port")
    serving.add_argument("--no-browser", action="store_true", help="print the link without opening a browser")
    serving.add_argument("--projects", type=Path, default=PROJECTS_ROOT, help="default: ~/.claude/projects")
    serving.add_argument(
        "--sessions",
        type=Path,
        default=SESSIONS_ROOT,
        help="Claude Code's running instances; default: ~/.claude/sessions",
    )
    extracting = commands.add_parser(
        "extract", help="draft lessons from a session's spans after the last one extracted, due or not"
    )
    extracting.add_argument("session", help="a session id, or the path of its transcript")
    extracting.add_argument("--projects", type=Path, default=PROJECTS_ROOT, help="default: ~/.claude/projects")
    extracting.add_argument("--complete", action="store_true", help="the session's last turn has ended")
    extracting.add_argument("--due", action="store_true", help="only the spans the span rules call due")
    extracting.add_argument(
        "--live",
        action="store_true",
        help="as live capture runs it: nothing unless extract.live is on, background work is not paused and a"
        " person ran the session; failures are recorded for the session start to show, an abort pauses",
    )
    historic = commands.add_parser(
        "extract-history",
        help="draft lessons from every interactive transcript and the older sessions, oldest span first, resumably",
    )
    historic.add_argument("--projects", type=Path, default=PROJECTS_ROOT, help="default: ~/.claude/projects")
    historic.add_argument("--older", type=Path, help="an older-sessions file, JSON Lines, as the README describes")
    historic.add_argument(
        "--workers", type=transcripts.positive_int, default=4, help="draft calls run at once (default: 4)"
    )
    historic.add_argument("--max-units", type=transcripts.positive_int, metavar="N", help="stop after N spans")
    historic.add_argument(
        "--rebuild",
        action="store_true",
        help="re-extract every span as a new generation and retire the one before; a rebuild in progress continues",
    )
    historic.add_argument(
        "--dry-run", action="store_true", help="count the spans by source; make no model call and write nothing"
    )
    failing = commands.add_parser("failures", help="list the outstanding failures, or clear them")
    failing.add_argument("action", nargs="?", choices=["clear"])

    reading = commands.add_parser("transcripts", help="search and condense Claude Code transcripts; no store needed")
    actions = reading.add_subparsers(dest="action", required=True)
    find = actions.add_parser(
        "search",
        help="sessions with a prompt or reply holding every term: id, date, branch, first prompt, hits",
    )
    find.add_argument("query")
    find.add_argument("--projects", type=Path, default=PROJECTS_ROOT, help="default: ~/.claude/projects")
    find.add_argument("--project", help="the repo directory's name")
    find.add_argument("--since", type=utc_date, help="a UTC date, YYYY-MM-DD, inclusive")
    find.add_argument("--until", type=utc_date, help="a UTC date, YYYY-MM-DD, inclusive")
    find.add_argument("--exclude-session", help="leave this session out, such as the asking one")
    condensing = actions.add_parser(
        "condense", help="a transcript as prompts, assistant text and one line per tool call"
    )
    condensing.add_argument("path", type=Path)
    condensing.add_argument("--after", help="start after the entry with this uuid")
    condensing.add_argument("--out-dir", type=Path, help="write chunk files into this private directory")
    condensing.add_argument("--budget-tokens", type=transcripts.positive_int, default=transcripts.CHUNK_TOKEN_BUDGET)
    return p


def changes(args: argparse.Namespace) -> Changes:
    """The content options given; None for those not given."""
    body: str | None = args.body
    if body == "-":
        body = sys.stdin.read()
    scope: list[str] | None = args.scope
    tags: list[str] | None = args.tag
    return Changes(
        kind=args.kind,
        title=args.title,
        summary=args.summary,
        body=body,
        scope=None if scope is None else tuple(scope),
        tags=None if tags is None else tuple(tags),
        status=args.status,
        created=args.created,
    )


def draft(args: argparse.Namespace) -> Draft:
    given = changes(args)
    return Draft(
        kind=given.kind or "",
        title=given.title or "",
        summary=given.summary or "",
        body=given.body or "",
        scope=given.scope or (),
        tags=given.tags or (),
        status=given.status or "",
        created=given.created,
    )


def import_report(result: Result, dry_run: bool) -> None:
    """Tab-separated counts, the same in a dry run as in the real one."""
    write, invalidate = ("would write", "would invalidate") if dry_run else ("wrote", "invalidated")
    print(f"{write}\t{result.written}\t{invalidate}\t{result.invalidated}")
    for kind, n in sorted(result.by_kind.items()):
        print(f"kind\t{kind}\t{n}")
    for scope, n in sorted(result.by_scope.items()):
        print(f"scope\t{scope}\t{n}")


def rescope_report(memories: Sequence[Memory], dry_run: bool) -> None:
    """Tab-separated counts, the same in a dry run as in the real one."""
    print(f"{'would rewrite' if dry_run else 'rewrote'}\t{len(memories)}")
    for kind, n in sorted(Counter(m.kind for m in memories).items()):
        print(f"kind\t{kind}\t{n}")


def failures_command(root: Path, action: str | None) -> int:
    if action == "clear":
        count = failures.clear(root)
        print(f"cleared {count} failure{'' if count == 1 else 's'}")
        return 0
    found = failures.outstanding(root)
    if not found:
        print("no failures outstanding")
    for f in found:
        print(f"{f.job}\t{f.unit}\t{f.count}\t{f.first.isoformat()}\t{f.last.isoformat()}\t{f.detail}")
    return 0


def transcripts_command(args: argparse.Namespace) -> int:
    if args.action == "search":
        found = transcripts.search_transcripts(
            args.projects,
            args.query,
            project=args.project,
            since=args.since,
            until=args.until,
            exclude_session=args.exclude_session,
        )
        # Transcript text goes back into a session: a credential pasted into an old prompt must not.
        for result in found:
            print(mask(transcripts.format_result(result)))
        if not found:
            print("no matches")
        return 0
    turns = [mask(turn) for turn in transcripts.condense_turns(transcripts.read_entries(args.path), args.after)]
    if args.out_dir is None:
        sys.stdout.write(transcripts.join_turns(turns))
        return 0
    out = transcripts.private_dir(args.out_dir)
    for i, text in enumerate(transcripts.chunk(turns, args.budget_tokens), 1):
        path = out / f"chunk-{i:03d}.md"
        transcripts.write_private(path, text)
        print(path)
    return 0


def extract_command(args: argparse.Namespace, settings: config.Config, store: Store) -> int:
    from bog import claude, extract, sweep

    path = transcripts.transcript_of(args.session, args.projects)
    if path is None:
        print(f"bog: no transcript for {args.session}", file=sys.stderr)
        return 1
    info = transcripts.scan(path)
    if args.live:
        if not settings.extract.live or failures.paused_until(store.root, datetime.now(UTC)) is not None:
            return 0
        if (reason := transcripts.static_exclusion(info)) is not None:
            print(f"bog: not extracted: {reason}", file=sys.stderr)
            return 0
    scope = sweep.scope_of(info.cwd, settings)
    if scope is None:
        print(f"bog: {sweep.NO_GIT}, so the session's scope is unknown", file=sys.stderr)
        return 1
    clock = partial(datetime.now, UTC)
    status = extract.NOTHING
    try:
        for out in extract.extract_all(store, path, scope, settings, clock, complete=args.complete, force=not args.due):
            status = out.status
            if args.live:
                extract.record_failure(store, path.stem, out, clock())
            calls = "call" if out.calls == 1 else "calls"
            print(
                f"{out.status}: {len(out.written)} written, {out.duplicates} duplicates, {out.dropped} dropped,"
                f" {out.calls} model {calls}" + (f"; {out.detail}" if out.detail else "")
            )
            for memory in out.written:
                print(written(memory))
    except claude.Abort as e:
        detail = extract.stopped(store, path.stem, e, clock()) if args.live else f"{e.status}: {e.detail}"
        print(f"bog: stopped: {detail}", file=sys.stderr)
        return 1
    return 1 if status == extract.FAILED else 0


def history_command(args: argparse.Namespace, settings: config.Config, store: Store) -> int:
    from bog import history, older

    try:
        return history.run(
            store,
            settings,
            partial(datetime.now, UTC),
            projects=args.projects,
            older_file=args.older,
            workers=args.workers,
            max_units=args.max_units,
            dry_run=args.dry_run,
            rebuild=args.rebuild,
        )
    except older.OlderFileError as e:
        print(f"bog: {e}", file=sys.stderr)
        return 1


def sweep_status(root: Path) -> None:
    from bog import sweep

    try:
        parked = sweep.parked(root)
    except sweep.BadState as e:
        print(e)
        return
    if parked:
        sessions = "session" if len(parked) == 1 else "sessions"
        print(f"{len(parked)} {sessions} parked by the sweep, each until its transcript grows:")
        for sid, entry in parked:
            print(f"  {sid}: {one_line(entry.error or '', ERROR_CHARS)}")


def run(args: argparse.Namespace, store: Store) -> int:
    now = datetime.now(UTC)
    command: str = args.command
    if command == "get":
        memory = store.get(args.id)
        if memory is None:
            raise StoreError(f"no memory bog:{args.id}")
        print(render(memory), end="")
    elif command == "search":
        for hit in store.search(" ".join(args.query), at=args.at, limit=args.limit):
            print(line(hit.memory))
    elif command == "list":
        for memory in store.memories(at=args.at, kind=args.kind):
            print(line(memory))
    elif command == "save":
        print(written(store.save(draft(args), now)))
    elif command == "supersede":
        print(written(store.revise(args.id, changes(args), now)))
    elif command == "restore":
        print(written(store.restore(args.id, now)))
    elif command == "reindex":
        start = time.monotonic()
        count = store.reindex()
        print(f"indexed {count} memories in {time.monotonic() - start:.2f} s")
    elif command == "status":
        status = store.status()
        print(f"{status.memories} memories, {status.current} current")
        if status.errors:
            print(f"{len(status.errors)} file{'s' if len(status.errors) > 1 else ''} with errors:")
            for error in status.errors:
                print(f"  {error.path}: {error.error}")
        if status.listed_only:
            count = len(status.listed_only)
            print(f"{count} memor{'ies' if count > 1 else 'y'} superseded only by another memory's supersedes list:")
            for listed in status.listed_only:
                print(f"  bog:{listed.memory_id}, listed by {', '.join(f'bog:{i}' for i in listed.listed_by)}")
        if status.cycles:
            count = len(status.cycles)
            print(f"{count} supersession cycle{'s' if count > 1 else ''}:")
            for cycle in status.cycles:
                print(f"  {', '.join(f'bog:{i}' for i in cycle)}")
        sweep_status(store.root)
    elif command == "rescope":
        rescope_report(store.rescope(args.old, args.new, now, args.dry_run), args.dry_run)
    elif command == "import":
        import_report(import_file(store, args.file, now, args.id_floor, args.dry_run), args.dry_run)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    os.umask(PRIVATE_UMASK)
    args = parser().parse_args(argv)
    root: Path = args.root
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StoreWarning)
        try:
            if args.command == "mcp":
                # Imported here: the SDK is slow to import, and only the server needs it.
                from bog.mcp_server import serve

                serve(root)
                return 0
            if args.command == "serve":
                from bog import serve as web

                return web.run(root, args.projects, args.port, browser=not args.no_browser, sessions=args.sessions)
            if args.command == "failures":
                return failures_command(root, args.action)
            if args.command == "transcripts":
                try:
                    return transcripts_command(args)
                # An empty query, an unknown --after entry, an unreadable transcript, a shared --out-dir.
                except (ValueError, OSError) as e:
                    print(f"bog: {e}", file=sys.stderr)
                    return 1
            if args.command in ("extract", "rescope") and (rebuilding := state.rebuilding(root)) is not None:
                # Only the rebuild writes its generation, and it lists the lessons it retires
                # when a run starts, which a rescoped copy written meanwhile would escape.
                print(
                    f"bog: a rebuild of generation {rebuilding.generation} is in progress;"
                    " `bog extract-history` continues it",
                    file=sys.stderr,
                )
                return 1
            settings = config.load(root / config.CONFIG_FILE)
            with Store(root, settings.never_store) as store:
                if args.command == "extract":
                    return extract_command(args, settings, store)
                if args.command == "extract-history":
                    return history_command(args, settings, store)
                return run(args, store)
        except (config.ConfigError, StoreError, ImportFileError) as e:
            print(f"bog: {e}", file=sys.stderr)
            return 1
        finally:
            for warning in caught:
                print(f"bog: warning: {warning.message}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
