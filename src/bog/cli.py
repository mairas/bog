"""The bog command line."""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from bog import config
from bog.store.files import Memory, parse_time, render
from bog.store.index import SEARCH_LIMIT
from bog.store.store import Changes, Draft, Store, StoreError, StoreWarning

PRIVATE_UMASK = 0o077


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
        command.add_argument("--key")
        command.add_argument("--status", help="a checkpoint's open or done")
        command.add_argument("--created", type=timestamp, help="valid time (default: now)")

    content(commands.add_parser("save", help="save a memory; one with a held key supersedes its holder"), True)
    supersede = commands.add_parser(
        "supersede", help="save a memory that replaces the head of a memory's chain; fields not given are the head's"
    )
    supersede.add_argument("id", type=memory_id)
    content(supersede, False)

    restore = commands.add_parser("restore", help="save a copy of an older memory as the current one")
    restore.add_argument("id", type=memory_id)

    commands.add_parser("reindex", help="rebuild the index from the files")
    commands.add_parser("status", help="count the memories and list the files that cannot be read")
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
        key=args.key,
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
        key=given.key or "",
        status=given.status or "",
        created=given.created,
    )


def written(memory: Memory) -> str:
    if memory.superseded_by is not None:
        return f"bog:{memory.id} is superseded by bog:{memory.superseded_by}, which is later"
    if memory.supersedes:
        return f"bog:{memory.id} supersedes " + ", ".join(f"bog:{i}" for i in memory.supersedes)
    return f"bog:{memory.id}"


def run(args: argparse.Namespace, store: Store) -> None:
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


def main(argv: Sequence[str] | None = None) -> int:
    os.umask(PRIVATE_UMASK)
    args = parser().parse_args(argv)
    root: Path = args.root
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StoreWarning)
        try:
            settings = config.load(root / config.CONFIG_FILE)
            with Store(root, settings.never_store) as store:
                run(args, store)
        except (config.ConfigError, StoreError) as e:
            print(f"bog: {e}", file=sys.stderr)
            return 1
        finally:
            for warning in caught:
                print(f"bog: warning: {warning.message}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
