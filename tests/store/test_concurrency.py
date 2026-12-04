"""Writers in separate processes, started together."""

from __future__ import annotations

import multiprocessing
import random
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from multiprocessing.synchronize import Barrier
from pathlib import Path

from bog.store.index import Index
from bog.store.store import Draft, Store

PROCESSES = 8
SAVES = 25
# Spawn, not fork: each writer starts as a fresh interpreter, as hooks and workers do.
CONTEXT = multiprocessing.get_context("spawn")


def save_many(root: str, worker: int, start: Barrier) -> None:
    start.wait()
    with Store(Path(root)) as store:
        for i in range(SAVES):
            store.save(Draft("note", f"Worker {worker} note {i}", "concurrent"), datetime.now(UTC))


def supersede_one(root: str, target: int, created: str, start: Barrier) -> None:
    start.wait()
    with Store(Path(root)) as store:
        draft = Draft("note", f"Created {created}", "chain", created=datetime.fromisoformat(created))
        store.supersede(target, draft, datetime.now(UTC))


def open_index(root: str, start: Barrier) -> None:
    start.wait()
    Index(Path(root)).close()


def run_together(target: Callable[..., None], args: Sequence[tuple[object, ...]]) -> None:
    """Each process waits at a barrier until all have started."""
    start = CONTEXT.Barrier(len(args))
    processes = [CONTEXT.Process(target=target, args=(*a, start)) for a in args]
    for p in processes:
        p.start()
    for p in processes:
        p.join(timeout=60)
    assert [p.exitcode for p in processes] == [0] * len(processes)


def test_concurrent_saves_get_distinct_ids_files_and_index_rows(work: Path) -> None:
    root = work / "bog"
    run_together(save_many, [(str(root), w) for w in range(PROCESSES)])
    files = list((root / "memories" / "note").iterdir())
    assert len(files) == PROCESSES * SAVES
    assert not [f for f in files if f.name.startswith(".")], "no temp file left behind"
    with Index(root) as index:
        assert index.counts() == (PROCESSES * SAVES, PROCESSES * SAVES), "the writers indexed their own writes"
        assert index.errors() == []
        assert {m.id for m in index.memories()} == set(range(1, PROCESSES * SAVES + 1))


def test_concurrent_supersessions_of_one_memory_leave_one_current(work: Path, now: datetime) -> None:
    root = work / "bog"
    with Store(root) as store:
        first = store.save(Draft("note", "First", "chain"), now)
    offsets = list(range(1, PROCESSES + 1))
    random.shuffle(offsets)
    created = [(now + timedelta(minutes=m)).isoformat() for m in offsets]
    run_together(supersede_one, [(str(root), first.id, c) for c in created])
    with Store(root) as store:
        chain = store.search("chain")
        assert len(chain) == 1
        assert chain[0].memory.created == now + timedelta(minutes=PROCESSES), "the latest valid time is current"
        everything = {
            m.id: m for minute in range(PROCESSES + 1) for m in store.memories(at=now + timedelta(minutes=minute))
        }
        assert len(everything) == PROCESSES + 1
        for minute in range(PROCESSES + 1):
            at = now + timedelta(minutes=minute)
            valid = store.memories(at=at)
            assert at in {m.created for m in valid}, f"the memory created at minute {minute} is valid then"
            assert all(m.invalidated_at is None or m.invalidated_at > m.created for m in everything.values())


def test_processes_opening_a_new_index_at_once_all_succeed(work: Path) -> None:
    for round in range(5):
        root = work / f"bog-{round}"
        root.mkdir()
        run_together(open_index, [(str(root),)] * PROCESSES * 2)
