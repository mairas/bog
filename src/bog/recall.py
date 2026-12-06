"""The recall pipeline, shared by background recall, the MCP tools, the recall
agent and the harness:

1. an optional queries call, given the prompt and the last few turns, so that
   a prompt such as "yes" still yields queries;
2. full-text search with scope ranking, for each query;
3. the relevance floor;
4. an optional pick call;
5. the cap.

Memories the session already holds are dropped before the cut: ids its
ledger has seen, and its own memories written since its context last
started. A failed model call falls back to the model-free step it replaces
and is reported; a call that stops the run raises `claude.Abort`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TypeVar, cast

from bog import claude
from bog.config import Recall
from bog.context import Context
from bog.context import search as scoped_search
from bog.prompts import REGISTRY_FILE, bundled
from bog.render import LINE_CHARS, tool_marker
from bog.store.files import MAX_ID, Memory
from bog.store.store import STATE_DIR, Store
from bog.transcripts import one_line

QUERIES_PROMPT = "recall-queries"
PICK_PROMPT = "recall-pick"
RECENT_TURNS = 3
# The end of a turn is kept: the latest lines are closest to the prompt.
RECENT_TURN_CHARS = 2_000
PROMPT_CHARS = 4_000
MAX_QUERIES = 3
# Candidates the pick call sees per memory it may pick.
PICK_POOL_PER_SLOT = 3
ID_PREFIX = "bog:"
# Longer digit strings are no id, and int() refuses very long ones outright.
MAX_ID_DIGITS = len(str(MAX_ID))

T = TypeVar("T")


@dataclass(frozen=True)
class Request:
    prompt: str
    recent: Sequence[str] = ()  # condensed turns before the prompt, oldest first


@dataclass(frozen=True)
class Held:
    """What the session already has in its context: the ids its ledger holds,
    and its own memories (`source.session`) whose valid time falls after its
    context last started, at the session's start or its latest compaction or
    /clear. A summary of a span the compaction dropped is valid before then,
    so recall offers it again."""

    ids: frozenset[int] = frozenset()
    session: str | None = None
    since: datetime | None = None

    def holds(self, memory: Memory) -> bool:
        if memory.id in self.ids:
            return True
        if self.session is None or memory.source.get("session") != self.session:
            return False
        return self.since is None or memory.created >= self.since


@dataclass
class Recalled:
    memories: list[Memory]
    queries: list[str]
    calls: list[claude.Call] = field(default_factory=list[claude.Call])
    failures: list[str] = field(default_factory=list[str])


Available = Callable[[Memory], bool]


def _excluded(held: Held, available: Available | None) -> Callable[[Memory], bool]:
    if available is None:
        return held.holds
    return lambda m: held.holds(m) or not available(m)


def search(
    store: Store,
    query: str,
    context: Context,
    settings: Recall,
    held: Held = Held(),
    *,
    at: datetime | None = None,
    available: Available | None = None,
) -> list[Memory]:
    """The model-free pipeline for one query: search, scope ranking, floor, cap.
    The harness replays it as of a time, with only the memories it deems
    available then."""
    exclude = _excluded(held, available)
    hits = scoped_search(store, query, context, at, limit=settings.cap, floor=settings.floor, exclude=exclude)
    return [h.memory for h in hits]


def recall(
    store: Store,
    request: Request,
    context: Context,
    settings: Recall,
    model: str,
    held: Held = Held(),
    *,
    at: datetime | None = None,
    available: Available | None = None,
    queries: Sequence[str] | None = None,
) -> Recalled:
    """Given queries stand in for the queries call: the harness reuses one
    call's queries across variants that differ only after it."""
    registry = store.root / STATE_DIR / REGISTRY_FILE
    result = Recalled([], [])
    message = _message(request)
    if queries is None:
        result.queries = _queries(request, settings, model, registry, message, result)
    else:
        result.queries = list(queries)
    pool = settings.cap * PICK_POOL_PER_SLOT if settings.pick else settings.cap
    candidates = _candidates(store, result.queries, context, settings, _excluded(held, available), pool, at)
    if settings.pick and candidates:
        candidates = _pick(candidates, settings, model, registry, message, result)
    result.memories = candidates[: settings.cap]
    return result


def _message(request: Request) -> str:
    turns = "\n\n".join(t[-RECENT_TURN_CHARS:] for t in request.recent[-RECENT_TURNS:])
    return f"<recent-turns>\n{turns}\n</recent-turns>\n\n<prompt>\n{request.prompt[:PROMPT_CHARS]}\n</prompt>\n"


def _ask(name: str, message: str, parse: Callable[[str], T], model: str, registry: Path, result: Recalled) -> T | None:
    """The parsed reply; None, with the failure recorded, when the call failed."""
    answer = claude.ask(bundled(name, registry).text, message, parse, model)
    result.calls.extend(answer.calls)
    if answer.status != claude.OK:
        result.failures.append(f"{name}: {answer.detail}")
        return None
    return answer.value


def _queries(
    request: Request, settings: Recall, model: str, registry: Path, message: str, result: Recalled
) -> list[str]:
    fallback = [request.prompt] if request.prompt.strip() else []
    if not settings.queries:
        return fallback
    queries = _ask(QUERIES_PROMPT, message, _parse_queries, model, registry, result)
    return fallback if queries is None else queries


def _parse_queries(reply: str) -> list[str]:
    value = claude.reply_object(reply).get("queries")
    if not isinstance(value, list):
        raise claude.Invalid("no queries list")
    queries: list[str] = []
    for item in cast(list[object], value):
        if not isinstance(item, str):
            raise claude.Invalid("a query is not a string")
        if item.strip() and item.strip() not in queries:
            queries.append(item.strip())
    return queries[:MAX_QUERIES]


def _candidates(
    store: Store,
    queries: list[str],
    context: Context,
    settings: Recall,
    exclude: Callable[[Memory], bool],
    limit: int,
    at: datetime | None,
) -> list[Memory]:
    """Every query's hits, each memory once at its best boosted rank."""
    best: dict[int, tuple[float, Memory]] = {}
    for query in queries:
        for hit in scoped_search(store, query, context, at, limit=limit, floor=settings.floor, exclude=exclude):
            score = hit.rank * context.boost(hit.memory.scope)
            if hit.memory.id not in best or score < best[hit.memory.id][0]:
                best[hit.memory.id] = (score, hit.memory)
    ranked = sorted(best.values(), key=lambda pair: (pair[0], -pair[1].created.timestamp()))
    return [memory for _, memory in ranked[:limit]]


def _pick(
    candidates: list[Memory], settings: Recall, model: str, registry: Path, message: str, result: Recalled
) -> list[Memory]:
    lines = "\n".join(
        f"{ID_PREFIX}{m.id} {m.kind}: {one_line(m.title, LINE_CHARS)} - {one_line(m.summary, LINE_CHARS)}"
        + tool_marker(m)
        for m in candidates
    )
    message += f"\n<candidates>\n{lines}\n</candidates>\n\nPick at most {settings.cap}.\n"
    picked = _ask(PICK_PROMPT, message, _parse_ids, model, registry, result)
    if picked is None:
        return candidates
    by_id = {m.id: m for m in candidates}
    chosen: list[Memory] = []
    for memory_id in picked:
        memory = by_id.pop(memory_id, None)
        if memory is not None:
            chosen.append(memory)
    return chosen


def _parse_ids(reply: str) -> list[int]:
    value = claude.reply_object(reply).get("ids")
    if not isinstance(value, list):
        raise claude.Invalid("no ids list")
    found: list[int] = []
    for item in cast(list[object], value):
        if isinstance(item, int) and not isinstance(item, bool):
            found.append(item)
        elif (
            isinstance(item, str)
            and (digits := item.removeprefix(ID_PREFIX)).isascii()
            and digits.isdigit()
            and len(digits) <= MAX_ID_DIGITS
        ):
            found.append(int(digits))
        else:
            raise claude.Invalid(f"not a memory id: {item!r}")
    return found
