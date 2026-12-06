"""What a session is given at its start, within a character limit:

1. the repo's open checkpoints, newest first, each in full unless untouched
   for two weeks, then as one line;
2. the memories that match the session's scopes, tier by tier (repo,
   umbrella, language or tool, everywhere), ranked within a tier by full-text
   search on the open checkpoints and the latest session summary, newest
   first when there is no such text;
3. the repo's recent session summaries.

The limit is filled by priority, not in that order: every checkpoint's line
and the recent sessions first, then the checkpoints' bodies, newest first,
then the scope-matched lines, so that the many scope-matched memories never
crowd out the few that say where the work stands. On resume or fork, the
memories the session already holds are skipped.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from bog import render
from bog.context import EVERYWHERE_BOOST, LANG_TOOL_BOOST, REPO_BOOST, UMBRELLA_BOOST, Context
from bog.store.files import Memory
from bog.store.store import Store

# Claude Code cuts a hook's injected context at 10,000 characters.
SESSION_START_CHARS = 9_000
STALE_CHECKPOINT = timedelta(days=14)
RECENT_SUMMARIES = 3
# Distinct words to rank by: a full-text query ORs its words, and its cost
# grows with their number, steeply when words repeat.
RANKING_TERMS = 200
CHECKPOINTS = "### Open checkpoints"
CONTEXT = "### For this context"
SESSIONS = "### Recent sessions"
TIERS = (REPO_BOOST, UMBRELLA_BOOST, LANG_TOOL_BOOST, EVERYWHERE_BOOST)
OWN_SECTIONS = ("checkpoint", "summary")


def session_start(
    store: Store,
    context: Context,
    now: datetime,
    held: frozenset[int] = frozenset(),
    limit: int = SESSION_START_CHARS,
    *,
    at: datetime | None = None,
    available: Callable[[Memory], bool] | None = None,
) -> str:
    """The harness replays a start as of a time, with only the memories it
    deems available then."""
    current = [m for m in store.memories(at) if available is None or available(m)]
    in_repo = [m for m in current if context.boost(m.scope) == REPO_BOOST]
    checkpoints = [m for m in in_repo if m.kind == "checkpoint" and m.status == "open"]
    summaries = [m for m in in_repo if m.kind == "summary"]
    recent = [m for m in summaries if m.id not in held][:RECENT_SUMMARIES]
    shown_checkpoints = [m for m in checkpoints if m.id not in held]

    lines = [render.line(m, now) for m in shown_checkpoints]
    items = _with_bodies(shown_checkpoints, lines, recent, now, limit)
    block = render.Block((CHECKPOINTS, CONTEXT, SESSIONS), limit)
    for item in items:
        block.add(CHECKPOINTS, item)
    for memory in recent:
        block.add(SESSIONS, render.line(memory, now))
    for memory in _tiered(store, context, current, held, _ranking_query([*checkpoints, *summaries[:1]]), at):
        block.add(CONTEXT, render.line(memory, now))
    return block.text()


def _with_bodies(
    checkpoints: list[Memory], lines: list[str], recent: list[Memory], now: datetime, limit: int
) -> list[str]:
    """Each checkpoint's line, replaced by the line and its body, newest
    first, while the room left after every line and the recent sessions
    holds it."""
    sizing = render.Block((CHECKPOINTS, SESSIONS), limit)
    for item in lines:
        sizing.add(CHECKPOINTS, item)
    for memory in recent:
        sizing.add(SESSIONS, render.line(memory, now))
    room = limit - sizing.used
    items = list(lines)
    for i, memory in enumerate(checkpoints):
        if now - memory.created >= STALE_CHECKPOINT:
            continue
        item = render.full(memory, now)
        extra = len(item) - len(lines[i])
        if extra <= room:
            items[i] = item
            room -= extra
    return items


def _ranking_query(memories: list[Memory]) -> str:
    words: dict[str, None] = {}
    for memory in memories:
        # The full-text query splits words at a NUL, so the cap must count them that way.
        for word in " ".join((memory.title, memory.summary, memory.body)).replace("\0", " ").split():
            if len(words) == RANKING_TERMS:
                return " ".join(words)
            words.setdefault(word.casefold(), None)
    return " ".join(words)


def _tiered(
    store: Store, context: Context, current: list[Memory], held: frozenset[int], query: str, at: datetime | None
) -> list[Memory]:
    """Scope-matched memories outside the other sections, by tier, then by
    rank against the text; memories are newest first, and a stable sort keeps
    that order among memories the text does not rank."""
    tiers: dict[int, int] = {}
    for memory in current:
        boost = context.boost(memory.scope)
        if memory.kind not in OWN_SECTIONS and memory.id not in held and boost in TIERS:
            tiers[memory.id] = TIERS.index(boost)
    ranks: dict[int, float] = {}
    if query.strip() and tiers:
        ranks = store.ranks(query, at, limit=len(current))
    # bm25 is negative, lower is better; an unranked memory goes after every ranked one.
    unranked = 0.0
    matched = [m for m in current if m.id in tiers]
    return sorted(matched, key=lambda m: (tiers[m.id], ranks.get(m.id, unranked)))
