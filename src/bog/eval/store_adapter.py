"""The harness's view of bog's store: memories as they read at a turn of a
recorded session, the judge's candidate pool, and the memories another
system's ids name.

- As of a time, by valid time (`created`, ended by `invalidated_at`), so a
  memory superseded before the turn is gone and one superseded after reads
  as it did then.
- Layers: a run may restrict every read to some of the store's layers.
- Availability: a memory from another session, or from none, counts only
  once it is the lag old, the time its summary or extraction would have
  taken to land; the session's own memories count at once. Reads are as of
  the turn's one time, so a successor still inside the lag hides its
  predecessor as well as itself; the judge's pool and recall miss it alike.
- The pool: memories available at the turn's start whose scope matches the
  context it is given (repo, umbrella, language or tool) or is
  `everywhere`, less what the session holds of its own (recall.Held). The
  judge gives the context at the turn's prompt (touched.Contexts).
- External ids: an import keeps another system's id in `source` under a key
  the harness is given, so exposures that system recorded can be matched to
  bog's memories.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta

from bog.config import DEFAULT_SWEEP_EVERY_MINUTES
from bog.context import NO_MATCH_BOOST, Context
from bog.recall import Held
from bog.store.files import KINDS, LAYERS, Memory
from bog.store.store import Store
from bog.transcripts import DEFAULT_QUIET_MINUTES

# A summary lands once its session has been quiet and the next sweep has run.
DEFAULT_LAG = timedelta(minutes=DEFAULT_QUIET_MINUTES + DEFAULT_SWEEP_EVERY_MINUTES)


def valid_at(memory: Memory, at: datetime) -> bool:
    return memory.created <= at and (memory.invalidated_at is None or memory.invalidated_at > at)


class Adapter:
    def __init__(self, store: Store, layers: Iterable[str] = LAYERS, lag: timedelta = DEFAULT_LAG) -> None:
        unknown = sorted(set(layers) - set(LAYERS))
        if unknown:
            raise ValueError(f"unknown layers: {', '.join(unknown)}; layers are {', '.join(LAYERS)}")
        self.store = store
        self.layers = frozenset(layers)
        self.lag = lag
        self._at: dict[datetime, list[Memory]] = {}
        self._all: list[Memory] | None = None

    def everything(self) -> list[Memory]:
        """Every memory of the chosen layers, current or not."""
        if self._all is None:
            self._all = [m for kind in KINDS for m in self.store.history(kind) if m.layer in self.layers]
        return self._all

    def memories(self, at: datetime) -> list[Memory]:
        """The memories of the chosen layers valid at a time, newest first."""
        if at not in self._at:
            self._at[at] = [m for m in self.store.memories(at) if m.layer in self.layers]
        return self._at[at]

    def memory(self, memory_id: int, at: datetime) -> Memory | None:
        """The memory as it read at a time; None when it was not valid then."""
        return next((m for m in self.memories(at) if m.id == memory_id), None)

    def available(self, session: str, at: datetime) -> Callable[[Memory], bool]:
        """Whether recall could have found a memory in the session at a time."""
        settled = at - self.lag
        return lambda m: (
            m.layer in self.layers and valid_at(m, at) and (m.source.get("session") == session or m.created <= settled)
        )

    def pool(self, context: Context, session: str, at: datetime, held: Held) -> list[Memory]:
        """The judge's candidates at a turn's start, by id."""
        available = self.available(session, at)
        found = [
            m
            for m in self.memories(at)
            if available(m) and context.boost(m.scope) > NO_MATCH_BOOST and not held.holds(m)
        ]
        return sorted(found, key=lambda m: m.id)

    def by_external_id(self, key: str) -> dict[str, list[Memory]]:
        """Every memory whose `source` holds an external id under the key."""
        found: dict[str, list[Memory]] = defaultdict(list)
        for m in self.everything():
            value = m.source.get(key)
            for external in (value,) if isinstance(value, str) else value or ():
                found[external].append(m)
        return dict(found)
