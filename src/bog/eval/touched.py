"""The context live recall had at each point of a recorded session, as the
recall worker builds it (recall_worker.touched_context): the session's own
scopes, plus the repo and dir scopes of the directories the transcript shows
it working in up to that point (transcripts.touched_dirs over the active
entries, less the calls `extract.skip_tools` names).

The directories are resolved when a run is made (`resolve`) and kept in its
manifest, so a replay or a judge pass reads the same scopes however the disk
has changed since; a directory the map lacks adds nothing, and git is never
asked. Without a map, as in a run made before the map was kept, every point
has the session's own context.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bog.context import Context, ProjectScopes
from bog.transcripts import Entry, active, touched_dirs


def resolve(entries: Sequence[Entry], skip: tuple[str, ...], projects: ProjectScopes) -> dict[str, list[str]]:
    """The scopes of every directory the session works in at any point; a
    point's directories are among them, since a prefix of the active entries
    counts no call the whole transcript does not. A directory git could not
    run for is left out."""
    dirs = touched_dirs(entries, skip)
    projects.union(dirs)
    return {d: list(projects.known[d]) for d in dirs if d in projects.known}


class Contexts:
    """A session's recall context at each entry position."""

    def __init__(
        self,
        own: Context,
        entries: Sequence[Entry] = (),
        touched: Mapping[str, Sequence[str]] | None = None,
        skip: tuple[str, ...] = (),
    ) -> None:
        self.own = own
        self._entries = list(entries)
        self._touched = touched
        self._skip = skip
        self._at: dict[int, Context] = {}

    def at(self, position: int) -> Context:
        """The context once the entry at position is written."""
        if self._touched is None:
            return self.own
        if position not in self._at:
            dirs = touched_dirs(active(self._entries[: position + 1]), self._skip)
            found: dict[str, None] = {}
            for d in dirs:
                found.update(dict.fromkeys(self._touched.get(d, ())))
            added = tuple(s for s in found if s not in self.own.scopes)
            self._at[position] = Context((*self.own.scopes, *added), self.own.git_unavailable)
        return self._at[position]
