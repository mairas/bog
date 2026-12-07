"""Synthetic transcripts for the harness's and the extractor's tests, shaped
like Claude Code's jsonl entries, with a clock that advances ten seconds per
entry. Each entry's parent is the entry before it, as in a session without
parallel tool calls; `rewind` makes the next entry a sibling of an earlier
one, as Claude Code's rewind does."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from bog.transcripts import Entry

START = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)
STEP = timedelta(seconds=10)


def stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%S.000Z")


class T:
    def __init__(
        self, cwd: str = "/work/alpha", entrypoint: str | None = "cli", session: str = "s1", start: datetime = START
    ) -> None:
        self.cwd, self.entrypoint, self.session = cwd, entrypoint, session
        self.entries: list[Entry] = []
        self.clock = start
        self.n = 0
        self.tools = 0
        self.messages = 0
        self.last: str | None = None

    def tick(self, by: timedelta = STEP) -> str:
        self.clock += by
        return stamp(self.clock)

    def base(self, kind: str) -> Entry:
        self.n += 1
        e: Entry = {
            "type": kind,
            "uuid": f"e{self.n}",
            "parentUuid": self.last,
            "timestamp": self.tick(),
            "cwd": self.cwd,
            "gitBranch": "main",
            "sessionId": self.session,
            "isSidechain": False,
            "userType": "external",
            "version": "2.1.0",
        }
        if self.entrypoint is not None:
            e["entrypoint"] = self.entrypoint
        return e

    def add(self, entry: Entry) -> Entry:
        self.entries.append(entry)
        uuid = entry.get("uuid")
        if isinstance(uuid, str):
            self.last = uuid
        return entry

    def rewind(self, to: str | None) -> None:
        """The next entry continues from `to`, abandoning what followed it."""
        self.last = to

    def user(self, content: object, **extra: object) -> Entry:
        e = self.base("user")
        e["message"] = {"role": "user", "content": content}
        e.update(extra)
        return self.add(e)

    def prompt(self, text: str) -> Entry:
        return self.user(text, promptSource="typed", origin={"kind": "human"})

    def assistant(self, block: Entry, message: str | None = None) -> Entry:
        if message is None:
            self.messages += 1
            message = f"msg_{self.messages}"
        e = self.base("assistant")
        e["message"] = {"id": message, "role": "assistant", "model": "m", "content": [block]}
        return self.add(e)

    def text(self, text: str) -> Entry:
        return self.assistant({"type": "text", "text": text})

    def call(self, name: str, **inp: object) -> str:
        return self.called(name, inp)

    def called(self, name: str, inp: dict[str, object], message: str | None = None) -> str:
        self.tools += 1
        tid = f"toolu_{self.tools}"
        self.assistant({"type": "tool_use", "id": tid, "name": name, "input": inp}, message)
        return tid

    def together(self, *calls: tuple[str, dict[str, object]]) -> list[str]:
        """Calls one model response made together: one message id."""
        self.messages += 1
        message = f"msg_{self.messages}"
        return [self.called(name, inp, message) for name, inp in calls]

    def result(self, tid: str, content: object = "ok", is_error: bool | None = None) -> Entry:
        block: Entry = {"type": "tool_result", "tool_use_id": tid, "content": content}
        if is_error is not None:
            block["is_error"] = is_error
        return self.user([block], toolUseResult={"stdout": content if isinstance(content, str) else ""})

    def tool(self, name: str, output: object = "ok", **inp: object) -> str:
        tid = self.call(name, **inp)
        self.result(tid, output)
        return tid

    def attachment(self, att: Entry) -> Entry:
        e = self.base("attachment")
        e["attachment"] = att
        return self.add(e)

    def session_start(self, content: str, hook: str = "SessionStart:startup") -> Entry:
        return self.attachment(
            {
                "type": "hook_success",
                "hookName": hook,
                "hookEvent": "SessionStart",
                "content": content,
                "stdout": content + "\n",
                "exitCode": 0,
                "command": "session-start",
            }
        )

    def compact(self, summary: str, preserved: tuple[str, str] | None = None, trigger: str = "auto") -> Entry:
        b = self.base("system")
        metadata: Entry = {"trigger": trigger, "preTokens": 1000, "postTokens": 100}
        if preserved is not None:
            metadata["preservedSegment"] = {
                "headUuid": preserved[0],
                "anchorUuid": preserved[0],
                "tailUuid": preserved[1],
            }
        b.update(
            {
                "subtype": "compact_boundary",
                "content": "Conversation compacted",
                "compactMetadata": metadata,
                "parentUuid": None,
                "logicalParentUuid": b["parentUuid"],
            }
        )
        self.add(b)
        self.user(summary, isCompactSummary=True, isVisibleInTranscriptOnly=True)
        return b

    def context(self, text: str, event: str = "UserPromptSubmit") -> Entry:
        """A hook's additionalContext, as Claude Code records it."""
        return self.attachment(
            {"type": "hook_additional_context", "content": [text], "hookName": event, "hookEvent": event}
        )

    def prompt_twice(self, text: str, context: str) -> Entry:
        """A prompt and its hook context, each written twice in a row, the
        copies with the original's uuid, parent and time, as Claude Code has
        been seen to write them."""
        prompt = self.prompt(text)
        self.entries.append(dict(prompt))
        self.entries.append(dict(self.context(context)))
        return prompt

    def interrupt(self, for_tool_use: bool = False) -> Entry:
        text = "[Request interrupted by user for tool use]" if for_tool_use else "[Request interrupted by user]"
        return self.user([{"type": "text", "text": text}])

    def queued(self, prompt: str, origin: str = "human", mode: str = "prompt") -> Entry:
        return self.attachment(
            {"type": "queued_command", "commandMode": mode, "prompt": prompt, "origin": {"kind": origin}}
        )

    def peer(self, text: str, sender: str = "a1") -> Entry:
        return self.user(text, isMeta=True, origin={"kind": "peer", "from": sender}, promptSource="system")

    def noise(self) -> None:
        """Bookkeeping entries that carry no message."""
        self.add({"type": "permission-mode", "permissionMode": "default", "sessionId": self.session})
        e = self.base("system")
        e["subtype"] = "turn_duration"
        self.add(e)

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e) + "\n")
        return path
