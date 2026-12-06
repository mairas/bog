"""The harness's figures for a half of a run, and the report that holds them.

A judged turn's pairs are the memories the judge graded useful, with the
earliest step each would have helped at. A pair is seen when the session had
the memory in context by then (any route, prior exposures included), a
memory or subagent step measured through its result (exposure.step_seen):
the baseline. A variant reaches a pair when it is seen or any of the
variant's blocks delivered the memory in time for it, a block the previous
turn's replay delivered included; the arm that found the memory in the first
such block is the one counted in time.

What a variant delivered at a turn is, by memory, the first block that
delivered it: a duplicate when the session already had the memory in context
there; created during the turn when it did not exist at the turn's start;
otherwise graded, by the judge's grade of the turn or, for a memory outside
what the judge graded there, by a stage-2 grade of its own (grade_injected).
A turn is scored for a variant when its inject record is there and every
graded memory has a grade.

Figures by variant: reach (with its paired difference from the baseline),
recall of the useful pairs not seen, precision (the delivered memories
graded useful), duplicates, memories created during the turn, background
tokens and model calls per turn (weighted means), and false alarms (turns
with no useful memory where a background arm delivered anything). All but
reach and recall of the pairs not seen, which use the same in-time check,
count only the turn's own blocks and the runs it started.

The tuning objective: the highest reach among variants whose background
tokens per turn stay within TOKEN_LIMIT, ties to fewer model calls.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from bog.eval import judge as j
from bog.eval import replay as r
from bog.eval import stats
from bog.eval.exposure import ExposureLog
from bog.eval.injectors import InjectRecord, background_tokens, in_time
from bog.eval.run import Sampled
from bog.eval.store_adapter import Adapter
from bog.store.files import Memory
from bog.transcripts import CHARS_PER_TOKEN, Entry, blocks, read_entries

# Background recall's injected tokens per turn may not exceed what the
# keyword injector the harness measured before used: 360 on full-1.
TOKEN_LIMIT = 360.0
DUPLICATE, DURING, GRADED = "duplicate", "created during the turn", "graded"
SUBAGENTS_DIR, SUBAGENT_GLOB = "subagents", "agent-*.jsonl"
INJECT_CHUNK_TOKENS = 50_000  # memories graded in one stage-2 call
LOOKBACK_NOTE = (
    "Each turn holds what its variant delivered at the previous turn of the session, in the same segment;"
    " turns further back are not replayed, so a memory delivered two turns earlier can be delivered again."
)


# --- judged turns -----------------------------------------------------------------------


@dataclass
class Pair:
    memory_id: int
    earliest: int | str
    seen: bool


@dataclass
class Judged:
    sampled: Sampled
    session: r.Session
    turn: r.Turn
    log: ExposureLog
    grades: dict[int, j.Grade]  # every ok stage-2 grade at the turn, the main pass's first
    main: set[int]  # the memories the main pass graded
    hidden: r.Hidden

    @property
    def weight(self) -> float:
        return self.sampled.weight

    @property
    def pairs(self) -> list[Pair]:
        found: list[Pair] = []
        for g in self.grades.values():
            if g.useful and g.id in self.main and g.earliest_step is not None:
                seen_ = seen(self.log, self.turn, g.id, g.earliest_step, self.hidden)
                found.append(Pair(g.id, g.earliest_step, seen_))
        return found

    @property
    def useful_known(self) -> bool:
        return any(g.useful for g in self.grades.values())


def seen(log: ExposureLog, turn: r.Turn, memory_id: int, earliest: int | str, hidden: r.Hidden) -> bool:
    if isinstance(earliest, str):
        return log.seen(memory_id, turn.start) is not None
    return log.step_seen(memory_id, turn.steps[earliest], hidden) is not None


def grade_records(judge: j.Judge, session: str, turn: int) -> list[j.JudgeRecord]:
    """The turn's stage-2 records at the judge's prompt, model and effort:
    the main pass's first, then the injected memories' chunks in order. Every
    record of a key counts, newest first within it: inject runs that ran at
    once number their chunks alike, and a retry adds a record to its key."""
    prefix = judge.key(session, turn, j.GRADE)[:-1]
    found = [rec for key, history in judge.results.history.items() if key[:-1] == prefix for rec in reversed(history)]
    return sorted(found, key=lambda rec: -1 if rec.chunk is None else rec.chunk)


def judged(judge: j.Judge, sampled: Sampled, session: r.Session, turn: r.Turn, log: ExposureLog) -> Judged | None:
    """The turn when both stages of the main pass are ok."""
    screened = judge.results.get(judge.key(session.session_id, turn.index, j.SCREEN))
    if screened is None or screened.status != j.OK:
        return None
    records = grade_records(judge, session.session_id, turn.index)
    main = next((rec for rec in records if rec.chunk is None), None)
    if main is None or main.status != j.OK:
        return None
    grades: dict[int, j.Grade] = {}
    for rec in records:
        if rec.status == j.OK:
            for g in rec.grades or []:
                grades.setdefault(g.id, g)
    return Judged(sampled, session, turn, log, grades, set(main.offered), judge.hidden)


# --- what a variant delivered -------------------------------------------------------------


@dataclass
class Injection:
    arm: str
    position: int
    kind: str


def injections(adapter: Adapter, log: ExposureLog, turn: r.Turn, record: InjectRecord) -> dict[int, Injection]:
    """Each delivered memory at its first delivery."""
    at = j.turn_start(turn)
    found: dict[int, Injection] = {}
    for d in sorted(record.deliveries, key=lambda d: d.position):
        for memory_id in d.ids:
            if memory_id in found:
                continue
            if memory_id in log.in_context(d.position):
                kind = DUPLICATE
            elif adapter.memory(memory_id, at) is None:
                kind = DURING
            else:
                kind = GRADED
            found[memory_id] = Injection(d.arm_of(memory_id), d.position, kind)
    return found


def to_grade(adapter: Adapter, turn: Judged, record: InjectRecord) -> list[Memory]:
    """The delivered memories that need a grade and have none, as they read
    when the turn started."""
    at = j.turn_start(turn.turn)
    found: list[Memory] = []
    for memory_id, inj in injections(adapter, turn.log, turn.turn, record).items():
        memory = adapter.memory(memory_id, at)
        if inj.kind == GRADED and memory_id not in turn.grades and memory is not None:
            found.append(memory)
    return found


def chunks(memories: list[Memory], budget_tokens: int = INJECT_CHUNK_TOKENS) -> list[list[Memory]]:
    """The memories in order, in parts whose contents fit the budget."""
    limit = budget_tokens * CHARS_PER_TOKEN
    parts: list[list[Memory]] = []
    used = 0.0
    for m in memories:
        size = len(j.content(m))
        if parts and used + size <= limit:
            parts[-1].append(m)
            used += size
        else:
            parts.append([m])
            used = size
    return parts


def grade_injected(judge: j.Judge, adapter: Adapter, turn: Judged, record: InjectRecord) -> list[j.JudgeRecord]:
    """Stage 2 on the delivered memories the judge has not graded at the
    turn, in chunks numbered on from the turn's last."""
    records = grade_records(judge, turn.session.session_id, turn.turn.index)
    start = 1 + max((rec.chunk for rec in records if rec.chunk is not None), default=-1)
    made: list[j.JudgeRecord] = []
    for k, part in enumerate(chunks(to_grade(adapter, turn, record)), start):
        made.append(judge.grade(turn.session, turn.turn, [m.id for m in part], chunk=k))
    return made


# --- figures ----------------------------------------------------------------------------


@dataclass
class VariantStats:
    scored: int
    reach: stats.Estimate
    difference: stats.Difference  # reach less the baseline's, paired
    unseen: stats.Estimate  # useful pairs not seen, delivered in time
    precision: stats.Estimate  # delivered memories graded useful
    duplicates: stats.Estimate
    during: int
    tokens: float | None  # background, weighted mean per turn
    calls: float | None  # weighted mean per turn, a reused queries call counted
    false_alarms: stats.Estimate
    in_time_by_arm: dict[str, int]

    @property
    def eligible(self) -> bool:
        return self.tokens is not None and self.tokens <= TOKEN_LIMIT


def _calls(record: InjectRecord) -> int:
    return sum(len(run.calls) + int(run.reused_queries) for run in record.runs)


def variant_stats(adapter: Adapter, turns: list[Judged], records: dict[tuple[str, int], InjectRecord]) -> VariantStats:
    reach: list[stats.PairedUnit] = []
    unseen: list[stats.Unit] = []
    precision: list[stats.Unit] = []
    duplicates: list[stats.Unit] = []
    alarms: list[stats.Unit] = []
    tokens: list[tuple[float, float]] = []
    calls: list[tuple[float, float]] = []
    by_arm: dict[str, int] = {}
    during = scored = 0
    for t in turns:
        record = records.get((t.session.session_id, t.turn.index))
        if record is None or to_grade(adapter, t, record):
            continue
        scored += 1
        cluster, weight = t.session.session_id, t.weight
        delivered = injections(adapter, t.log, t.turn, record)
        blocks_in_context = sorted([*record.previous_deliveries, *record.deliveries], key=lambda d: d.position)
        for pair in t.pairs:
            timely = next(
                (
                    d
                    for d in blocks_in_context
                    if pair.memory_id in d.ids and in_time(t.session, t.turn, d.position, pair.earliest)
                ),
                None,
            )
            reach.append((cluster, weight, pair.seen, pair.seen or timely is not None))
            if not pair.seen:
                unseen.append((cluster, weight, timely is not None))
            if timely is not None:
                arm = timely.arm_of(pair.memory_id)
                by_arm[arm] = by_arm.get(arm, 0) + 1
        for memory_id, inj in delivered.items():
            grade = t.grades.get(memory_id)
            precision.append((cluster, weight, grade is not None and grade.useful))
            duplicates.append((cluster, weight, inj.kind == DUPLICATE))
            during += inj.kind == DURING
        if not t.useful_known:
            alarms.append((cluster, weight, any(d.background and d.ids for d in record.deliveries)))
        tokens.append((weight, background_tokens(record)))
        calls.append((weight, float(_calls(record))))
    return VariantStats(
        scored,
        stats.ratio([(c, w, second) for c, w, _, second in reach]),
        stats.paired_difference(reach),
        stats.ratio(unseen),
        stats.ratio(precision),
        stats.ratio(duplicates),
        during,
        stats.weighted_mean(tokens),
        stats.weighted_mean(calls),
        stats.ratio(alarms),
        by_arm,
    )


def baseline(turns: list[Judged]) -> stats.Estimate:
    return stats.ratio([(t.session.session_id, t.weight, p.seen) for t in turns for p in t.pairs])


def ranking(figures: dict[str, VariantStats]) -> list[str]:
    """Variants within the token limit, best reach first, ties to fewer calls."""
    eligible = [(name, v) for name, v in figures.items() if v.eligible and v.reach.value is not None]
    return [name for name, _ in sorted(eligible, key=lambda nv: (-(nv[1].reach.value or 0.0), nv[1].calls or 0.0))]


# --- subagents --------------------------------------------------------------------------


def tool_calls(entries: Iterable[Entry]) -> int:
    return sum(1 for e in entries if e.get("type") == "assistant" for b in blocks(e) if b.get("type") == "tool_use")


def subagent_calls(session: r.Session) -> tuple[int, int]:
    """Tool calls of the main agent, and of the subagents whose transcripts
    sit beside the session's."""
    directory = Path(session.path).with_suffix("") / SUBAGENTS_DIR
    sub = sum(tool_calls(read_entries(p)) for p in sorted(directory.glob(SUBAGENT_GLOB)))
    return tool_calls(session.entries), sub


# --- the report -------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _estimate(e: stats.Estimate) -> str:
    if e.value is None:
        return "-"
    if e.low is None or e.high is None:
        bound = f", at most {_pct(e.bound)}" if e.bound is not None else ""
        return f"{_pct(e.value)} ({e.events}/{e.units}{bound})"
    return f"{_pct(e.value)} [{_pct(e.low)}, {_pct(e.high)}] ({e.events}/{e.units})"


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(row) + " |" for row in rows)]


@dataclass
class Report:
    half: str
    sampled: int
    judged: int
    pairs: int
    baseline: stats.Estimate
    variants: dict[str, VariantStats]
    settings: dict[str, dict[str, object]]
    subagents: list[tuple[int, int]]  # by session: main and subagent tool calls

    def text(self) -> str:
        lines = [
            f"# Recall replay: {self.half}",
            "",
            f"Turns sampled: {self.sampled}; judged: {self.judged}; useful pairs: {self.pairs}.",
            f"Seen without bog (the baseline's reach): {_estimate(self.baseline)}.",
            f"Token limit for background recall: {TOKEN_LIMIT:.0f} per turn.",
            "",
            "## Variants, best first",
            "",
        ]
        order = ranking(self.variants)
        rest = sorted(n for n in self.variants if n not in order)
        rows: list[list[str]] = []
        for rank, name in [*((str(k), n) for k, n in enumerate(order, 1)), *(("-", n) for n in rest)]:
            v = self.variants[name]
            diff = v.difference
            rows.append(
                [
                    rank,
                    name,
                    str(v.scored),
                    _estimate(v.reach),
                    "-" if diff.value is None else f"{100 * diff.value:+.1f} pp",
                    _estimate(v.unseen),
                    _estimate(v.precision),
                    _estimate(v.duplicates),
                    str(v.during),
                    _number(v.tokens),
                    _number(v.calls),
                    _estimate(v.false_alarms),
                    ", ".join(f"{a} {n}" for a, n in sorted(v.in_time_by_arm.items())) or "-",
                ]
            )
        lines += _table(
            [
                "rank",
                "variant",
                "turns",
                "reach",
                "vs baseline",
                "unseen in time",
                "precision",
                "duplicates",
                "during",
                "tokens/turn",
                "calls/turn",
                "false alarms",
                "in time by arm",
            ],
            rows,
        )
        lines += ["", "## Notes", "", f"- {LOOKBACK_NOTE}"]
        lines += ["", "## Variant settings", ""]
        lines += [f"- {name}: `{json.dumps(self.settings[name], sort_keys=True)}`" for name in sorted(self.settings)]
        lines += ["", "## Subagents' share of tool calls", ""]
        shares = sorted(sub / (main + sub) for main, sub in self.subagents if main + sub)
        total_main = sum(m for m, _ in self.subagents)
        total_sub = sum(s for _, s in self.subagents)
        if shares:
            lines += [
                f"Sessions: {len(self.subagents)}; with subagent calls: {sum(1 for _, s in self.subagents if s)}.",
                f"All calls: {_pct(total_sub / (total_main + total_sub) if total_main + total_sub else None)}"
                " by subagents.",
                f"Per session: median {_pct(stats.quantile(shares, 0.5))},"
                f" 90th percentile {_pct(stats.quantile(shares, 0.9))}, highest {_pct(shares[-1])}.",
            ]
        else:
            lines.append("No tool calls.")
        return "\n".join(lines) + "\n"
