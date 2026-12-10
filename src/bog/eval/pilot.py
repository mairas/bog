"""The extraction pilot: extraction measured on a sample before the history
run, per model, for quality, lessons, calls and wall-clock.

The sample: spans of interactive transcripts (the sweep's eligibility rules)
outside full-1's report half, which the harness's own split computes from
full-1's turns file and the seed it was split with. A span is what the
extractor reads (extract.read_span, with the configured cap) from a starting
point, and a starting point is a prompt anywhere in a session, so spans are
not all session openings. The prompts are ordered by time and cut into
equal-count buckets; each bucket gives its share of the sample, drawn by the
seed, at most one span a session so that no two spans overlap. The sample
is pinned in the run's manifest with the config it was drawn under, each span
with its session's scopes and those of the directories it worked in
(extract.touch), resolved then so that grading never asks git.

Only transcripts are a source: the older sessions' file is U12's, so they
are neither sampled nor counted, and the report says so.

Extraction: for each model, every sampled span runs through the extractor's
own path (draft, search, reconcile, write) into the model's scratch store
under the run, which started as a copy of the live store's memory files, so
search and reconcile meet the real memories. Extraction state (watermarks,
claims, failures) is the scratch store's. The live store is read once, when
the run is made, and never written.

Grading: each extracted memory once (extract_grade), with its span's scopes
from the manifest. The report: per model, the quality rates, lessons, calls
and wall-clock per span, provenance shares, duplicates and drops, and the
history run's extrapolation, which is the per-span figures times the number
of spans the eligible transcripts hold under the span rules, counted without
a model call. It states figures only.

Results are appended as they are made, so a rerun after an abort skips spans
already extracted and memories already graded.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

from bog import claude, config, extract, state, sweep
from bog.context import ProjectScopes
from bog.eval import extract_grade as g
from bog.eval import replay as r
from bog.eval.results import (
    TIME_FORMAT,
    Json,
    Malformed,
    Results,
    calls_from,
    integer,
    integers,
    objects,
    optional_string,
    string,
    strings,
)
from bog.eval.run import UsageError, load_turns, name, private_dir, write_private
from bog.prompts import REGISTRY_FILE, bundled
from bog.provenance import SESSION, TOOL, USER
from bog.store.files import KINDS
from bog.store.index import MEMORIES_DIR
from bog.store.store import Store
from bog.transcripts import MESSAGE_TYPES, Entry, active, list_transcripts, prompt_text, read_entries

DEFAULT_SPANS = 30
DEFAULT_BUCKETS = 6
DEFAULT_MODELS = ("sonnet", "haiku")
MANIFEST, CONFIG_FILE, EXTRACTS, GRADES, REPORT_FILE, STORES = (
    "pilot.json",
    "config.toml",
    "extract.jsonl",
    "grades.jsonl",
    "pilot-report.md",
    "stores",
)
TRANSCRIPTS = "transcripts"  # the one source the pilot measures
ELIGIBLE = "eligible"
# A span the extractor finished but whose record a killed run lost: its
# memories count, its calls are unknown.
UNRECORDED = "unrecorded"
PROVENANCES = (USER, SESSION, TOOL)
# The criterion a memory can fail while every statement in it is true.
CITED = "cited"
SECONDS_PER_HOUR = 3600

Clock = Callable[[], datetime]


# --- the manifest -----------------------------------------------------------------------


@dataclass(frozen=True)
class SampledSpan:
    session: str
    path: str
    scope: list[str]  # the session's repo and dir scopes when the run was made
    # The repo and dir scopes of the directories the span worked in, as
    # extract.touch resolved them when the run was made; none in an older run.
    touched: list[str]
    bucket: int
    after: str | None  # the entry before its first prompt; None at the session's start
    end: str
    first_at: str
    end_at: str
    chars: int  # as the extractor renders it


@dataclass(frozen=True)
class History:
    """What the history run would extract from one source."""

    transcripts: int
    spans: int
    chars: int


@dataclass
class Manifest:
    created: str
    store: str
    projects: str
    turns: str
    split_seed: int
    seed: int
    spans: int
    buckets: int
    models: list[str]
    eligible: int  # transcripts
    excluded: int  # report-half sessions among them
    report_half: list[str]  # full-1's report-half sessions, never sampled
    span_chars: int
    history: dict[str, History]
    sample: list[SampledSpan] = field(default_factory=list[SampledSpan])


def _span(raw: Json) -> SampledSpan:
    return SampledSpan(
        string(raw, "session"),
        string(raw, "path"),
        strings(raw, "scope") or [],
        strings(raw, "touched") or [],
        integer(raw, "bucket"),
        optional_string(raw, "after"),
        string(raw, "end"),
        string(raw, "first_at"),
        string(raw, "end_at"),
        integer(raw, "chars"),
    )


def _manifest(raw: Json) -> Manifest:
    history = raw.get("history")
    if not isinstance(history, dict):
        raise Malformed("history is not an object")
    report = strings(raw, "report_half")
    if report is None:
        raise Malformed("report_half is missing")
    by_source: dict[str, History] = {}
    for source, value in cast(Json, history).items():
        item = r.obj(value)
        by_source[source] = History(integer(item, "transcripts"), integer(item, "spans"), integer(item, "chars"))
    return Manifest(
        string(raw, "created"),
        string(raw, "store"),
        string(raw, "projects"),
        string(raw, "turns"),
        integer(raw, "split_seed"),
        integer(raw, "seed"),
        integer(raw, "spans"),
        integer(raw, "buckets"),
        strings(raw, "models") or [],
        integer(raw, "eligible"),
        integer(raw, "excluded"),
        report,
        integer(raw, "span_chars"),
        by_source,
        [_span(s) for s in objects(raw, "sample") or []],
    )


# --- results ----------------------------------------------------------------------------

ExtractKey = tuple[str, str]


@dataclass
class ExtractRecord:
    model: str
    session: str
    status: str
    detail: str
    written: list[int]
    duplicates: int
    dropped: int
    calls: list[claude.Call] | None  # None for an unrecorded span
    at: str

    @property
    def key(self) -> ExtractKey:
        return (self.model, self.session)


def _extract_record(raw: Json) -> ExtractRecord:
    return ExtractRecord(
        string(raw, "model"),
        string(raw, "session"),
        string(raw, "status"),
        string(raw, "detail"),
        integers(raw, "written") or [],
        integer(raw, "duplicates"),
        integer(raw, "dropped"),
        None if raw.get("calls") is None else calls_from(raw),
        string(raw, "at"),
    )


def extract_results(path: Path) -> Results[ExtractRecord, ExtractKey]:
    return Results(path, _extract_record, lambda rec: rec.key)


# --- sampling ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Start:
    """A prompt a span can start at."""

    session: str
    path: str
    at: str
    uuid: str
    after: str | None


def report_half(turns: Path, seed: int) -> set[str]:
    """The sessions the harness puts in the report half of the run made from
    the turns file with the seed."""
    strata: dict[str, list[str]] = {}
    for t in load_turns(turns):
        strata.setdefault(t.session, []).append(t.stratum)
    try:
        halves = r.split(strata, seed)
    except ValueError as e:
        raise UsageError(f"{turns}: {e}") from None
    return {session for session, half in halves.items() if half == r.REPORT}


def starts(path: Path, entries: list[Entry]) -> list[Start]:
    """The session's prompts on its active branch, each with the entry before
    it; a prompt written twice is one start, at its first copy."""
    before: dict[int, str | None] = {}
    last: str | None = None
    for e in entries:
        before[id(e)] = last
        uuid = e.get("uuid")
        if isinstance(uuid, str):
            last = uuid
    found: list[Start] = []
    seen: set[str] = set()
    for e in active(entries):
        uuid, at = e.get("uuid"), e.get("timestamp")
        message = e.get("type") in MESSAGE_TYPES and isinstance(uuid, str) and isinstance(at, str)
        if message and prompt_text(e) is not None and uuid not in seen:
            seen.add(cast(str, uuid))
            found.append(Start(path.stem, str(path), cast(str, at), cast(str, uuid), before[id(e)]))
    return found


def _read(entries: list[Entry], after: str | None, settings: config.Config, now: datetime) -> extract.Span:
    rules = settings.extract
    quiet = timedelta(minutes=rules.quiet_minutes)
    return extract.read_span(entries, after, now, quiet, rules.skip_tools, True, rules.span_chars)


def history_spans(entries: list[Entry], settings: config.Config, now: datetime) -> list[extract.Span]:
    """The spans a history run reads from the session, watermark after
    watermark, until none is left or a span's end does not advance."""
    return extract.spans(entries, None, now, settings)


def draw(candidates: list[Start], spans: int, buckets: int, seed: int) -> list[tuple[int, Start]]:
    """Each bucket's share of the sample, at most one start a session."""
    ordered = sorted(candidates, key=lambda s: (s.at, s.session, s.uuid))
    rng = random.Random(seed)
    used: set[str] = set()
    drawn: list[tuple[int, Start]] = []
    for b in range(buckets):
        members = ordered[b * len(ordered) // buckets : (b + 1) * len(ordered) // buckets]
        share = spans // buckets + (1 if b < spans % buckets else 0)
        rng.shuffle(members)
        picked: list[Start] = []
        for start in members:
            if len(picked) == share:
                break
            if start.session not in used:
                used.add(start.session)
                picked.append(start)
        drawn += [(b, s) for s in sorted(picked, key=lambda s: (s.at, s.session, s.uuid))]
    return drawn


# --- the run ----------------------------------------------------------------------------


class Pilot:
    def __init__(self, directory: Path, manifest: Manifest) -> None:
        self.dir, self.manifest = directory, manifest

    @classmethod
    def open(cls, runs: Path, run_id: str) -> Pilot:
        directory = runs / name(run_id, "run id")
        try:
            raw: object = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise UsageError(f"no pilot {run_id}") from None
        try:
            return cls(directory, _manifest(r.obj(raw)))
        except ValueError as e:
            raise UsageError(f"pilot {run_id}: its manifest is unreadable: {e}") from None

    def path(self, file: str) -> Path:
        return self.dir / file

    def settings(self) -> config.Config:
        return config.load(self.path(CONFIG_FILE))

    def scratch(self, model: str) -> Path:
        return self.dir / STORES / name(model, "model")


def create(
    runs: Path,
    run_id: str,
    *,
    store: Path,
    projects: Path,
    turns: Path,
    config_path: Path,
    split_seed: int,
    seed: int,
    spans: int,
    buckets: int,
    models: list[str],
    now: datetime,
) -> Pilot:
    directory = runs / name(run_id, "run id")
    for model in models:
        name(model, "model")
    if len(set(models)) != len(models):
        raise UsageError("a model is named twice")
    if directory.exists():
        raise UsageError(f"run {run_id} exists")
    if not store.is_dir():
        raise UsageError(f"no store at {store}")
    settings = config.load(config_path)
    excluded = report_half(turns, split_seed)
    quiet = timedelta(minutes=settings.extract.quiet_minutes)
    listing = [info for info, status, _ in list_transcripts(projects, now, quiet) if status == ELIGIBLE]
    candidates: list[Start] = []
    cwds: dict[str, str | None] = {}
    counted, chars = 0, 0
    for info in listing:
        entries = read_entries(info.path)
        found = history_spans(entries, settings, now)
        counted, chars = counted + len(found), chars + sum(s.chars for s in found)
        if info.session_id not in excluded:
            candidates += starts(info.path, entries)
            cwds[info.session_id] = info.cwd
    sample: list[SampledSpan] = []
    resolved = ProjectScopes(settings)
    for bucket, start in draw(candidates, spans, buckets, seed):
        span = _read(read_entries(Path(start.path)), start.after, settings, now)
        extract.touch(span, resolved, settings.extract.skip_tools)
        scope = sweep.scope_of(cwds[start.session], settings)
        if scope is None:
            raise UsageError(f"{sweep.NO_GIT}, so a session's scope is unknown")
        sample.append(
            SampledSpan(
                start.session,
                start.path,
                list(scope),
                list(span.touched),
                bucket,
                start.after,
                span.end,
                span.first_at.strftime(TIME_FORMAT),
                span.end_at.strftime(TIME_FORMAT),
                span.chars,
            )
        )
    manifest = Manifest(
        now.astimezone(UTC).strftime(TIME_FORMAT),
        str(store.resolve()),
        str(projects.resolve()),
        str(turns.resolve()),
        split_seed,
        seed,
        spans,
        buckets,
        models,
        len(listing),
        sum(1 for info in listing if info.session_id in excluded),
        sorted(excluded),
        settings.extract.span_chars,
        {TRANSCRIPTS: History(len(listing), counted, chars)},
        sample,
    )
    private_dir(runs)
    # Built beside its place and renamed into it whole, so a failed or killed
    # run leaves no directory that holds no manifest under the run's name.
    building = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=runs))
    try:
        if config_path.is_file():
            write_private(building / CONFIG_FILE, config_path.read_text(encoding="utf-8"))
        private_dir(building / STORES)
        for model in models:
            scratch = private_dir(building / STORES / model)
            if (store / MEMORIES_DIR).is_dir():
                shutil.copytree(store / MEMORIES_DIR, scratch / MEMORIES_DIR)
        write_private(building / MANIFEST, json.dumps(asdict(manifest), indent=1))
        building.rename(directory)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return Pilot(directory, manifest)


# --- extraction and grading -------------------------------------------------------------


def _span_memories(store: Store, span: SampledSpan) -> list[int]:
    return sorted(
        m.id
        for kind in KINDS
        for m in store.history(kind)
        if m.layer == extract.EXTRACTED_LAYER
        and m.source.get("session") == span.session
        and m.source.get("span_end") == span.end
    )


def _extract_one(store: Store, span: SampledSpan, model: str, settings: config.Config, clock: Clock) -> ExtractRecord:
    current = state.load_span(store.root, span.session)
    at = clock().astimezone(UTC).strftime(TIME_FORMAT)
    # A run killed after the span's writes, before or after its watermark:
    # the extractor would skip to the session's next span.
    written = _span_memories(store, span)
    if current.through == span.end or written:
        return ExtractRecord(model, span.session, UNRECORDED, "", written, 0, 0, None, at)
    if current.through != span.after:
        state.save_span(store.root, span.session, state.SpanState(through=span.after))
    chosen = replace(settings, models=replace(settings.models, extract=model))
    out = extract.extract(store, Path(span.path), tuple(span.scope), chosen, clock, complete=True, force=True)
    return ExtractRecord(
        model,
        span.session,
        out.status,
        out.detail,
        [m.id for m in out.written],
        out.duplicates,
        out.dropped,
        out.made,
        clock().astimezone(UTC).strftime(TIME_FORMAT),
    )


def extract_sample(pilot: Pilot, clock: Clock) -> int:
    """Every sampled span not yet extracted, model by model: how many ran."""
    results = extract_results(pilot.path(EXTRACTS))
    settings = pilot.settings()
    ran = 0
    for model in pilot.manifest.models:
        with Store(pilot.scratch(model), settings.never_store) as store:
            for span in pilot.manifest.sample:
                if results.get((model, span.session)) is not None:
                    continue
                record = _extract_one(store, span, model, settings, clock)
                results.append(record)
                ran += 1
    return ran


def _grader(pilot: Pilot, judge_model: str, effort: str | None) -> g.Grader:
    prompt = bundled(g.PROMPT_NAME, pilot.path(REGISTRY_FILE))
    return g.Grader(g.grade_results(pilot.path(GRADES)), prompt, model=judge_model, effort=effort)


def grade_sample(pilot: Pilot, judge_model: str, effort: str | None, now: datetime) -> int:
    """Every extracted memory not yet graded: how many were graded."""
    extracted = extract_results(pilot.path(EXTRACTS))
    grader = _grader(pilot, judge_model, effort)
    settings = pilot.settings()
    graded = 0
    for model in pilot.manifest.models:
        with Store(pilot.scratch(model), settings.never_store) as store:
            for span in pilot.manifest.sample:
                record = extracted.get((model, span.session))
                pending = [i for i in record.written if grader.done(model, i) is None] if record else []
                if not pending:
                    continue
                items = _read(read_entries(Path(span.path)), span.after, settings, now).items
                for memory_id in pending:
                    memory = store.get(memory_id)
                    if memory is None:
                        raise UsageError(f"bog:{memory_id} is missing from the {model} scratch store")
                    grader.grade(model, store, memory, span.scope, items, touched=span.touched)
                    graded += 1
    return graded


# --- the report -------------------------------------------------------------------------


def _per(total: float, count: int) -> float | None:
    return total / count if count else None


@dataclass
class ModelFigures:
    model: str
    spans: int = 0  # recorded
    failed: int = 0
    measured: int = 0  # spans whose calls are known
    lessons: int = 0  # memories written
    duplicates: int = 0
    dropped: int = 0
    calls: int = 0
    seconds: float = 0.0
    chars: int = 0  # of the measured spans
    provenance: dict[str, int] = field(default_factory=dict[str, int])
    graded: int = 0
    grade_failed: int = 0
    passed: dict[str, int] = field(default_factory=lambda: dict.fromkeys(g.CRITERIA, 0))
    all_but_cited: int = 0
    all_passed: int = 0

    @property
    def unrecorded(self) -> int:
        return self.spans - self.measured - self.failed

    @property
    def lessons_per_span(self) -> float | None:
        return _per(self.lessons, self.spans)

    @property
    def calls_per_span(self) -> float | None:
        return _per(self.calls, self.measured + self.failed)

    @property
    def seconds_per_span(self) -> float | None:
        return _per(self.seconds, self.measured + self.failed)

    def rate(self, criterion: str) -> float | None:
        return _per(self.passed[criterion], self.graded)

    @property
    def overall(self) -> float | None:
        return _per(self.all_passed, self.graded)


@dataclass
class Report:
    run: str
    manifest: Manifest
    judge_model: str
    effort: str | None
    models: dict[str, ModelFigures]

    @property
    def history(self) -> dict[str, History]:
        return self.manifest.history

    def extrapolated(self, figures: ModelFigures, source: str) -> tuple[float | None, float | None]:
        """Model calls and seconds for the source's history run."""
        spans = self.history[source].spans
        calls, seconds = figures.calls_per_span, figures.seconds_per_span
        return (None if calls is None else calls * spans, None if seconds is None else seconds * spans)

    def text(self) -> str:
        return _text(self)


def build_report(pilot: Pilot, judge_model: str, effort: str | None) -> Report:
    extracted = extract_results(pilot.path(EXTRACTS))
    grader = _grader(pilot, judge_model, effort)
    settings = pilot.settings()
    models: dict[str, ModelFigures] = {}
    for model in pilot.manifest.models:
        f = models[model] = ModelFigures(model)
        with Store(pilot.scratch(model), settings.never_store) as store:
            for span in pilot.manifest.sample:
                record = extracted.get((model, span.session))
                if record is None:
                    continue
                f.spans += 1
                f.lessons += len(record.written)
                f.duplicates += record.duplicates
                f.dropped += record.dropped
                if record.status not in (extract.EXTRACTED, extract.NOTHING, UNRECORDED):
                    f.failed += 1
                elif record.calls is not None:
                    f.measured += 1
                    f.chars += span.chars
                if record.calls is not None:
                    f.calls += len(record.calls)
                    f.seconds += sum(c.wall_seconds for c in record.calls)
                for memory_id in record.written:
                    memory = store.get(memory_id)
                    provenance = memory.source.get("provenance") if memory is not None else None
                    if isinstance(provenance, str):
                        f.provenance[provenance] = f.provenance.get(provenance, 0) + 1
                    _count_grade(f, grader.done(model, memory_id))
    return Report(pilot.dir.name, pilot.manifest, judge_model, effort, models)


def _count_grade(f: ModelFigures, grade: g.GradeRecord | None) -> None:
    if grade is None:
        return
    if grade.criteria is None:
        f.grade_failed += 1
        return
    f.graded += 1
    for criterion, verdict in grade.criteria.items():
        f.passed[criterion] += verdict.passed
    f.all_but_cited += all(v.passed for c, v in grade.criteria.items() if c != CITED)
    f.all_passed += all(v.passed for v in grade.criteria.values())


def _number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _share(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.0%})" if total else "-"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _text(report: Report) -> str:
    m = report.manifest
    figures = list(report.models.values())
    names = [f.model for f in figures]
    out = [
        f"# Extraction pilot {report.run}",
        "",
        f"Sample: {len(m.sample)} spans of {m.spans} asked for, in {m.buckets} time buckets, seed {m.seed}; "
        f"{m.eligible} eligible transcripts, {m.excluded} of them in full-1's report half (split seed "
        f"{m.split_seed}) and left out. Span cap {m.span_chars:,} characters. "
        f"Judge {report.judge_model}, effort {report.effort or 'default'}.",
        "",
        "## Quality",
        "",
        *_table(
            ["criterion", *names],
            [[c, *(_share(f.passed[c], f.graded) for f in figures)] for c in g.CRITERIA]
            + [["all but cited", *(_share(f.all_but_cited, f.graded) for f in figures)]]
            + [["all five", *(_share(f.all_passed, f.graded) for f in figures)]]
            + [["grades failed", *(str(f.grade_failed) for f in figures)]],
        ),
        "",
        "## Extraction",
        "",
        *_table(
            ["figure", *names],
            [
                ["spans run", *(str(f.spans) for f in figures)],
                ["spans failed", *(str(f.failed) for f in figures)],
                ["spans with unknown calls", *(str(f.unrecorded) for f in figures)],
                ["lessons written", *(str(f.lessons) for f in figures)],
                ["lessons per span", *(_number(f.lessons_per_span) for f in figures)],
                ["duplicates", *(str(f.duplicates) for f in figures)],
                ["dropped", *(str(f.dropped) for f in figures)],
                ["model calls per span", *(_number(f.calls_per_span) for f in figures)],
                ["wall-clock seconds per span", *(_number(f.seconds_per_span, 1) for f in figures)],
                ["characters per span", *(_number(_per(f.chars, f.measured), 0) for f in figures)],
            ]
            + [
                [f"{kind} provenance", *(_share(f.provenance.get(kind, 0), f.lessons) for f in figures)]
                for kind in PROVENANCES
            ],
        ),
        "",
        "## Extrapolation to the history run",
        "",
    ]
    rows: list[list[str]] = []
    for source, history in report.history.items():
        per_span = _number(_per(history.chars, history.spans), 0)
        for f in figures:
            calls, seconds = report.extrapolated(f, source)
            hours = None if seconds is None else seconds / SECONDS_PER_HOUR
            rows.append([source, str(history.spans), per_span, f.model, _number(calls, 0), _number(hours, 1)])
    out += _table(["source", "spans", "characters per span", "model", "model calls", "hours, one at a time"], rows)
    out += [
        "",
        "Older sessions are neither sampled nor counted: their source's format is U12's.",
        "Sampled spans start at any prompt, history spans at a session's start or a cap; "
        "compare the characters per span of the two before scaling.",
        "",
    ]
    return "\n".join(out)
