"""The recall replay harness: `python -m bog.eval`.

    new RUN --store DIR --turns FILE [--instructions FILE] [--priors FILE --source-key KEY]
        [--hide-tool-prefix P]... [--hide-hook-prefix P]... [--layer L]... [--lag-minutes N]
        [--config PATH] [--seed N]
    judge RUN [--half H] [--model M] [--effort E] [--retry-failed]
    inject RUN --variant NAME --latency FILE [--mode worker|sync] [--model M] [--[no-]queries]
        [--[no-]pick] [--floor X] [--cap N] [--budget-tokens N] [--requery-every N]
        [--requery-max N] [--no-session-start] [--half H] [--retry-failed]
        [--judge-model M] [--judge-effort E]
    report RUN [--half H] [--judge-model M] [--judge-effort E]
    pilot-new RUN --turns FILE --split-seed N [--seed N] [--spans N] [--buckets N]
        [--projects DIR] [--store DIR] [--config PATH] [--models M...]
    pilot RUN [--judge-model M] [--judge-effort E]

`new` fixes what later passes read of the disk: each session's own scopes
and the scopes of every directory its transcript shows it working in
(touched.resolve), so replays and judging never run git.

Every command takes --runs DIR (default ~/.bog/eval/runs). Output names
runs, sessions by count and figures only, never transcript or memory text.
Exit status: 0 when everything ran; 1 when a turn or stage failed and the
run went on; 2 on a usage error; 3 when quota, auth, unavailable or a
timeout stopped the run (rerun to resume).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from bog import claude, config
from bog.context import ProjectScopes, detect
from bog.eval import exposure as x
from bog.eval import injectors as inj
from bog.eval import judge as j
from bog.eval import pilot as pl
from bog.eval import replay as r
from bog.eval import report as rep
from bog.eval.instructions import Loaded, instruction_files
from bog.eval.run import (
    DEFAULT_RUNS,
    HALF_ALL,
    JUDGE,
    PROMPTS,
    QUERIES,
    Manifest,
    Run,
    UsageError,
    check_layers,
    load_instructions,
    load_turns,
    name,
    write_private,
)
from bog.eval.store_adapter import DEFAULT_LAG, Adapter
from bog.eval.touched import resolve
from bog.prompts import bundled
from bog.store.files import LAYERS
from bog.store.store import Store
from bog.transcripts import PROJECTS_ROOT, effective_cwd, positive_int

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_ABORT = 0, 1, 2, 3
DEFAULT_SEED = 1
HALVES = (*r.HALVES, HALF_ALL)
SECONDS_PER_MINUTE = 60


def _store(run: Run) -> Store:
    return Store(Path(run.manifest.store))


def _judge(run: Run, adapter: Adapter, model: str, effort: str | None, retry_failed: bool = False) -> j.Judge:
    registry = run.path(PROMPTS)
    prompts = {stage: bundled(prompt, registry) for stage, prompt in j.PROMPT_NAMES.items()}
    return j.Judge(
        adapter,
        j.judge_results(run.path(JUDGE)),
        prompts,
        model=model,
        effort=effort,
        hidden=run.hidden(),
        instructions=run.instructions(),
        retry_failed=retry_failed,
    )


def _log(run: Run, session: r.Session, adapter: Adapter, priors: dict[str, list[x.Prior]]) -> x.ExposureLog:
    return x.build(session, run.hidden(), priors.get(session.session_id), adapter, run.manifest.source_key)


# --- new ------------------------------------------------------------------------------


def cmd_new(args: argparse.Namespace) -> int:
    store = Path(args.store)
    if not store.is_dir():
        raise UsageError(f"no store at {store}")
    if args.priors is not None and args.source_key is None:
        raise UsageError("--priors needs --source-key, the source key the prior ids are held under")
    turns = load_turns(Path(args.turns))
    if args.priors is not None:
        x.load_priors(Path(args.priors))
    settings = config.load(Path(args.config))
    pinned = load_instructions(Path(args.instructions)) if args.instructions else None
    instructions: dict[str, Loaded] = {}
    scopes: dict[str, list[str]] = {}
    touched: dict[str, dict[str, list[str]]] = {}
    skip = settings.extract.skip_tools
    projects = ProjectScopes(settings)
    strata: dict[str, set[str]] = {}
    for t in turns:
        strata.setdefault(t.session, set()).add(t.stratum)
        if t.session in scopes:
            continue
        session = r.load_session(t.path)
        if session.session_id != t.session:
            raise UsageError(f"{t.path} holds another session than {t.session}")
        cwd = session.cwds[0] if session.cwds else None
        scopes[t.session] = list(detect(effective_cwd(cwd), settings).scopes) if cwd else []
        touched[t.session] = resolve(session.entries, skip, projects)
        if pinned is None:
            instructions[t.session] = instruction_files(cwd, Path.home())
        elif t.session not in pinned:
            raise UsageError(f"{args.instructions} pins no instructions for session {t.session}")
    try:
        halves = r.split(strata, args.seed)
    except ValueError as e:
        raise UsageError(str(e)) from None
    manifest = Manifest(
        datetime.now(UTC).isoformat(),
        str(store.resolve()),
        args.source_key,
        None if args.priors is None else str(Path(args.priors).resolve()),
        check_layers(args.layer or list(LAYERS)),
        args.lag_minutes,
        args.hide_tool_prefix or [],
        args.hide_hook_prefix or [],
        args.seed,
        scopes,
        halves,
        turns,
        touched,
        list(skip),
    )
    Run.create(args.runs, args.run, manifest, pinned if pinned is not None else instructions)
    by_half = {h: sum(1 for v in halves.values() if v == h) for h in r.HALVES}
    print(
        f"run {args.run}: {len(turns)} turns in {len(scopes)} sessions; "
        + ", ".join(f"{h} {n}" for h, n in by_half.items())
    )
    return EXIT_OK


# --- judge ----------------------------------------------------------------------------


def cmd_judge(args: argparse.Namespace) -> int:
    run = Run.open(args.runs, args.run)
    priors = run.priors()
    counts = {j.OK: 0, j.FAILED: 0}
    with _store(run) as store:
        adapter = run.adapter(store)
        judge = _judge(run, adapter, args.model, args.effort, args.retry_failed)
        for session, turns in run.sessions(args.half):
            log = _log(run, session, adapter, priors)
            contexts = run.contexts(session)
            listed = j.session_pool(adapter, contexts, session, log)
            for _, turn in turns:
                candidates = j.pool(adapter, contexts, session, turn, log)
                for rec in judge.judge_turn(session, turn, candidates, listed):
                    counts[rec.status] += 1
    print(f"judge {args.run} ({args.half}): {counts[j.OK]} stages ok, {counts[j.FAILED]} failed")
    return EXIT_FAILED if counts[j.FAILED] else EXIT_OK


# --- inject ---------------------------------------------------------------------------


def _variant(args: argparse.Namespace, latency: str) -> inj.Variant:
    recall = config.Recall(
        mode=args.mode,
        queries=args.queries,
        pick=args.pick,
        requery_every=args.requery_every,
        requery_max=args.requery_max,
        cap=args.cap,
        budget_tokens=args.budget_tokens,
        floor=args.floor,
    )
    return inj.Variant(name(args.variant, "variant"), args.model, recall, not args.no_session_start, latency)


def _settings_key(settings: Mapping[str, object]) -> str:
    # Stored settings went through JSON, so tuples came back as lists; the
    # replay never reads subagents, and records from before its default held [].
    return json.dumps({k: v for k, v in settings.items() if k != "subagents"}, sort_keys=True)


def cmd_inject(args: argparse.Namespace) -> int:
    run = Run.open(args.runs, args.run)
    latency_file = Path(args.latency)
    variant = _variant(args, hashlib.sha256(latency_file.read_bytes()).hexdigest())
    results = inj.inject_results(run.inject_path(variant.name))
    recorded = {_settings_key(rec.settings) for rec in results.records.values()}
    if recorded and recorded != {_settings_key(variant.describe())}:
        raise UsageError(f"variant {variant.name} was run with other settings: name this one differently")
    latency = inj.Latency.load(latency_file)
    priors = run.priors()
    queries = inj.queries_results(run.path(QUERIES))
    ran = failed = graded = 0
    with _store(run) as store:
        adapter = run.adapter(store)
        judge = _judge(run, adapter, args.judge_model, args.judge_effort)
        for session, turns in run.sessions(args.half):
            log = _log(run, session, adapter, priors)
            replay = inj.Replay(
                adapter, run.contexts(session), session, log, variant, latency, queries, run.manifest.seed
            )
            for sampled, turn in turns:
                record = results.get((session.session_id, turn.index))
                if record is None or (args.retry_failed and record.status == inj.FAILED):
                    record = replay.turn(turn)
                    results.append(record)
                    ran += 1
                failed += record.status == inj.FAILED
                done = rep.judged(judge, sampled, session, turn, log)
                if done is not None:
                    graded += sum(rec.status == j.OK for rec in rep.grade_injected(judge, adapter, done, record))
    print(f"inject {args.run} {variant.name} ({args.half}): {ran} turns run, {failed} failed; {graded} grade calls ok")
    return EXIT_FAILED if failed else EXIT_OK


# --- report ---------------------------------------------------------------------------


def build_report(run: Run, half: str, model: str, effort: str | None) -> rep.Report:
    priors = run.priors()
    with _store(run) as store:
        adapter = run.adapter(store)
        judge = _judge(run, adapter, model, effort)
        judged: list[rep.Judged] = []
        subagents: list[tuple[int, int]] = []
        for session, turns in run.sessions(half):
            log = _log(run, session, adapter, priors)
            subagents.append(rep.subagent_calls(session))
            for sampled, turn in turns:
                found = rep.judged(judge, sampled, session, turn, log)
                if found is not None:
                    judged.append(found)
        variants: dict[str, rep.VariantStats] = {}
        settings: dict[str, dict[str, object]] = {}
        for variant in run.variants():
            results = inj.inject_results(run.inject_path(variant))
            variants[variant] = rep.variant_stats(adapter, judged, results.records)
            first = next(iter(results.records.values()), None)
            settings[variant] = {} if first is None else first.settings
    return rep.Report(
        half,
        len(run.turns(half)),
        len(judged),
        sum(len(t.pairs) for t in judged),
        rep.baseline(judged),
        variants,
        settings,
        subagents,
    )


def cmd_report(args: argparse.Namespace) -> int:
    run = Run.open(args.runs, args.run)
    path = run.path(f"report-{args.half}.md")
    write_private(path, build_report(run, args.half, args.judge_model, args.judge_effort).text())
    print(path)
    return EXIT_OK


# --- pilot ----------------------------------------------------------------------------


def cmd_pilot_new(args: argparse.Namespace) -> int:
    pilot = pl.create(
        args.runs,
        args.run,
        store=Path(args.store),
        projects=Path(args.projects),
        turns=Path(args.turns),
        config_path=Path(args.config),
        split_seed=args.split_seed,
        seed=args.seed,
        spans=args.spans,
        buckets=args.buckets,
        models=args.models,
        now=datetime.now(UTC),
    )
    m = pilot.manifest
    history = m.history[pl.TRANSCRIPTS]
    print(
        f"pilot {args.run}: {len(m.sample)} spans sampled from {m.eligible} eligible transcripts, "
        f"{m.excluded} of them in the report half and left out; the history holds {history.spans} spans"
    )
    return EXIT_OK


def cmd_pilot(args: argparse.Namespace) -> int:
    pilot = pl.Pilot.open(args.runs, args.run)
    ran = pl.extract_sample(pilot, partial(datetime.now, UTC))
    graded = pl.grade_sample(pilot, args.judge_model, args.judge_effort, datetime.now(UTC))
    report = pl.build_report(pilot, args.judge_model, args.judge_effort)
    path = pilot.path(pl.REPORT_FILE)
    write_private(path, report.text())
    failed = sum(f.failed for f in report.models.values())
    grade_failed = sum(f.grade_failed for f in report.models.values())
    print(
        f"pilot {args.run}: {ran} spans extracted and {graded} memories graded in this run; "
        f"in all, {failed} spans and {grade_failed} grades failed"
    )
    print(path)
    return EXIT_FAILED if failed or grade_failed else EXIT_OK


# --- the parser -----------------------------------------------------------------------


def _floor(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None


def _minutes(value: str) -> int:
    try:
        found = int(value)
    except ValueError:
        found = -1
    if found < 0:
        raise argparse.ArgumentTypeError("must be a whole number of minutes, at least 0")
    return found


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m bog.eval", description="Replay bog's recall on recorded sessions.")
    p.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help="where runs live")
    sub = p.add_subparsers(dest="command", required=True)

    new = sub.add_parser("new", help="make a run from sampled turns")
    new.add_argument("run")
    new.add_argument("--store", required=True, help="the bog store to replay against")
    new.add_argument("--turns", required=True, help="JSON Lines: session, path, turn, stratum, probability")
    new.add_argument("--instructions", help="pinned instruction files: {session: [{path, text}]}")
    new.add_argument("--priors", help="prior exposures, JSON Lines: session, time, id")
    new.add_argument("--source-key", help="the source key that holds the prior exposures' ids")
    new.add_argument("--hide-tool-prefix", action="append", help="another memory system's tool-name prefix")
    new.add_argument("--hide-hook-prefix", action="append", help="another memory system's SessionStart prefix")
    new.add_argument("--layer", action="append", choices=LAYERS, help="a layer to read (default: every layer)")
    lag = int(DEFAULT_LAG.total_seconds()) // SECONDS_PER_MINUTE
    new.add_argument("--lag-minutes", type=_minutes, default=lag, help=f"availability lag (default {lag})")
    new.add_argument("--config", default=str(config.default_path()), help="bog config, for scope detection")
    new.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the session split")
    new.set_defaults(func=cmd_new)

    def judge_options(cmd: argparse.ArgumentParser, prefix: str = "") -> None:
        cmd.add_argument(f"--{prefix}model", default=j.DEFAULT_MODEL, help="the judge's model")
        cmd.add_argument(f"--{prefix}effort", choices=j.EFFORTS, default=j.DEFAULT_EFFORT, help="the judge's effort")

    judge = sub.add_parser("judge", help="screen and grade the sampled turns")
    judge.add_argument("run")
    judge.add_argument("--half", choices=HALVES, default=HALF_ALL)
    judge.add_argument("--retry-failed", action="store_true")
    judge_options(judge)
    judge.set_defaults(func=cmd_judge)

    defaults = config.Recall()
    inject = sub.add_parser("inject", help="replay one recall variant and grade what it delivers")
    inject.add_argument("run")
    inject.add_argument("--variant", required=True, help="a name for these settings")
    inject.add_argument("--latency", required=True, help="model call times, JSON Lines: model, seconds")
    inject.add_argument("--mode", choices=config.RECALL_MODES, default=defaults.mode)
    inject.add_argument("--model", default=config.DEFAULT_RECALL_MODEL, help="recall's model")
    inject.add_argument("--queries", action=argparse.BooleanOptionalAction, default=defaults.queries)
    inject.add_argument("--pick", action=argparse.BooleanOptionalAction, default=defaults.pick)
    inject.add_argument("--floor", type=_floor, default=defaults.floor)
    inject.add_argument("--cap", type=positive_int, default=defaults.cap)
    inject.add_argument("--budget-tokens", type=positive_int, default=defaults.budget_tokens)
    # Off unless asked for, so replays stay comparable with runs made before re-query was the default.
    inject.add_argument("--requery-every", type=positive_int, default=None)
    inject.add_argument("--requery-max", type=positive_int, default=defaults.requery_max)
    inject.add_argument("--no-session-start", action="store_true", help="leave the SessionStart arm out")
    inject.add_argument("--half", choices=HALVES, default=r.TUNING)
    inject.add_argument("--retry-failed", action="store_true")
    judge_options(inject, "judge-")
    inject.set_defaults(func=cmd_inject)

    report = sub.add_parser("report", help="write the half's report into the run")
    report.add_argument("run")
    report.add_argument("--half", choices=HALVES, default=r.TUNING)
    judge_options(report, "judge-")
    report.set_defaults(func=cmd_report)

    pilot_new = sub.add_parser("pilot-new", help="sample transcript spans for the extraction pilot")
    pilot_new.add_argument("run")
    pilot_new.add_argument("--turns", required=True, help="full-1's turns file, whose report half is left out")
    pilot_new.add_argument("--split-seed", type=int, required=True, help="the seed full-1 is split with")
    pilot_new.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the sample")
    pilot_new.add_argument("--spans", type=positive_int, default=pl.DEFAULT_SPANS, help="spans to sample")
    pilot_new.add_argument("--buckets", type=positive_int, default=pl.DEFAULT_BUCKETS, help="time buckets")
    pilot_new.add_argument("--projects", default=str(PROJECTS_ROOT), help="Claude Code's transcripts")
    pilot_new.add_argument("--store", default=str(Path.home() / ".bog"), help="the live store, copied, never written")
    pilot_new.add_argument("--config", default=str(config.default_path()), help="bog config: span rules, filters")
    pilot_new.add_argument("--models", nargs="+", default=list(pl.DEFAULT_MODELS), help="extraction models")
    pilot_new.set_defaults(func=cmd_pilot_new)

    pilot = sub.add_parser("pilot", help="extract, grade and report the pilot's sample; a rerun resumes")
    pilot.add_argument("run")
    judge_options(pilot, "judge-")
    pilot.set_defaults(func=cmd_pilot)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.func(args))
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, ValueError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_USAGE
    except claude.Abort as e:
        print(f"stopped: {e.status}; rerun to resume", file=sys.stderr)
        return EXIT_ABORT


if __name__ == "__main__":
    sys.exit(main())
