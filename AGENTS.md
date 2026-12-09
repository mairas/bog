# bog

A local memory service for Claude Code. The design and its decisions are in the plan, [mairas/bog#1](https://github.com/mairas/bog/issues/1); each implementation unit is a sub-issue of it.

## Commands

```sh
./run sync        # uv sync --extra dev
./run test        # .venv/bin/python -m pytest
./run typecheck   # pyright, strict
./run lint        # ruff check and ruff format --check
./run check       # all three
```

Run the tests on the project's interpreter, as `./run test` does. `uv run pytest` in a venv without pytest falls back to a pytest on `PATH`, whose venv may import bog from another checkout.

## Layout

| Path | What it holds |
|---|---|
| `src/bog/transcripts.py` | Reading Claude Code transcripts: prompts, condensing, chunking, eligibility, keyword search, private files, the entries a rewind left active, system reminders, tool results and what a compaction preserves; a session's transcript by id, a transcript's opening lines, and bog's own calls and subagent runs, read from where the last read stopped |
| `src/bog/claude.py` | The one wrapper for background `claude -p` calls |
| `src/bog/mask.py` | The write-path filters: credential masking and never-store withholding |
| `src/bog/prompts/` | Frozen, versioned prompt files, and in `__init__.py` the registry that holds them to one text per version |
| `src/bog/config.py` | The `~/.bog/config.toml` schema |
| `src/bog/scopes.py` | The scope shapes, the NFC and casefolded forms scopes are held and matched in, and the check for a full repo or dir scope given as an argument |
| `src/bog/store/files.py` | Memory files: the frontmatter schema, reading and writing |
| `src/bog/store/index.py` | The derived SQLite and FTS5 index, reconciled from the files |
| `src/bog/store/store.py` | Writes under the store lock (ids, supersession, restore, rescope, retiring extracted memories to `retired/`) and reads, current or as of a time, a search optionally hiding given ids, many ids at once, a memory's whole chain, the memories captured from a session and how many each session has, retired memories, and the store's version; a caller that reconciled once can skip each read's own reconcile |
| `src/bog/context.py` | A session's context: the scopes its directory implies (repo or dir from git and the path, umbrellas from config, languages and tools from build files), and search reranked by scope match |
| `src/bog/recall.py` | The recall pipeline: optional queries call, scoped search, floor, optional pick call, cap, and what the session already holds |
| `src/bog/session_start.py` | What a session gets at its start: the repo's open checkpoints, scope-matched memories tier by tier, recent session summaries, within 9,000 characters |
| `src/bog/render.py` | Recalled memories as text: the preamble with the warning line, one line per memory, quoted bodies, blocks kept within a character limit |
| `src/bog/importer.py` | `bog import`: memories and their chains from a JSON Lines file, checked whole before anything is written |
| `src/bog/mcp_server.py` | `bog mcp`: the MCP server's model-free `search`, `get` and `save` |
| `src/bog/entry.py` | The `bog` command's entry point: dispatches `bog hook` before the CLI's imports |
| `src/bog/cli.py` | The `bog` command |
| `src/bog/entrypoints.py` | The worker marker and Claude Code's interactive entrypoints, light enough for a hook's first check |
| `src/bog/hooks.py` | `bog hook <event>`: SessionStart, UserPromptSubmit, PostToolBatch, Stop, PreCompact and SessionEnd; live capture's start of a detached `bog extract --live`, judged on the transcript's growth and age since the last one started |
| `src/bog/recall_worker.py` | The detached background recall worker a prompt starts |
| `src/bog/spawn.py` | Starting detached workers, and cancelling a session's older ones |
| `src/bog/summarize.py` | One session's summary: condensed, private blocks dropped, chunked, folded into the session's current summary, written as a `summary` memory |
| `src/bog/sweep.py` | The detached sweep SessionStart and Stop start: which sessions are due a summary, attempts, backoff and parking, its state in `state/sweep.json`, and the first run's time, the watermark start when `sweep.since` is unset, in `state/sweep-watermark.json`, written once and never rewritten; with `extract.live` on, the quiet interactive sessions' spans not yet extracted, oldest first |
| `src/bog/extract.py` | The extractor: a session's span after its watermark, ending at the turn boundary where it reaches `extract.span_chars`, filtered and condensed into citable entries, drafted into lessons, each reconciled against the store as of the span's end, then written; the draft calls read no store, so a history run makes them ahead of the reconciles; `bog extract` runs it on one session, span after span, and with `--live` as live capture does: only with `extract.live` on, unpaused and for a session a person ran, recording a failed span and pausing on an abort |
| `src/bog/history.py` | `bog extract-history`: every unit of the transcripts and the older sessions, in order of its span's end; drafts run ahead in a bounded pool while reconciles and writes go one unit at a time; watermarks, the older units' done file, aborts that pause, `--max-units` and the dry run's counts; `--rebuild`: every span again as a new generation, its plan fixing the sessions and each transcript's last entry at the start, dropping a planned transcript that is gone, its done file, reconciles that hide the generation being replaced, and retiring a session's earlier lessons once its last span is done |
| `src/bog/older.py` | The older-sessions file: JSON Lines checked whole, bad lines refused by number, sessions cut into spans of extractor items |
| `src/bog/provenance.py` | An extracted lesson's provenance from the entries it cites, and what a tool lesson may not do |
| `src/bog/ledger.py` | A session's ledger: the memory ids its context holds, from deliveries and the transcript |
| `src/bog/inbox.py` | A session's inbox: what workers found, claimed by an atomic rename |
| `src/bog/observe.py` | The read model behind `bog serve`: the interactive sessions with their counts, one session's feed of auto-recall, explicit recall, captures and subagent runs, a memory's view and a search, each with the version an ETag needs; keeps opening lines, parsed transcripts and the log per process, and reconciles the index at most every 2 s |
| `src/bog/serve.py` | `bog serve`: the read model as JSON routes and the page's assets from a fixed map, on 127.0.0.1 only; the Host allowlist, Fetch Metadata and Origin checks, the per-launch bearer token the page carries in its URL fragment, ETags from the read model's versions, and the browser opened through a private redirect file |
| `src/bog/web/` | The page `bog serve` serves: `index.html`, `app.js` and `app.css`, plain files with no build step. Data reaches the DOM only as text; the CSP allows no inline script or style. The script moves the token from the fragment to `localStorage` under the port, keeps the view (session, memory, search, subagent toggle) in the fragment, and polls the feed every 3 s and the list every 10 s with ETags, pausing while the tab is hidden |
| `src/bog/injection_log.py` | `log/injections.jsonl`: every block a hook injected, and every session start or prompt that injected nothing, with no ids |
| `src/bog/failures.py` | Outstanding failures, their log, and the pause after a run-stopping one |
| `src/bog/state.py` | bog's own state and log files beside the store: private, written atomically; the extractor's span rules, per-session claim, watermark and attempts, and the extracted layer's generation, the mark of a rebuild in progress, and the rebuild lock a rebuild's start and a live span's write take |
| `src/bog/eval/` | The recall replay harness, `python -m bog.eval` (`__main__.py`): a run's manifest and private files (`run.py`); recorded sessions as turns, steps and batches, rendering and the session split (`replay.py`); the store as of a turn's time, by layer, with an availability lag, and the judge's pool (`store_adapter.py`); what a session had in context, from bog ids and a prior-exposures file (`exposure.py`); the instruction files a session loaded (`instructions.py`); the two-stage judge (`judge.py`) and its resumable results (`results.py`); bog's recall arms replayed per variant (`injectors.py`); weighted ratios and the bootstrap (`stats.py`); the figures and the report (`report.py`). The extraction pilot, `pilot-new` and `pilot`: a time-stratified sample of transcript spans outside full-1's report half, extracted per model by the extractor's own path into scratch stores under the run that start as copies of the live store's memory files (the live store is never written), graded, and reported with the history run's extrapolation (`pilot.py`); the judge's five criteria for an extracted memory (`extract_grade.py`) |
| `plugin/` | The Claude Code plugin: its manifest, the hooks, the MCP server's config, the `bog-recall` and `transcript-reader` agents and the `session-recall` skill, which runs `bog transcripts` |
| `.claude-plugin/marketplace.json` | The directory marketplace that lists `plugin/`, so a clone installs the plugin |

## Rules that later changes keep

- **Every write passes through `mask.scrub`**, whatever its source: explicit saves, imports, summaries, extraction, failure-log details. Hosts, IP and email addresses, paths and URLs survive it; credentials do not, and text matching the user's `never_store` patterns becomes `[withheld]`. Scopes are refused rather than scrubbed: each is a plain `repo:[<owner>/]<name>`, `umbrella:<name>`, `lang:<name>`, `tool:<name>` or `everywhere`, whose names are Unicode letters and digits with `.`, `_` and `-`, which no URL or credential fits, or a `dir:~/<path>` under home with no control characters and no `.` or `..` segment. A scope that the mask would change is refused too. `never_store` applies only to `dir:` scopes, whose folder names may hold what it withholds: a `dir:` scope matching a pattern is refused. Scopes are held in NFC, so a decomposed name from a macOS path is the same scope as a composed one from a remote or the config. A change to the mask is pinned by the must-survive and must-redact corpus in `tests/test_mask.py`.
- **Every background model call goes through `claude.ask`.** It runs `claude -p` with no tools, MCP servers or settings sources, sets `BOG_WORKER=1` so bog's own hooks stay inert, and removes `ANTHROPIC_API_KEY`, which would override the subscription login. Quota, auth, unavailable and timeout raise `Abort`; the caller records nothing for that unit of work.
- **A prompt version names one text.** A prompt file starts with `version: <name>` and a blank line. Changing the text means a new version; `prompts.freeze` refuses the old version with a new text.
- **Interactive means entrypoint `cli` or `claude-desktop`.** A transcript with any other entrypoint, or none, is not a source.
- **Memory files are the truth; `index.sqlite` is a cache** that readers reconcile from the files. `bog reindex` rebuilds it, and so does opening an index whose `INDEX_VERSION` differs: raise it when the schema, or what a row derives from a file, changes. Deleting `index.sqlite` is safe only while no bog process runs, since one holding it open makes every other opener fail. A memory is immutable once written except for `superseded_by` and `invalidated_at`: an update names the memory it replaces by id and writes a new memory that supersedes the head of that memory's chain. A save without a target supersedes nothing; it starts a new chain. Memories have no keys; a file that still holds `key:`, a retired field, loads with the field dropped, and the store drops the line too when it next rewrites the file to mark it superseded. A memory listed in another's `supersedes` counts as superseded even when its own file was never marked. Writers hold the store's one `flock`; readers never take it.
- **Frontmatter is read with PyYAML's `BaseLoader` and coerced field by field**, never with `safe_load`, which turns `no`, `0123` and `1.10` into other values.
- **Scope ranks, it never excludes.** `context.search` multiplies each hit's bm25 score by the best match between the memory's scopes and the session's: exact repo or dir, in any letter case, over umbrella over language or tool over everywhere over none. A strong text match in another repo still comes back. `Store.search` itself knows nothing of scope, and the hits keep their bm25 rank. The relevance floor judges that unboosted rank, and `context.search` applies it before cutting to the limit, so weak hits in the session's own repo cannot push strong ones out. A memory's scope is fixed when it is written; `bog rescope` (`Store.rescope`) moves current memories from an old repo or dir scope to a new one by the ordinary update path, each copy keeping every field of its original except `written_at`, its `created` and `source` included (of its `contradicts`, only the ids the index still holds), so the copy wins the tie and replaces the original at every time it was valid. It refuses while a rebuild is in progress. There is no config mapping one scope to another.
- **The context reads git through its CLI and nothing else**: no network, no `insteadOf` rewriting. A repo is named by its main worktree's path as `dir:~/<path>` and, when one remote's URL fits a scope (the configured `remote`, else `origin`, else the first by name), also as `repo:owner/name`; a directory outside git is named by its own path. Paths are resolved through symlinks, and so is home, before one is made relative to the other. A path outside home, home itself, a directory that does not exist, a path holding `never_store` text, or anything that fits no scope gives no repo or dir scope rather than a scrubbed one, and so does a git that cannot run.
- **The store's directories are 0700 and its files 0600** whatever the caller's umask; the CLI also sets umask 077.
- **Transcripts are only read.**
- **bog names no other memory system.** No code, config, command, layer, fixture or doc depends on one; moving another system's memories into bog is a converter outside this repository that writes a file for `bog import`.
- **The import is a one-time cutover.** `bog import` runs once into a store with no memories, and refuses a store holding any memory or an unreadable memory file before it reads its file, dry run included; there is no `--since` and no reconciling afterwards. Every line is checked, the store's write checks included, before anything is written, and a bad line is refused by its number. A record supersedes only an earlier record that nothing else supersedes, that has no `ended`, and that is created no later than it, so the store never turns a supersession into a lost race. Records are written in `created` order, writes before ends at one time and file order within a time; the summary line is derived from the body after masking, so the cut cannot leave half a credential. Imported memories have `source.type` `imported`.
- **A session summary names its session in `source.session`** and the entry it ends at in `source.through`. A later summary of the session is found through `source.session`, current or superseded, since a revision through `bog update` drops it, and supersedes the head of that summary's chain, resuming after the newest of the session's summaries the head descends from; a head whose kind is no longer `summary` is left alone and the session starts a new chain. Summaries have no other link to their session. The sweep's state holds only what it handled and its failures, never model output, so losing it costs at most a model call per session.
- **The extractor never reads what memory systems wrote into a session, and names none.** Its input leaves out attachments (every hook's injected context), system reminders in prompts and tool results, meta entries, compaction summaries and copies of preserved entries, the calls and results of bog's own tools (its MCP tools, a Bash command whose first word after any variable assignments is `bog` or a path ending in `/bog`, and an Agent or Task call to a `bog:` plugin agent) and of tools matching `extract.skip_tools`, and any prompt, reply or result carrying a `bog:<id>`. Entries a rewind abandoned are not read. The memories a span names by id are shown to the draft call as already held.
- **Extraction overwrites nothing a person or another layer wrote.** A lesson's provenance comes from the entries it cites, never from the model: the least trusted decides, `tool` if any is a tool result, else `session` if any is the main agent's text, else `user`; a lesson citing nothing, or an entry outside its span, is dropped. Each lesson is reconciled against the store's hits and the lessons already planned for its span, so a span does not write the same lesson twice; the reply may name only those candidates. Extraction supersedes only an `extracted` memory created before the lesson, checked again at its chain's head when writing; against any other memory it records `contradicts` and leaves it current. A `tool` lesson has no `everywhere` scope and does not replace a lesson planned for its span that rests on no tool output, since a replaced planned lesson is never written. Every model call for a span runs before its first write, so an abort writes nothing; each memory records `source.session` and `source.span_end`, and an entry that ends a span the store holds counts as extracted under any session.
- **A rebuild replaces only the extracted layer.** `Store.retire` refuses any other layer. A retired memory's file moves unchanged from `memories/<kind>/` to `retired/<kind>/`, which no search, listing or reindex reads (`head` only checks there for a missing successor); its id is never given again, and a memory naming it keeps the reference. Only the earlier lessons the rebuild has replaced are retired: those of a session re-extracted to its last span, and, of a transcript dropped from it, those from spans ending no later than the last unit it finished there; the new generation's lessons are never retired, and lessons of a session the rebuild does not re-extract keep their generation. Nothing but the rebuild writes its generation: `bog extract` refuses while one is in progress, and neither the hooks nor the sweep start or run extraction then.
- **Live capture runs unless `extract.live` is off, and never blocks a session.** A hook only starts a detached `bog extract --live` and returns; the model calls run there. Stop and the main agent's PostToolBatch start one with `--due` once the transcript has grown by `extract.span_chars` bytes since the last start, or the growth first seen since then is `extract.span_minutes` old; PreCompact and SessionEnd start one without it, for every span left. No hook starts one while the session's claim is held, during a rebuild, while background work is paused, or under a `CLAUDE_CODE_ENTRYPOINT` no person runs; the extractor itself leaves a transcript whose entrypoint is not interactive. The claim keeps one extraction per session at a time.
- **Token budgets become characters at 2.5 a token** (`transcripts.CHARS_PER_TOKEN`).
- **Every block of memories bog writes into a session goes through `render`**, which opens it with the frame and the warning line, once, and keeps stored text from starting a line of its own: summaries are folded onto the memory's line, bodies indented below it.
- **A hook never fails a session and stays fast.** An error becomes a failure in `bog failures` and the hook exits 0 with no output. A hook exits before importing bog in a worker or an SDK run (entrypoint `sdk-*`); every other entrypoint, or none, gets injection. `hooks.py` imports what a path needs inside that path, so a tool batch with nothing to deliver costs little more than starting Python. Nothing on PostToolBatch's no-work path opens the store or reads a memory file, and a Stop with no sweep or extraction due reads the sweep stamp, the turn file and the session's capture record and nothing else, not even the config: the prompt hook keeps live capture's switch and span rules in the turn file.
- **Every hook-written block skips what the session holds** (its ledger), keeps to the cap per injection and the turn's budget, and is appended to the injection log. A subagent gets recall only when its `agent_type` is on `recall.subagents` (`general-purpose` by default) in worker mode: its first PostToolBatch starts one worker on its task message, and later batches deliver from its own state under `state/sessions/<session>/agents/<agent_id>/`, with its own ledger, inbox, cap and budget; it never claims the parent's items, nor the parent its. Every other PostToolBatch with an `agent_id` gets nothing and reads neither the config nor the store. Fork and workflow subagents are unsupported.
- **The plugin's version is the package's.** Raise `plugin/.claude-plugin/plugin.json`'s version and the plugin's entry in `.claude-plugin/marketplace.json` with `pyproject.toml`'s; tests hold them equal. Any change under `plugin/` raises the version: Claude Code refreshes an installed plugin's copy only when its version changes.
- **The MCP server takes the session's directory from `CLAUDE_PROJECT_DIR`**, which Claude Code sets for every MCP server it starts; its working directory is only the fallback, since Claude Code starts servers outside the project in some modes.

## Code

- Python 3.11 and later, stdlib first. Runtime dependencies are limited to PyYAML and the `mcp` SDK; any other needs a licence check first.
- pyright in strict mode, no `Any`: JSON is typed `object` and narrowed with `isinstance` or a `cast` after a check.
- Comments say why the code is the way it is, never what changed.

## Tests

- Test-first for new behaviour. A ported module's existing checks are ported before its behaviour changes.
- `tests/conftest.py` provides:
  - `work`: a throwaway directory under `/tmp`. Not `$TMPDIR`: inside a Claude Code session that is a scratchpad path, which the transcript rules exclude.
  - `now`: the fixed clock. Code that judges time takes the time as an argument.
  - `claude_stub`: a stub `claude` on a `PATH` that holds nothing else of the user's. It records argv, cwd, the worker marker, whether an API key reached it, stdin, the system prompt and file modes, and replies from queued specs. No test runs the real `claude`.
- No test reads `~/.claude` or `~/.bog`; tests that need a home set `HOME` to a directory under `work`.
- `tests/eval/builder.py` writes synthetic Claude Code transcripts for the harness's tests. Harness tests pass `--runs`, `--config` and `--instructions` explicitly, so no default under home is read.
- `tests/serve_data.py` builds a synthetic root and projects directory that reach every state of `bog serve`'s page; see Rendering the UI.

## Rendering the UI

`bog serve`'s page renders from synthetic data; never point it at `~/.bog` for a review.

```sh
./run sync
.venv/bin/python -m tests.serve_data /tmp/bog-ui      # a new directory; prints the serve command
.venv/bin/bog --root /tmp/bog-ui/bog serve --no-browser --port 0 --projects /tmp/bog-ui/projects
```

The server prints `http://127.0.0.1:<port>/#token=<token>`; open that link. `--port 0` picks a free port, the default is 26400. The data's times are relative to the build, so the running session shows Live, "waiting for result" and a running subagent for five minutes after it; build into a new directory to get them back. The fragment holds the view: `#session=<id>`, `&memory=<id>`, `&q=<query>`, `&subs=1`. The sessions, from `tests/serve_data.py`:

| State | How to reach it |
|---|---|
| Session list, populated | Any load: 67 sessions, the newest 50 shown |
| Session list, Show older | The button below the 50th row |
| Session list, filtering / filtered to nothing | Type in "Filter sessions"; `windlass pump` matches nothing |
| Session list, empty | Serve an empty projects directory and a root that does not exist |
| Session list, loading / error; feed loading; panel loading; search loading / error | No data reaches these: hold or fail the request in the browser (Playwright `page.route` on `/api/sessions?*`, `/api/sessions/<id>`, `/api/memories/*` or `/api/search*`) |
| Feed, no selection | No `session` in the fragment |
| Feed, populated and following | `#session=7f3c2a91-4b1d-4e0a-9c55-0d2f6a8b1c01` (harbor-api): auto at session start, at prompt and after tools; explicit search, get and transcripts; saved and extracted captures; a `bog-recall` run with nested recalls, a `general-purpose` run given an auto-recall between its own calls (the header counts it "in subagents"), a missing and a retired memory, a superseded one, a waiting search and a running subagent |
| Feed, "N new recalls" | In that session scroll up, then append a line with ids for it to `<root>/log/injections.jsonl` |
| Feed, subagents with no recall shown | Add `&subs=1`; `#session=c0d1e5b4-2a6f-4b8c-9d1e-3f5a7b9c0d04&subs=1` (signal-dash) has 320 runs |
| Feed, empty; row "nothing delivered" | `#session=3b9e0c77-8a2f-4c61-b0d4-5e7f9a1b2c02` (chart-tiles) |
| Row "bog not active" | pcb-notes, `6d2e9a10-1c3b-4f5e-8a7d-9b0c2d4e6f03` |
| Feed, captured summary | `#session=19ab44fe-5c7d-4e9f-a1b3-c5d7e9f1a305` (notes) |
| Feed, partial (transcript gone) | `#session=0a0b0c0d-1e2f-4a3b-8c4d-5e6f7a8b9c07`, with a subagent delivery whose run is not found, labelled `· subagent general-purpose` |
| Feed, error | `#session=0bad1d00` |
| Feed, Disconnected | Stop the server while a session is open; start it again to resume (with a new token, so the page then shows the token banner) |
| Memory panel, populated / retired / error | `&memory=6` (supersedes 5, auto-recalled twice), `&memory=3` (delivered to a subagent; its link highlights the entry inside the run), `&memory=4` (retired), `&memory=99999` |
| Search, populated / no results / empty query | `&q=tide`, `&q=windlasspump`, `&q=` |
| Token page | Open `http://127.0.0.1:<port>/` in a fresh browser profile, or after restarting the server |

## Public repository

This repository is public. No host names, IP addresses, internal URLs, ports of real infrastructure, account names, client names or real transcript content go into any file, fixture, test or commit message. Fixtures are synthetic: `my-boat.local`, `db.example`, `192.0.2.x`, `198.51.100.x`, `203.0.113.x`, `2001:db8::`. Token-shaped fixture values are joined from parts in the source, so secret scanning does not take them for leaked credentials. Runs on real transcripts write under `~/.bog/`, never into the repository.
