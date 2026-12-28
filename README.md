# bog

A local memory service for Claude Code. Memories are markdown files with a derived SQLite index, recalled into sessions at startup, at the prompt and at tool boundaries, and extracted in the background from session transcripts. Everything stays on the one machine: no service runs besides the background `claude` calls, and there is no embedding model.

The design is in [mairas/bog#1](https://github.com/mairas/bog/issues/1).

## Status

Under construction. The shared core exists: transcript reading, the background model-call wrapper, credential masking and never-store filtering, frozen prompts and the configuration schema. So does the store, with a `bog` command that saves, supersedes, restores and searches memories, current or as of a time (`bog --help`), and a session context that turns a working directory into scopes and ranks search results by them. `bog import` imports memories with their history from a file, once, into an empty store. The recall pipeline, an MCP server (`bog mcp`, with `search`, `get` and `save`), the plugin's `bog-recall` agent and its hooks exist too: a session gets its memories at startup and recall in the background at each prompt. A background sweep writes a summary of each quiet interactive session. The plugin's `session-recall` skill answers a question about an earlier session from its transcript, found through those summaries or `bog transcripts search`, condensed by `bog transcripts condense` and read by its `transcript-reader` agent. Lessons are extracted from transcripts: over history with `bog extract-history`, and live as sessions go on.

## Installing

bog has two parts, installed from one clone: the `bog` command and the Claude Code plugin. Install both from the same checkout, so that their versions match.

```sh
git clone https://github.com/mairas/bog ~/src/bog
uv tool install ~/src/bog
bog --help                  # bog must be on PATH
```

The plugin runs `bog` from `PATH`: its hooks run `bog hook <event>`, its MCP server `bog mcp` and its `session-recall` skill `bog transcripts`. If `bog --help` is not found, run `uv tool update-shell` and open a new shell.

The clone is also a plugin marketplace, named `bog`, that lists the `plugin/` directory. Add it and install the plugin from Claude Code:

```text
/plugin marketplace add ~/src/bog
/plugin install bog@bog
```

or with the same two keys in `~/.claude/settings.json`, where the path must be absolute:

```json
{
  "extraKnownMarketplaces": { "bog": { "source": { "source": "directory", "path": "<the clone's absolute path>" } } },
  "enabledPlugins": { "bog@bog": true }
}
```

Restart Claude Code after either. At each session start the plugin's version is checked against the command's; a mismatch is recorded as a failure, shown at the start of that session and listed by `bog failures`. [docs/operations.md](docs/operations.md) covers upgrading, the data directory, backups and uninstalling.

## Recall in a session

- **At session start** the session gets its repo's open checkpoints, the memories that match its scopes and its repo's recent session summaries, within 9,000 characters.
- **At each prompt**, in the default worker mode, a background worker runs the recall pipeline, model calls included, without delaying the prompt. What it finds is injected at the main agent's next tool boundary, or at the next prompt if the turn has ended. The worker ranks the memories of every repository the session has worked in so far as high as its own repo's: a directory its entries were in, the directory of a file it edited, the target of a `cd` in its shell commands, and the target of a `git -C` that changes the repository, such as a commit, a checkout of a branch or `worktree add`. A shell command counts once it has run, even if it failed, so failing tests in a repository count; one you refused, or a hook or the permission check denied, does not, nor does one still waiting for its result. Reading a file elsewhere does not count, nor does a denied or failed edit, nor a `git -C` that only reads, such as `log`, `show`, `diff`, `status`, `worktree list`, `stash list` or `tag -l`. In sync mode the prompt hook searches the store itself, without a model, and injects before the model sees the prompt, ranking by the session's own directory only.
- **In a subagent**, only when its type is on `recall.subagents`, which holds `general-purpose` by default; `subagents = []` turns it off. Such a subagent gets one recall per run, searched from its task message, ranked by the repositories its own run has worked in, and injected at a later tool boundary, within its own cap and budget. It skips only what it has been shown itself, not what the parent holds. A result that arrives after the subagent has ended is dropped. Sync mode gives subagents nothing, and fork and workflow subagents are unsupported. A `general-purpose` subagent on the list gets recall whatever its task, so a review meant to start from a fresh context should run as `mairas-workflow:independent-reviewer`, which stays off the list.
- A memory the session already holds is not injected again: what bog delivered, and every `bog:<id>` in the session's transcript since its last compaction or `/clear`.
- Every injection is logged to `~/.bog/log/injections.jsonl`, and so is a session start or prompt that injected nothing, with no ids.

Hooks do nothing in bog's own background calls (`BOG_WORKER=1`) or under an Agent SDK `CLAUDE_CODE_ENTRYPOINT` (`sdk-*`); every other entrypoint gets them.

## Watching recall

```sh
bog serve
```

opens a read-only page on `127.0.0.1` that lists every interactive session, most recently active first, and shows one session's feed: what auto-recall injected at session start, at each prompt and after tool batches; what the session and its subagents asked for with `search`, `get` and `bog transcripts`, and the saves that failed, each failed call with why, in one line; and the memories captured from it, saved, extracted or summarized. Every subagent run is listed, with the auto-recall it was given and "no recall" when it made and got none. A memory's id opens its body, scopes, provenance, chain and the sessions auto-recall delivered it to; the search box searches current memories. An orange dot marks a session working now, or open in Claude Code and active in the last 5 minutes, and an orange ring one still open but idle longer, read from the files Claude Code keeps for its running instances in `~/.claude/sessions`. A session closed in Claude Code has no marker. When no running instance can be read there, the dot marks any session active in the last 5 minutes. The feed follows a running session.

The link it prints carries a key that changes at each start; a tab left open shows a page asking for the new link. `--port` picks the port (default 26400, `0` for any free one), `--no-browser` only prints the link, `--projects` reads transcripts from another directory than `~/.claude/projects`, and `--sessions` the running instances from another than `~/.claude/sessions`. It writes nothing but the index cache every reader refreshes.

## Session summaries

A sweep writes one `summary` memory per quiet interactive session: one whose transcript has had no entry for 30 minutes. The session start and Stop hooks start it in the background, at most once per 15 minutes. A summary names its session in `source.session`, is scoped to the session's repo and dated to the session's last entry. A session that goes on and falls quiet again gets a new summary, folding in the new turns, that supersedes the earlier one, so a search as of a time between them finds the earlier. Sessions with fewer than three prompts get none, and `<private>...</private>` text never reaches the model.

Only sessions whose last message is no earlier than `sweep.since` are swept; unset, that is the time of the sweep's first run, kept in `~/.bog/state/sweep-watermark.json` apart from the sweep's state so that clearing the state does not move it. After importing summaries from another system, set it to the import's time so that those sessions are not summarized again. A session the model keeps failing on is retried with growing delays and parked after five attempts, until its transcript grows; `bog status` lists parked sessions. Each sweep logs the sessions it handled to `~/.bog/log/sweep.jsonl`.

## Failures

A failed background job is shown once per session, at its start, while it is outstanding. It stays outstanding until the same job succeeds or `bog failures clear` dismisses it; `bog failures` lists them. A quota, auth or availability failure pauses the background workers until the reset time the error names, else for an hour; injection at session start goes on.

## Retention

Once a day the sweep prunes what bog keeps for each session and trims its logs. A session's state under `~/.bog/state/sessions/` (its ledger, its latest prompt, scopes, recall not yet delivered, subagent runs) is removed 24 hours after its last activity once no running Claude Code instance has it open, read from `~/.claude/sessions` beside the transcripts; an instance of any kind counts, an IDE extension's or the SDK's included. Only its extraction watermark stays, so that resuming the session, or `bog extract-history`, does not send spans already extracted to the model again; a resumed session rebuilds the rest from its transcript. When the running instances cannot be checked, nothing is pruned that day: `~/.claude/sessions` exists but cannot be read, it holds an instance file bog does not recognise, or the process table cannot be read. So a change to Claude Code's instance-file format stops pruning until bog is updated, rather than pruning open sessions. It is recorded as a failure: `bog failures`, and the session-start notice while it is the latest failure, say that bog cannot tell which sessions are open, so pruning has stopped, and why. It stays outstanding until a later day's pass completes. Without a `~/.claude/sessions` directory, no session counts as open. Lines in `~/.bog/log/injections.jsonl`, `sweep.jsonl` and `failures.jsonl` are kept for a year, so `bog serve` shows auto-recall for as long as Claude Code keeps a session's transcript; `worker.log`, `extract.log` and `sweep.log` are each cut to their last 1 MB.

## Configuration

bog reads `~/.bog/config.toml`. Every key is optional; [`src/bog/config.py`](src/bog/config.py) documents the schema and its defaults.

```toml
# Text matching these regular expressions is never stored: it becomes [withheld].
# Scopes hold only plain names, such as repo:[<owner>/]<name>, and are exempt,
# except a path under home, dir:~/<path>: one that matches is refused.
# Single quotes keep a pattern's backslashes as written.
never_store = ['(?i)acme corp']

# A repo is named by its main worktree's path under home as dir:~/<path>, and
# by its remote as repo:owner/name when it has one; with several remotes, this
# one. A directory outside git is named by its own path.
remote = "origin"

[models]
summary = "haiku"
recall = "haiku"
extract = "haiku"

# Scopes rank recall, they never exclude: a memory scoped to the session's repo
# comes before one scoped to its umbrella, language or tool, or to everywhere.
[umbrellas.acme]
paths = ["~/work/acme"]
owners = ["acme-corp"]

# Background recall. The search and budget defaults come from the evaluation harness's replay of recorded sessions.
[recall]
mode = "worker"        # worker: a background worker per prompt; sync: model-free, in the prompt hook
queries = true         # the worker's queries call
pick = true            # the worker's pick call
requery_every = 3      # recall again every N tool batches in a turn, the default; 0: never
requery_max = 2        # at most this many re-queries per turn
cap = 5                # memories per injection
budget_tokens = 500    # injected tokens per turn
floor = -1.5           # relevance floor on the bm25 score; unset (the default): none
subagents = ["general-purpose"]  # agent types that also get recall, once per run, in worker mode;
                                # the default; [] turns it off

# Session summaries.
[sweep]
since = 2026-03-01T09:00:00Z   # sessions whose last message is earlier are left alone;
                               # unset (the default): the sweep's first run
quiet_minutes = 30             # a session this long without an entry is summarized
every_minutes = 15             # at most one sweep started per this long
cap = 20                       # sessions summarized, and with live capture extracted, per sweep

# Extracting lessons from transcripts.
[extract]
skip_tools = ["mcp__notes__*"]  # these tools' calls and results are never read
quiet_minutes = 30              # a span is due once its session is this quiet,
span_chars = 200000             # or its text is this long,
span_minutes = 240              # or its first entry is this old
live = true                     # live capture, the default; false: only `bog extract`
                                # and `bog extract-history` extract

# What the sweep prunes, once a day.
[retention]
session_hours = 24              # a closed session's state, all but its extraction
                                # watermark, this long after its last activity
log_days = 365                  # JSON log lines older than this
```

## Renamed and moved projects

A memory's scope is fixed when it is written. Once a repo is renamed, a folder moves or a folder gains a remote, sessions there find a new scope, and the memories under the old one no longer rank as the session's own. `bog rescope` moves them to the new scope, once:

```sh
bog rescope dir:~/work/widget repo:acme-corp/widget --dry-run
bog rescope dir:~/work/widget repo:acme-corp/widget
```

Both are full scopes, `repo:[<owner>/]<name>` or `dir:~/<path>`; the old one matches in any letter case. Each current memory holding the old scope is superseded by a copy holding the new one in its place, or only the new one where it already held both, with every other field kept, its `created` time included, so a search as of any earlier time finds the copy too; only a contradicted memory that a rebuild has since retired is dropped from the copy's list. The original stays on disk as a superseded memory; memories already superseded keep their old scope. The command prints how many memories it rewrote, by kind; `--dry-run` prints the same counts and writes nothing. A second run finds nothing to rewrite. It refuses while a rebuild of the extracted layer is in progress.

## Importing memories

`bog import` brings memories with their history from another system into bog. A converter for that system, kept outside bog, writes them as a JSON Lines file: one JSON object per line, a record, with these fields.

| Field | Required | What it holds |
|---|---|---|
| `kind` | yes | `learning`, `decision`, `preference`, `checkpoint`, `summary` or `note` |
| `title` | yes | the title |
| `created` | yes | ISO 8601 with a timezone: the memory is valid from then |
| `body` | no | the text; the summary line is derived from its first line with words |
| `scope` | no | a list of scopes, each `repo:[<owner>/]<name>`, `dir:~/<path>`, `umbrella:<name>`, `lang:<name>`, `tool:<name>` or `everywhere` |
| `tags` | no | a list of strings |
| `status` | for a checkpoint | `open` or `done` |
| `ended` | no | ISO 8601 with a timezone: the memory stops being valid then, with no successor |
| `source` | no | an object of strings or lists of strings, kept in the memory's `source`; its `type` is `imported` |
| `ref` | no | a name for the record, unique in the file |
| `supersedes` | no | the `ref` of an earlier record, which this one replaces from its `created` |

```json
{"kind": "learning", "title": "Exporter port", "body": "Scrape on port 9100.", "scope": ["repo:acme-corp/widget"], "created": "2026-01-05T10:00:00Z", "ref": "port-1"}
{"kind": "learning", "title": "Exporter port", "body": "Scrape on port 9101.", "scope": ["repo:acme-corp/widget"], "created": "2026-02-01T09:30:00Z", "supersedes": "port-1"}
```

The import is a one-time cutover: run it once, after the other system has stopped being written, into a store with no memories. It refuses a store that holds any, or a memory file it cannot read. To retry an interrupted import, delete the store's memories and run it again.

```sh
bog import memories.jsonl --dry-run
bog import memories.jsonl --id-floor 10000
```

Every line is checked before anything is written, against the same rules as any other write, and a line that fails is refused by its number. A record supersedes one that nothing else supersedes and that has no `ended`, and is created no earlier than it. Records are written in time order, so the history reads as the file states it at any time. Every field is masked and `never_store` text withheld as in any other write. `--id-floor N` starts the new memories' ids at `N`, above the other system's own, so the two never collide. A dry run prints the counts the real run prints, by kind and by scope, and writes nothing.

## Extracting lessons from history

`bog extract-history` drafts lessons from every interactive transcript under `~/.claude/projects` and from an optional file of older sessions, and writes them into the store as `extracted` memories, each dated to the last entry of the span it came from.

```sh
bog extract-history --dry-run
bog extract-history --older older-sessions.jsonl --max-units 200
```

- **Units.** A unit is one span: a transcript's spans are those the background extractor would read from the finished session, after its watermark; an older session's are its entries cut at `extract.span_chars`. Units run oldest last entry first across both sources, so each lesson is checked against the store as it stood at its span's end.
- **Scopes.** A lesson keeps a `repo:` or `dir:` scope the draft proposes only when it is the session's own, or that of a repository the span's tool calls worked in, counted as for recall above; an edit or command whose call ends one span and whose result begins the next counts in the later span. A lesson left with no usable scope takes the session's, or, for a session started outside any repository, those of the repositories its span worked in. Live capture scopes lessons the same way.
- **Which sessions.** A transcript counts unless its entrypoint is `sdk-*` or `mcp`, or it has none; those are excluded and counted by reason. An older session whose id has a transcript is left to the transcript.
- **Resuming.** Each transcript unit moves its session's watermark, a span with no lessons included, so live extraction later starts where the run stopped. Finished older units are listed in `~/.bog/state/extract-history-older.jsonl`. A rerun skips what is done and writes nothing twice.
- **Stopping.** A quota, auth or availability failure stops the run, pauses background work as any other job's does and names the last unit completed; a run refuses to start while background work is paused. A unit that fails is reported, and its session's later units wait for the next run. `--max-units N` stops after N units.
- **Speed.** Draft calls for the next spans run ahead, `--workers` at once (default 4); checking each lesson against the store and writing it happen one unit at a time, in order.
- **Dry run.** `--dry-run` makes no model call and writes nothing. It prints, per source, the units pending and done, the sessions, the first and last unit's time and the characters to draft, the excluded sessions by reason, and the prompts in transcripts that the span reader does not read, such as those an older transcript's subagent entries cut off.

### Rebuilding the extracted layer

`bog extract-history --rebuild` re-extracts the whole layer, for example after a better prompt or model, as a new generation that replaces the one before:

```sh
bog extract-history --rebuild --older older-sessions.jsonl --dry-run
bog extract-history --rebuild --older older-sessions.jsonl
```

- **What is re-extracted.** Every span of every transcript, read from the session's start whatever its watermark, and every span of the older sessions, in the same order as a first run. The rebuild fixes its sessions when it starts, each transcript through its last entry then, in `~/.bog/state/extract-rebuild-plan.json`: turns added later are left to the next plain run and live extraction. A transcript that is deleted or no longer read partway through is dropped from the rebuild: the run names it and keeps what the rebuild redid. Its new lessons stay; its earlier lessons from the part already redone are retired, and those from the rest stay current. Each lesson is checked against every memory but the earlier generations' lessons of the sessions being re-extracted.
- **What is replaced.** Once a session's last span is done, its earlier lessons, current or superseded, move unchanged to `~/.bog/retired/<kind>/`. A retired memory leaves search, recall, listings and `bog status`, and `bog reindex` does not read it. Its id is never given again.
- **What is kept.** Lessons of a session the rebuild does not re-extract, because Claude Code deleted its transcript or it is not in the older-sessions file, keep their generation and stay current. Explicit, imported and summary memories are never moved or changed.
- **Rescoped lessons.** A rebuild writes a session whose directory is gone under its recorded `dir:~/<path>` again, and a session from the older-sessions file under the scopes that file records, and retires the generation before it, rescoped copies included. Run each `bog rescope` again once the rebuild is finished, or correct the scopes in the older-sessions file before it.
- **Resuming.** The rebuild stays in progress until every span is done: any later `bog extract-history` run, with `--rebuild` or without, continues it at the same generation. A rebuild started with `--older` needs an older-sessions file holding the same sessions to go on, and refuses without one. `bog extract` and `bog rescope` refuse while a rebuild is in progress. Finished spans are listed in `~/.bog/state/extract-rebuild-done.jsonl`. Stopping, `--max-units` and `--workers` work as in a first run; a span that fails, from either source, is reported and its session waits for the next run. Watermarks only move forward.
- **Reports.** A run prints how many memories it retired and how many lessons it keeps because their source is gone, and the generation once it is finished. `--rebuild --dry-run` changes nothing and prints the spans and the same two counts as they would be.

### Moved directories

A transcript's scope is its directory's. When the recorded directory no longer exists, the session is scoped to that path under home, `dir:~/<path>`. After the run, `bog rescope` moves its lessons to where the project is now:

```sh
bog rescope dir:~/old/place repo:owner/name
```

bog keeps no record of a rescope, and a rebuild writes these sessions under the old path again: keep the pairs you rescoped, to run them again after a rebuild.

### The older-sessions file

Sessions older than Claude Code's transcripts come from a JSON Lines file that a converter outside bog writes: one session per line, holding only sessions a person ran.

| Field | What it holds |
|---|---|
| `session` | the session's id: letters, digits, `-` and `_`, once in the file |
| `scope` | a list of scopes, as an import record's |
| `entries` | a list of entries, each with `id` (unique in the session), `at` (ISO 8601 with a timezone), `role` (`user`, `assistant` or `tool`), `text`, and for a tool entry only, `tool`, the tool's name |

```json
{"session": "older-0001", "scope": ["repo:acme-corp/widget"], "entries": [{"id": "e1", "at": "2025-11-04T10:00:00Z", "role": "user", "text": "The exporter must scrape on port 9101"}]}
```

The whole file is checked before any model call, and a bad line is refused by its number. Entries are read as a transcript's are: a tool entry's text is cut short, and an entry naming a memory by `bog:<id>` is dropped.

## Live capture

Sessions are extracted as they go on, unless `live = false` under `[extract]` turns it off. The sweep extracts only sessions whose last message is no earlier than its watermark start; history before that is `bog extract-history`'s. Where there is history, run that first: each reconcile searches the store as of its span's end, so a history run after live capture cannot see the newer live lessons and may write one they already hold. On a fresh install, or an upgrade from a config with no `live` line, set `live = false` under `[extract]` until `bog extract-history` has finished, then remove the line.

- **During a session.** The Stop hook, and the main agent's tool batches, start a background `bog extract --live --due` for the session once its transcript has grown by `extract.span_chars` since the last one started, or that growth is `extract.span_minutes` old. It extracts the spans the span rules call due, never splitting a turn. Before a compaction and when the session ends, one starts for every span left. The hooks never wait for it.
- **Afterwards.** The sweep extracts the quiet interactive sessions' spans not yet extracted, oldest first, at most `sweep.cap` sessions per run.
- **One at a time.** A session is extracted by one process at a time; a hook starts none while one runs, and the spans it leaves are picked up next time.
- **When nothing runs.** Nothing is extracted during a rebuild of the extracted layer, while background work is paused, or from a session no person ran.
- **Failures.** A span that fails is shown at the next session start and stays outstanding until the session's next span succeeds; a quota, auth or availability failure pauses background work. Extractors log their errors to `~/.bog/log/extract.log`.

## Development

```sh
./run sync        # create the venv with the dev extra
./run test
./run typecheck
./run lint
```

`./run help` lists every command. [AGENTS.md](AGENTS.md) has the conventions.

## Licence

MIT, see [LICENSE](LICENSE).
