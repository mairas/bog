# Running bog

For someone running bog on one machine. The examples assume the clone is at `~/src/bog`; any directory works.

## Installing

bog is two parts installed from one clone: the `bog` command and the Claude Code plugin. The plugin's hooks run `bog hook <event>`, its MCP server runs `bog mcp` and its `session-recall` skill runs `bog transcripts search` and `bog transcripts condense`, all from `PATH` (`plugin/hooks/hooks.json`, `plugin/.mcp.json`, `plugin/skills/session-recall/SKILL.md`). `bog transcripts` reads Claude Code's transcripts under `~/.claude/projects` (`--projects` names another directory) and never opens the store.

```sh
git clone https://github.com/mairas/bog ~/src/bog
uv tool install ~/src/bog
bog --help
```

The clone is a plugin marketplace named `bog` (`.claude-plugin/marketplace.json`) that lists `plugin/`. In Claude Code:

```text
/plugin marketplace add ~/src/bog
/plugin install bog@bog
```

Then restart Claude Code. The [README](../README.md#installing) gives the equivalent `~/.claude/settings.json` keys.

If you are importing memories from another system, do it before installing the plugin: see [Importing memories once](#importing-memories-once).

## Upgrading

The version lives in three files that a release changes together: `pyproject.toml`, `plugin/.claude-plugin/plugin.json` and the plugin's entry in `.claude-plugin/marketplace.json`. The tests `test_the_plugin_version_is_the_packages` and `test_the_marketplace_lists_the_plugin_at_the_packages_version` hold them equal. Every change under `plugin/` raises the version.

Upgrade both parts from the same commit:

```sh
git -C ~/src/bog pull
uv tool install --reinstall ~/src/bog
```

then in Claude Code `/plugin marketplace update bog`, and restart it.

Claude Code runs an installed plugin from its own copy under `~/.claude/plugins/`, and refreshes that copy only when the plugin's version changes. This is read from Claude Code's behaviour, not from bog, and has not been checked on a real upgrade. Upgrading to a commit that changed `plugin/` without raising the version leaves the old copy running; then reinstall the plugin:

```text
/plugin uninstall bog@bog
/plugin install bog@bog
```

and restart Claude Code. To see which copy runs, find it and compare it with the clone:

```sh
find ~/.claude/plugins -path '*bog*' -name plugin.json
diff -r <the directory above .claude-plugin/ in that path> ~/src/bog/plugin
```

To confirm the two are in step: every session start with the plugin compares the plugin's `plugin.json` version with the installed command's package version (`_check_version` in `src/bog/hooks.py`). A mismatch is recorded as the failure `version (plugin)`, which that session is shown at its start and `bog failures` lists; a later session with matching versions ends it. The check compares version strings only, so two commits with the same version cannot be told apart by it. `uv tool list` shows the command's version.

## Where bog keeps its data

Everything is under one root, `~/.bog` (`Path.home() / ".bog"`, so it follows `$HOME`). The plugin always uses it: neither its hooks nor its MCP server pass a root. The command takes `--root DIR` before the subcommand, for example `bog --root ~/bog-trial status`, and then reads that root's `config.toml` too. The command, the hooks and the background workers run with umask 077, so directories are 0700 and files 0600.

| Path under the root | What it holds | Source |
|---|---|---|
| `memories/<kind>/<id>-<slug>.md` | One memory per file: YAML frontmatter and the body. The files are the truth. | `store/files.py`, `store/store.py` |
| `index.sqlite` | The SQLite and FTS5 index of the files, reconciled from them by every reader. | `store/index.py` |
| `config.toml` | Your settings; every key is optional. | `config.py` |
| `state/counter` | The next memory id. Ids are never reused: the counter only rises. | `store/store.py` |
| `state/store.lock` | The writers' lock. | `store/store.py` |
| `state/sweep.json` | What the summary sweep knows of each session: how far it was handled, attempts, backoff, parked. | `sweep.py` |
| `state/sweep-watermark.json` | The time of the sweep's first run, written once. Sessions whose last message is earlier are never summarized, unless `sweep.since` says otherwise. | `sweep.py` |
| `state/sweep.lock`, `state/sweep-next.json` | One sweep at a time; the earliest time the hooks start the next. | `sweep.py`, `hooks.py` |
| `state/failures.json`, `state/failures.lock` | Outstanding failures. | `failures.py` |
| `state/pause.json` | When set, the time until which background work is paused after a quota, auth, unavailable or timeout abort. | `failures.py` |
| `state/prompts.jsonl` | The hash of each prompt version the first time it was used. | `prompts/__init__.py` |
| `state/sessions/<session id>/` | Per-session working state: the ledger of memory ids the session holds (`ledger.json`), the current turn, the detected scopes, the recall inbox (`ready/`, `claimed/`), registered workers (`workers/`). Nothing in bog removes these directories. | `state.py`, `ledger.py`, `hooks.py`, `inbox.py`, `spawn.py` |
| `log/injections.jsonl` | Every block a hook injected, with the memory ids; a session start or prompt that injected nothing, with none. | `injection_log.py` |
| `log/failures.jsonl` | Every failure recorded, outstanding or not. | `failures.py` |
| `log/sweep.jsonl` | Each session the sweep handled and the outcome. | `sweep.py` |
| `log/worker.log`, `log/sweep.log` | The stderr of the detached recall workers and sweeps. | `hooks.py`, `spawn.py` |
| `eval/runs/` | Runs of the evaluation harness, `python -m bog.eval`, when you use it; its default `--runs`. | `eval/run.py` |

## Backing up

Back up the whole root; the parts differ in what losing them costs.

Must be backed up:

- `memories/`: the memories themselves. Nothing else holds them.
- `config.toml`: your `never_store` patterns, umbrellas and settings.
- `state/counter`: without it the next id is one above the highest id in `memories/` (`Store._next_id`), so the id of a memory whose file was deleted could be given again.
- `state/sweep-watermark.json`: without it the next sweep writes a new one at its own time, and sessions that fell quiet before then but were not yet summarized are never summarized.

Rebuilt or disposable:

- `index.sqlite`: rebuilt from the files by `bog reindex`, or by the next reader if deleted. Delete it only while no bog process runs: a process holding it open makes every other opener fail.
- `state/sweep.json`: without it, every session since the watermark counts as changed and is read again. A session already summarized resumes after the entry its summary covers (`source.through`, found through `summarize.previous_summary`), finds no new turns and costs no model call; one that grew since is summarized from there, superseding its earlier summary. Retry counts and parked sessions start over.
- `state/prompts.jsonl`: re-recorded on next use.
- `state/sessions/`, the locks, `state/sweep-next.json`, `state/pause.json`, `state/failures.json`: working state.
- `log/`: history. bog only appends to it and never reads it back.

After restoring, run `bog reindex` and then `bog status`, which lists any memory file that cannot be read.

## Checking health

```sh
bog status          # "<n> memories, <m> current", files with errors, sessions the sweep parked
bog failures        # outstanding failures: job, unit, count, first, last, detail; or "no failures outstanding"
bog failures clear  # dismiss them
```

A failure stays outstanding until the same job succeeds for the same unit or you clear it (`failures.py`). A session is shown the outstanding failures once, at its start. The jobs recorded are `version`, `hook`, `recall` and `summary`. Every failure is also appended to `~/.bog/log/failures.jsonl`, one JSON object per line with `at`, `job`, `unit` and `detail`; outstanding or not, so it is the history to read when something has been failing intermittently:

```sh
tail -n 20 ~/.bog/log/failures.jsonl
```

A quota, auth, unavailable or timeout abort pauses the background recall workers and the sweep until `until` in `~/.bog/state/pause.json`; injection at session start goes on. A detached worker's crash output, if any, is in `log/worker.log` or `log/sweep.log`.

A session the sweep failed on five times is parked until its transcript grows; `bog status` lists it with its last error.

To watch recall and capture as they happen, `bog serve` prints a link to a read-only page on `127.0.0.1` (port 26400 unless `--port` says otherwise) and opens it. The page needs that link: its key changes each time the server starts, so after a restart an open tab asks for the new one. A port already in use is an error, not a fallback; `--port 0` takes any free port. The first load of the session list reads the opening lines of every transcript and can take a few seconds; the counts on each row fill in as their transcripts are read. Ctrl-C stops it.

## Importing memories once

`bog import` loads a JSON Lines file of memories with their history (the [README](../README.md#importing-memories) gives the record format). It refuses a store that holds any memory or any unreadable memory file (`import_file` in `importer.py`), so it runs once, into a store with no memories.

The plugin writes memories too: the sweep writes session summaries and the MCP server's `save` writes what a session saves. Import before installing the plugin, or before its first session, so that the store is still empty.

Try the import on a fresh root first. The command reads the root's own `config.toml`, so copy yours in to have the same `never_store` patterns applied:

```sh
mkdir -m 700 ~/bog-trial
cp ~/.bog/config.toml ~/bog-trial/          # if you have one
bog --root ~/bog-trial import memories.jsonl --dry-run
bog --root ~/bog-trial import memories.jsonl --id-floor 10000
bog --root ~/bog-trial status
bog --root ~/bog-trial list --kind decision
bog --root ~/bog-trial search <words>
rm -r ~/bog-trial
```

Every line is checked before anything is written, and a refused line is named by its number. `--id-floor N` starts the new ids at `N`. A dry run prints the same counts as the real run, by kind and by scope, and writes nothing.

Then the real import, into `~/.bog`:

```sh
bog status                                   # must say "0 memories, 0 current"
bog import memories.jsonl --dry-run
bog import memories.jsonl --id-floor 10000
bog status
```

If the import is interrupted, delete the root's memories and run it again: `rm -r ~/.bog/memories`. The index drops the rows of deleted files at the next read.

If the imported records include session summaries and the sweep has already run on this root, set `sweep.since` in `config.toml` to the import's time, so that the sweep does not summarize those sessions again. If the plugin is installed after the import, the watermark is the sweep's first run, which is already later.

## Uninstalling

Remove the plugin first: its hooks run `bog` on every prompt and tool batch, and with the command gone each would fail. In Claude Code:

```text
/plugin uninstall bog@bog
/plugin marketplace remove bog
```

or delete the `bog` keys from `extraKnownMarketplaces` and `enabledPlugins` in `~/.claude/settings.json`. Restart Claude Code, then remove the command:

```sh
uv tool uninstall bog
```

A detached recall worker or sweep may still be running; it exits on its own. Check before removing the data:

```sh
pgrep -fl 'bog\.(recall_worker|sweep)'
```

The data stays in `~/.bog` until you delete it. Back it up first if you may want the memories again.
