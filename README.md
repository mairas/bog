# bog

A local memory service for Claude Code. Memories are markdown files with a derived SQLite index, recalled into sessions at startup, at the prompt and at tool boundaries, and extracted in the background from session transcripts. Everything stays on the one machine: no service runs besides the background `claude` calls, and there is no embedding model.

The design is in [mairas/bog#1](https://github.com/mairas/bog/issues/1).

## Status

Under construction. The shared core exists: transcript reading, the background model-call wrapper, credential masking and never-store filtering, frozen prompts and the configuration schema. So does the store, with a `bog` command that saves, supersedes, restores and searches memories, current or as of a time (`bog --help`), and a session context that turns a working directory into scopes and ranks search results by them. `bog import-engram` imports engram's memories with their history. Recall and the Claude Code plugin do not exist yet, so there is nothing to install for Claude Code.

## Configuration

bog reads `~/.bog/config.toml`. Every key is optional; [`src/bog/config.py`](src/bog/config.py) documents the schema and its defaults.

```toml
# Text matching these regular expressions is never stored: it becomes [withheld].
# Scopes are exempt: they hold only plain names, such as repo:[<owner>/]<name>.
# Single quotes keep a pattern's backslashes as written.
never_store = ['(?i)acme corp']

# A repo is named by its remote as owner/name; with several remotes, this one.
remote = "origin"

[models]
summary = "haiku"
recall = "haiku"
extract = "sonnet"

# Scopes rank recall, they never exclude: a memory scoped to the session's repo
# comes before one scoped to its umbrella, language or tool, or to everywhere.
[umbrellas.acme]
paths = ["~/work/acme"]
owners = ["acme-corp"]

# A renamed repo, or one that gained a remote: its old memories still match.
# A repo renamed twice chains its aliases; a cycle is refused.
[aliases]
"old-name" = "acme-corp/new-name"

# The scope of each engram project's memories in an engram import. A repo
# scope goes through the aliases; a project named by an alias needs no entry.
[engram.projects]
"widget" = "repo:acme-corp/widget"
"portal" = "umbrella:acme"
```

## Importing engram

```sh
bog import-engram --db ~/.engram/engram.db --dry-run
bog import-engram --db ~/.engram/engram.db --map portal=umbrella:acme
bog import-engram --db ~/.engram/engram.db --since 2026-12-01T00:00:00Z
```

The import reads engram's database through a private copy and never writes to it. Each revision of an engram memory becomes a memory in bog, superseded by the next at the time engram replaced it; a deleted one is invalidated at its deletion. Topic keys become keys in the memory's scope, global memories become `everywhere`, and session summaries are keyed `session/<session id>` and dated by their latest write. engram types without a kind of their own take the nearest (`discovery`, `pattern` and `bugfix` are learnings, `architecture` a decision); `wip` memories with a `wip/<slug>` key are checkpoints, open unless their text says `status: done`; any other type is a note.

Every project with project or personal memories needs a scope, from `[engram.projects]` or `--map NAME=SCOPE`; a run with an unmapped project lists it and writes nothing. A dry run prints counts by kind, project and scope, and the unmapped projects. Re-running writes only what is new, and `--since` limits the run to observations written since a time, each with its whole history. A revision older than a memory already holding its key, such as a save made in bog after the switch, is reported and not written.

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
