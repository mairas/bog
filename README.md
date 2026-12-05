# bog

A local memory service for Claude Code. Memories are markdown files with a derived SQLite index, recalled into sessions at startup, at the prompt and at tool boundaries, and extracted in the background from session transcripts. Everything stays on the one machine: no service runs besides the background `claude` calls, and there is no embedding model.

The design is in [mairas/bog#1](https://github.com/mairas/bog/issues/1).

## Status

Under construction. The shared core exists: transcript reading, the background model-call wrapper, credential masking and never-store filtering, frozen prompts and the configuration schema. So does the store, with a `bog` command that saves, supersedes, restores and searches memories, current or as of a time (`bog --help`), and a session context that turns a working directory into scopes and ranks search results by them. `bog import-engram` imports engram's memories with their history. Recall and the Claude Code plugin do not exist yet, so there is nothing to install for Claude Code.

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
extract = "sonnet"

# Scopes rank recall, they never exclude: a memory scoped to the session's repo
# comes before one scoped to its umbrella, language or tool, or to everywhere.
[umbrellas.acme]
paths = ["~/work/acme"]
owners = ["acme-corp"]

# A renamed repo, a moved folder, or one that gained a remote: its old memories
# still rank as the session's own. Aliases affect ranking only: a session keeps
# the scopes it finds. Both sides are full scopes, repo: or dir:. A repo renamed twice chains
# its aliases; a cycle is refused.
[aliases]
"repo:acme-corp/old-name" = "repo:acme-corp/new-name"
"dir:~/work/widget" = "repo:acme-corp/widget"

# The scope of each engram project's memories in an engram import, used as
# written: aliases affect ranking only and do not change an imported scope.
[engram.projects]
"widget" = "repo:acme-corp/widget"
"notes" = "dir:~/work/notes"
"portal" = "umbrella:acme"
```

## Importing engram

The import is a one-time cutover: run it once, after engram has stopped being written and every session that had engram's tools has ended, into a store with no memories. It refuses a store that holds any. To retry an interrupted import, delete the store's memories and run it again.

```sh
bog import-engram --db ~/.engram/engram.db --dry-run
bog import-engram --db ~/.engram/engram.db --map portal=umbrella:acme
```

The import reads engram's database through a private copy and never writes to it. Each revision of an engram memory becomes a memory in bog, superseded by the next at the time engram replaced it; a deleted one is invalidated at its deletion. Only the revisions of one engram memory chain; its topic key is kept in `source.topic_key`, so two engram memories that share one both stay current, as they are in engram. Global memories become `everywhere`, and session summaries record their session in `source.session` and are dated by their latest write (a deleted one by its latest write before the deletion). engram types without a kind of their own take the nearest (`discovery`, `pattern` and `bugfix` are learnings, `architecture` a decision); `wip` memories with a `wip/<slug>` topic key are checkpoints, open unless their text says `status: done`; `withdrawn` memories are notes, invalidated at their last write so that they are never current; any other type is a note.

Every project with project or personal memories needs a scope, `repo:`, `dir:` or any other, from `[engram.projects]` or `--map NAME=SCOPE`, used as written; a run with an unmapped project lists it and writes nothing. A dry run prints counts by kind, project and scope, and the unmapped projects. A `dir:` scope holding `never_store` text is refused, in the config and in `--map`.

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
