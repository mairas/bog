# bog

A local memory service for Claude Code. Memories are markdown files with a derived SQLite index, recalled into sessions at startup, at the prompt and at tool boundaries, and extracted in the background from session transcripts. Everything stays on the one machine: no service runs besides the background `claude` calls, and there is no embedding model.

The design is in [mairas/bog#1](https://github.com/mairas/bog/issues/1).

## Status

Under construction. The shared core exists: transcript reading, the background model-call wrapper, credential masking and never-store filtering, frozen prompts and the configuration schema. So does the store, with a `bog` command that saves, supersedes, restores and searches memories, current or as of a time (`bog --help`), and a session context that turns a working directory into scopes and ranks search results by them. `bog import` imports memories with their history from a file, once, into an empty store. The recall pipeline, the selection a session starts with, an MCP server (`bog mcp`, with `search`, `get` and `save`) and the plugin's `bog-recall` agent exist too. The plugin's manifest and hooks do not yet, so there is still nothing to install for Claude Code.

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
```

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
