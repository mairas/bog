# bog

A local memory service for Claude Code. Memories are markdown files with a derived SQLite index, recalled into sessions at startup, at the prompt and at tool boundaries, and extracted in the background from session transcripts. Everything stays on the one machine: no service runs besides the background `claude` calls, and there is no embedding model.

The design is in [mairas/bog#1](https://github.com/mairas/bog/issues/1).

## Status

Under construction. The shared core exists: transcript reading, the background model-call wrapper, credential masking and never-store filtering, frozen prompts and the configuration schema. So does the store, with a `bog` command that saves, supersedes, restores and searches memories, current or as of a time (`bog --help`), and a session context that turns a working directory into scopes and ranks search results by them. Recall and the Claude Code plugin do not exist yet, so there is nothing to install for Claude Code.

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
```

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
