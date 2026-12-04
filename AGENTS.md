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
| `src/bog/transcripts.py` | Reading Claude Code transcripts: prompts, condensing, chunking, eligibility, claude-mem archive sessions, private files |
| `src/bog/claude.py` | The one wrapper for background `claude -p` calls |
| `src/bog/mask.py` | The write-path filters: credential masking and never-store withholding |
| `src/bog/prompts.py` | Frozen, versioned prompt files and the registry that holds them to one text per version |
| `src/bog/config.py` | The `~/.bog/config.toml` schema |
| `src/bog/scopes.py` | The scope shapes, and the NFC and casefolded forms scopes are held and matched in |
| `src/bog/store/files.py` | Memory files: the frontmatter schema, reading and writing |
| `src/bog/store/index.py` | The derived SQLite and FTS5 index, reconciled from the files |
| `src/bog/store/store.py` | Writes under the store lock (ids, keys, supersession, restore) and reads, current or as of a time |
| `src/bog/context.py` | A session's context: the scopes its directory implies (repo or dir from git and the path, umbrellas from config, languages and tools from build files), and search reranked by scope match |
| `src/bog/sources/projects.py` | engram project names and the scopes they map to: the config's `[engram.projects]` and `--map` overrides, used as written |
| `src/bog/sources/engram.py` | `bog import-engram`: engram's observations and their versions as memory chains, read from an online-backup copy of its database |
| `src/bog/cli.py` | The `bog` command |

## Rules that later changes keep

- **Every write passes through `mask.scrub`**, whatever its source: explicit saves, imports, summaries, extraction, failure-log details. Hosts, IP and email addresses, paths and URLs survive it; credentials do not, and text matching the user's `never_store` patterns becomes `[withheld]`. Scopes are refused rather than scrubbed: each is a plain `repo:[<owner>/]<name>`, `umbrella:<name>`, `lang:<name>`, `tool:<name>` or `everywhere`, whose names are Unicode letters and digits with `.`, `_` and `-`, which no URL or credential fits, or a `dir:~/<path>` under home with no control characters and no `.` or `..` segment. A scope that the mask would change is refused too. `never_store` applies only to `dir:` scopes, whose folder names may hold what it withholds: a `dir:` scope matching a pattern is refused. Scopes are held in NFC, so a decomposed name from a macOS path is the same scope as a composed one from a remote or the config. A change to the mask is pinned by the must-survive and must-redact corpus in `tests/test_mask.py`.
- **Every background model call goes through `claude.ask`.** It runs `claude -p` with no tools, MCP servers or settings sources, sets `BOG_WORKER=1` so bog's own hooks stay inert, and removes `ANTHROPIC_API_KEY`, which would override the subscription login. Quota, auth, unavailable and timeout raise `Abort`; the caller records nothing for that unit of work.
- **A prompt version names one text.** A prompt file starts with `version: <name>` and a blank line. Changing the text means a new version; `prompts.freeze` refuses the old version with a new text.
- **Interactive means entrypoint `cli` or `claude-desktop`.** A transcript with any other entrypoint, or none, is not a source.
- **Memory files are the truth; `index.sqlite` is a cache** that readers reconcile from the files. `bog reindex` rebuilds it, and so does opening an index whose `INDEX_VERSION` differs: raise it when the schema, or what a row derives from a file, changes. Deleting `index.sqlite` is safe only while no bog process runs, since one holding it open makes every other opener fail. A memory is immutable once written except for `superseded_by` and `invalidated_at`: an update writes a new memory that supersedes the head of the old one's chain. A memory listed in another's `supersedes` counts as superseded even when its own file was never marked. Writers hold the store's one `flock`; readers never take it.
- **Frontmatter is read with PyYAML's `BaseLoader` and coerced field by field**, never with `safe_load`, which turns `no`, `0123` and `1.10` into other values.
- **Scope ranks, it never excludes.** `context.search` multiplies each hit's bm25 score by the best match between the memory's scopes and the session's: exact repo or dir (through config aliases applied to both the memory's scopes and the session's, from either kind to either kind, in any letter case, each followed to the end of its chain) over umbrella over language or tool over everywhere over none. A strong text match in another repo still comes back. `Store.search` itself knows nothing of scope, and the hits keep their bm25 rank. The relevance floor judges that unboosted rank, and `context.search` applies it before cutting to the limit, so weak hits in the session's own repo cannot push strong ones out.
- **The context reads git through its CLI and nothing else**: no network, no `insteadOf` rewriting. A repo is named by its main worktree's path as `dir:~/<path>` and, when one remote's URL fits a scope (the configured `remote`, else `origin`, else the first by name), also as `repo:owner/name`; a directory outside git is named by its own path. Paths are resolved through symlinks, and so is home, before one is made relative to the other. A path outside home, home itself, a directory that does not exist, a path holding `never_store` text, or anything that fits no scope gives no repo or dir scope rather than a scrubbed one, and so does a git that cannot run.
- **Keys are unique per key space.** A keyed memory's key spaces are its repo and its dir scope, at most one of each, compared folded (NFC, any letter case); memories with neither share one key space. A keyed save supersedes the key's current holder in each of its key spaces in one write, so a checkpoint saved before a folder gained a remote is superseded by the next save there. Aliases do not join key spaces: they affect only ranking, and `detect` returns the scopes it finds without them.
- **The store's directories are 0700 and its files 0600** whatever the caller's umask; the CLI also sets umask 077.
- **Transcripts, the claude-mem archive and engram's database are only read.** engram's is opened with `mode=ro` and copied with SQLite's online backup, which is consistent while engram holds it open in WAL mode; the import reads the copy.
- **The engram import is idempotent on `source.engram_id` and `source.version`.** Each revision is one memory, valid from the time engram archived the one before it (the first from the observation's creation, a session summary's current row from its `updated_at`, or, deleted, from its last write before the deletion). A deleted observation's memory, and a `withdrawn` one's, is invalidated with no successor, and nothing is restored. The import supersedes only an observation's own memories, as engram keeps observations sharing a key live at once: one whose first revision finds its key held by another memory, imported from another observation or saved in bog, takes the key `<key>-engram-<id>` for its whole chain, and a rerun reads that choice back from its imported revisions. A revision already imported is never moved: when one's stored scope differs, folded, from the scope the current mapping gives, a real run lists them and writes nothing, so a chain never spans two scopes. Revisions are written in time order with `in_order`, so one earlier than the head of its chain is reported, never written: the store does not splice a backdated write into a chain. So is one that would supersede, or be earlier than, a memory from elsewhere that holds its key. A project with no mapping stops a real run before it writes anything, and a mapping to a `dir:` scope holding `never_store` text is refused when the mapping is loaded; nothing in the repository names a real project.
- **Token budgets become characters at 2.5 a token** (`transcripts.CHARS_PER_TOKEN`).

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
- No test reads `~/.claude`, `~/.claude-mem`, `~/.engram` or `~/.bog`; tests that need a home set `HOME` to a directory under `work`. engram fixtures are fresh SQLite files in engram's schema (`tests/sources/test_engram.py`) with synthetic rows.

## Public repository

This repository is public. No host names, IP addresses, internal URLs, ports of real infrastructure, account names, client names or real transcript content go into any file, fixture, test or commit message. Fixtures are synthetic: `my-boat.local`, `db.example`, `192.0.2.x`, `198.51.100.x`, `203.0.113.x`, `2001:db8::`. Token-shaped fixture values are joined from parts in the source, so secret scanning does not take them for leaked credentials. Runs on real transcripts write under `~/.bog/`, never into the repository.
