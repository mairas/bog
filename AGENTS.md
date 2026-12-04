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

## Rules that later changes keep

- **Every write passes through `mask.scrub`**, whatever its source: explicit saves, imports, summaries, extraction, failure-log details. Hosts, IP and email addresses, paths and URLs survive it; credentials do not, and text matching the user's `never_store` patterns becomes `[withheld]`. A change to the mask is pinned by the must-survive and must-redact corpus in `tests/test_mask.py`.
- **Every background model call goes through `claude.ask`.** It runs `claude -p` with no tools, MCP servers or settings sources, sets `BOG_WORKER=1` so bog's own hooks stay inert, and removes `ANTHROPIC_API_KEY`, which would override the subscription login. Quota, auth, unavailable and timeout raise `Abort`; the caller records nothing for that unit of work.
- **A prompt version names one text.** A prompt file starts with `version: <name>` and a blank line. Changing the text means a new version; `prompts.freeze` refuses the old version with a new text.
- **Interactive means entrypoint `cli` or `claude-desktop`.** A transcript with any other entrypoint, or none, is not a source.
- **Transcripts and the claude-mem archive are only read.**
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
- No test reads `~/.claude`, `~/.claude-mem` or `~/.bog`; tests that need a home set `HOME` to a directory under `work`.

## Public repository

This repository is public. No host names, IP addresses, internal URLs, ports of real infrastructure, account names, client names or real transcript content go into any file, fixture, test or commit message. Fixtures are synthetic: `my-boat.local`, `db.example`, `192.0.2.x`, `198.51.100.x`, `203.0.113.x`, `2001:db8::`. Token-shaped fixture values are joined from parts in the source, so secret scanning does not take them for leaked credentials. Runs on real transcripts write under `~/.bog/`, never into the repository.
