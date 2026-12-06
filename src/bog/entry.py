"""The `bog` command's entry point. A hook is dispatched before the CLI's
imports, which a hook does not need: it runs on every tool batch."""

from __future__ import annotations

import sys


def main() -> int:
    argv = sys.argv[1:]
    if argv[:1] == ["hook"]:
        from bog.entrypoints import inert_hook

        if inert_hook():
            sys.stdin.read()
            return 0
        from bog.hooks import main as hook

        return hook(argv[1:])
    from bog.cli import main as cli

    return cli(argv)
