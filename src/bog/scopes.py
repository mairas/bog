"""Scopes: what a memory is about, matched against a session's context.

Scopes are matched in recall and name key spaces, so no URL or credential
may enter one: a scope that does not fit a shape is refused, never masked.
Names are Unicode letters and digits with `.`, `_` and `-`. Every scope is
held in NFC, so a decomposed `ä` from a macOS filename and a composed one
from a remote or the config are the same scope.
"""

from __future__ import annotations

import re
import unicodedata

NAME = r"[^\W_][\w.-]*"
NAME_RE = re.compile(NAME)
REPO_IDENTITY_RE = re.compile(rf"(?:{NAME}/)?{NAME}")
SCOPE_RE = re.compile(rf"repo:{REPO_IDENTITY_RE.pattern}|(?:umbrella|lang|tool):{NAME}|everywhere")
SHAPES = "repo:[<owner>/]<name>, umbrella:<name>, lang:<name>, tool:<name> or everywhere"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold(scope: str) -> str:
    """The form scopes are matched in: NFC, any letter case."""
    return normalize(normalize(scope).casefold())
