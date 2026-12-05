"""Scopes: what a memory is about, matched against a session's context.

Scopes are matched in recall and name key spaces, so no URL or credential
may enter one: a scope that does not fit a shape is refused, never masked.
Names are Unicode letters and digits with `.`, `_` and `-`. A `dir:` scope is
a path under the home directory, written `dir:~/<path>`; its segments hold
anything but `/` and control characters, and none is `.` or `..`, so that a
scope names one directory however it was written. Every scope is held in
NFC, so a decomposed `ä` from a macOS filename and a composed one from a
remote or the config are the same scope.
"""

from __future__ import annotations

import re
import unicodedata

NAME = r"[^\W_][\w.-]*"
NAME_RE = re.compile(NAME)
REPO_IDENTITY_RE = re.compile(rf"(?:{NAME}/)?{NAME}")
REPO_PREFIX = "repo:"
DIR_PREFIX = "dir:~/"
# Surrogates are bytes of a file name that is not UTF-8, which no file can hold.
DIR_SEGMENT = r"(?!\.\.?(?:/|\Z))[^/\x00-\x1f\x7f-\x9f\ud800-\udfff]+"
DIR_RE = re.compile(rf"dir:~(?:/{DIR_SEGMENT})+")
SCOPE_RE = re.compile(rf"repo:{REPO_IDENTITY_RE.pattern}|{DIR_RE.pattern}|(?:umbrella|lang|tool):{NAME}|everywhere")
SHAPES = "repo:[<owner>/]<name>, dir:~/<path>, umbrella:<name>, lang:<name>, tool:<name> or everywhere"
DIR_SHAPE = "dir:~/<path> with no trailing slash, no empty, '.' or '..' segment and no control characters"
# The scopes a key is unique within.
KEY_SPACE_PREFIXES = (REPO_PREFIX, DIR_PREFIX)


def shapes(scope: str) -> str:
    """The shapes a refused scope is told it does not fit: a dir: scope's
    own rules, which the list of every shape does not show."""
    return DIR_SHAPE if scope.startswith("dir:") else SHAPES


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold(scope: str) -> str:
    """The form scopes are matched in: NFC, any letter case."""
    return normalize(normalize(scope).casefold())
