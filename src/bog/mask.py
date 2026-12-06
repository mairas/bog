"""The write-path filters: credentials masked, and text matching the user's
never-store patterns withheld.

Host names, IP addresses, email addresses, paths and URLs stay: memories stay
on this machine, and a later session needs them to pick the work up.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

REDACTED = "[REDACTED]"
WITHHELD = "[withheld]"
# Masked before any other rule, so that no rule cuts a block's opening tag
# off and leaves its contents behind.
PRIVATE_RE = re.compile(r"<private>.*?</private>", re.I | re.S)
# The password in a URL's userinfo, with or without a user; the user and host
# stay. Neither crosses a quote or an angle bracket, which end a URL that has
# no path, as in JSON or a Python dict repr, before a later "@".
URL_PASSWORD_RE = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^/\s:@\"'<>]*:)[^/\s@\"'<>]+(?=@)", re.I)
# A command-line value: quoted, or a word that is not the next flag.
FLAG_VALUE = r"(?:'[^'\n]*'|\"[^\"\n]*\"|(?!-)\S+)"
# What may come between a keyword's line and a value starting the next one:
# indentation; a code fence line that opens a block, with any info string and
# at most one blank line before it; a list or quote marker; and an opening
# quote, backtick or parenthesis. A blank line counts only before a fence.
# The fence is three backticks or tildes and then the rest of its line, so a
# longer fence needs no repeat that would backtrack against that rest.
NEXT_LINE_LEAD = r"\n[ \t]*(?:(?:\r?\n[ \t]*)?(?:```|~~~)[^\n]*\n[ \t]*)?(?:[-*>][ \t]*)?[\"'`(]?"
# An "sk-" key has an upper-case letter, a run of 20 alphanumerics, or a
# segment of eight or more with a digit, as hex and UUID tails do; a
# lower-case slug such as a topic key, even one with "v2" in it, has none.
# Judged after the match, since a lookahead at every "sk-" is quadratic.
SK_KEY_RE = re.compile(r"[A-Z]|[A-Za-z0-9]{20}|(?<![A-Za-z0-9])(?=[A-Za-z0-9]{8})[A-Za-z0-9]*\d")


def _mask_sk_key(match: re.Match[str]) -> str:
    return REDACTED if SK_KEY_RE.search(match[0], 3) else match[0]


SECRET_PATTERNS: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(r"(\bhttps://hooks\.slack\.com/(?:services|workflows)/)[A-Za-z0-9/_-]+"), r"\1" + REDACTED),
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.S), REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), _mask_sk_key),
    (
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
            r"|[sr]k_(?:live|test)_[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{20,}|dckr_pat_[A-Za-z0-9_-]{20,}"
            r"|sq0(?:atp|csp)-[A-Za-z0-9_-]{22,}|SK[0-9a-fA-F]{32}\b|[0-9a-f]{32}-us\d{1,2}\b"
            r"|[MNO][A-Za-z0-9_-]{23,27}\.[A-Za-z0-9_-]{6,7}\.[A-Za-z0-9_-]{27,40})"
        ),
        REDACTED,
    ),
    # A Telegram bot token, also inside a bot API URL's /bot<token>/ path.
    (re.compile(r"(?<!\d)\d{8,10}:AA[A-Za-z0-9_-]{30,}"), REDACTED),
    # An AWS secret key: 40 base64 characters shortly after "aws" or "secret",
    # not all lowercase hex, which would be a git SHA. The key may start the
    # next line, as after a backslash-continued export or a key pasted on its
    # own line, also inside a code fence that a blank line may precede; a line
    # of other text, or a blank line with no fence after it, in between and
    # the keyword no longer vouches for it.
    (
        re.compile(
            rf"((?:aws|secret)[^\n]{{0,30}}?(?:{NEXT_LINE_LEAD})?)(?<![A-Za-z0-9/+])(?![0-9a-f]{{40}}(?![A-Za-z0-9/+=]))"
            r"[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])",
            re.I,
        ),
        r"\1" + REDACTED,
    ),
    # Basic credentials after an Authorization header, or a token that is not a plain word.
    (re.compile(r"(\bauthorization:\s*basic\s+)[A-Za-z0-9+/]{8,}={0,2}", re.I), r"\1" + REDACTED),
    (re.compile(r"\b(basic\s+)(?=[A-Za-z0-9+/]*[0-9+/=])[A-Za-z0-9+/]{8,}={0,2}", re.I), r"\1" + REDACTED),
    (re.compile(rf"(\bsshpass\s+-p\s*){FLAG_VALUE}"), r"\1" + REDACTED),
    (re.compile(rf"(--(?:password|passwd|pass)(?:=|\s+)){FLAG_VALUE}"), r"\1" + REDACTED),
    (re.compile(rf"(\bdocker\s+login\b[^\n]*?\s-p\s+){FLAG_VALUE}"), r"\1" + REDACTED),
    (re.compile(rf"(\bredis-cli\b[^\n]*?\s-a\s+){FLAG_VALUE}"), r"\1" + REDACTED),
    (re.compile(r"(\bcurl\b[^\n]*?\s(?:-u|--user)\s+[\"']?[^\s:\"']+:)[^\s\"']+"), r"\1" + REDACTED),
    # mysql -pSECRET; a bare -p only makes it prompt.
    (
        re.compile(r"(\b(?:mysql|mysqldump|mysqladmin|mysqlimport|mysqlcheck|mariadb[\w-]*)\b[^\n]*?\s-p)(?=\S)\S+"),
        r"\1" + REDACTED,
    ),
    (re.compile(r"\b(bearer\s+)[A-Za-z0-9._~+/-]{16,}=*", re.I), r"\1" + REDACTED),
    # The keyword ends the name, though a longer one: PGPASSWORD=, GITHUB_TOKEN=,
    # MY_API_KEY=, DB_PASS=, but not max_tokens=, tokenizer: or bypass=. The
    # name may be a quoted subscript, as in env["PGPASSWORD"]; an unquoted one,
    # as in cache[token], is a variable and not the name. It may carry a
    # type annotation, as in SECRET_KEY: str =. The value follows :, =, :=, ?=
    # or, when quoted, =>: unquoted, => is an arrow function or a match arm. A
    # quoted value is masked whole; an unquoted one needs six characters and
    # not only digits. Backticks do not count toward the six, so the closing
    # one of inline code does not lengthen `id-token: write` into a value. A
    # lower-case absolute path of two or more segments with no digit, with a
    # mount mode such as :ro, stays: the command after a sudoers NOPASSWD:
    # tag, or the target of a docker "$PWD":/srv/work mount. One segment, as
    # in /hunter2x, a digit, as in /v1/keys/<hex>, or another suffix is masked.
    (
        re.compile(
            r"\b([A-Za-z0-9_]*?(?:password|passwd|pwd|passphrase|psk|secret|token|api[_-]?key|access[_-]?key"
            r"|account[_-]?key|private[_-]?key|preshared[_-]?key|secret[_-]?key(?:[_-]?base)?|client[_-]?secret"
            r"|_pass)(?![A-Za-z0-9_-])(?:[\"']\]?)?"
            r"(?:\s*:\s*[A-Za-z_][\w.\[\]]*(?=\s+(?::=|\?=|=)))?\s*(?:=>(?=\s*[\"'])|:=|\?=|=(?!>)|:)\s*)"
            r"(?:\"[^\"\n]*\"|'[^'\n]*'|(?![0-9]+(?![^\s\"',;]))"
            r"(?!(?-i:/[a-z._-]+(?:/[a-z._-]+)+/?(?::(?:ro|rw|z|Z))?)`*(?![^\s\"',;]))"
            r"(?:`*[^\s\"',;`]){6}[^\s\"',;]*)",
            re.I,
        ),
        r"\1" + REDACTED,
    ),
    # Long mixed-case alphanumeric runs with digits: generic keys. Git SHAs are
    # lowercase hex and stay, and so does a run padded with "=": the shape of a
    # WireGuard public key, which a private key shares and only a keyword above
    # tells apart.
    (
        re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{40,}\b(?!=)"),
        REDACTED,
    ),
]


def mask(text: str) -> str:
    """Replace secret-shaped values with placeholders."""
    text = PRIVATE_RE.sub(REDACTED, text)
    text = URL_PASSWORD_RE.sub(r"\1" + REDACTED, text)
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text.strip()


def withhold(text: str, never_store: Iterable[re.Pattern[str]]) -> str:
    """Replace text matching any of the user's never-store patterns."""
    for pattern in never_store:
        text = pattern.sub(WITHHELD, text)
    return text


def scrub(text: str, never_store: Iterable[re.Pattern[str]]) -> str:
    """The write-path filter: mask, then withhold. Masking first keeps a
    never-store match inside a token from splitting it into pieces the
    provider rules no longer recognise."""
    return withhold(mask(text), never_store)
