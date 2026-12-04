"""The write-path filters: credentials and email addresses masked.

Host names, IP addresses, paths and URLs stay: memories stay on this
machine, and a later session needs them to pick the work up.
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"
EMAIL_PLACEHOLDER = "[EMAIL]"
# Not an address: userinfo inside a URL, and the ssh targets an address can
# look like, an scp-style user@host: remote or a user@host under a
# local-network suffix.
LOCAL_NETWORK_SUFFIXES = ("local", "lan", "home", "internal")
EMAIL_RE = re.compile(
    r"\b(?<![:/])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
    r"\.(?!(?:" + "|".join(LOCAL_NETWORK_SUFFIXES) + r")\b)[A-Za-z]{2,}\b(?!:|\.[A-Za-z0-9-])"
)
# A command-line value: quoted, or a word that is not the next flag.
FLAG_VALUE = r"(?:'[^'\n]*'|\"[^\"\n]*\"|(?!-)\S+)"
SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"<private>.*?</private>", re.I | re.S), REDACTED),
    # The password in a URL's userinfo; the user and host stay.
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+(?=@)", re.I), r"\1" + REDACTED),
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.S), REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), REDACTED),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
            r"|[sr]k_(?:live|test)_[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{20,})"
        ),
        REDACTED,
    ),
    # An AWS secret key: 40 base64 characters shortly after "aws" or "secret",
    # not all lowercase hex, which would be a git SHA.
    (
        re.compile(
            r"((?:aws|secret)[^\n]{0,30}?)(?<![A-Za-z0-9/+])(?![0-9a-f]{40}(?![A-Za-z0-9/+=]))"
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
    # MY_API_KEY=, but not max_tokens= or tokenizer:. A quoted value is masked
    # whole; an unquoted one needs six characters and not only digits.
    (
        re.compile(
            r"\b([A-Za-z0-9_]*?(?:password|passwd|pwd|passphrase|psk|secret|token|api[_-]?key|access[_-]?key"
            r"|private[_-]?key|client[_-]?secret)(?![A-Za-z0-9_-])[\"']?\s*[:=]\s*)"
            r"(?:\"[^\"\n]*\"|'[^'\n]*'|(?![0-9]+(?![^\s\"',;]))[^\s\"',;]{6,})",
            re.I,
        ),
        r"\1" + REDACTED,
    ),
    # Long mixed-case alphanumeric runs with digits: generic keys. Git SHAs are lowercase hex and stay.
    (
        re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{40,}\b"),
        REDACTED,
    ),
]


def mask(text: str) -> str:
    """Replace email addresses and secret-shaped values with placeholders."""
    text = EMAIL_RE.sub(EMAIL_PLACEHOLDER, text)
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text.strip()
