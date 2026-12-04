"""The mask corpus is synthetic: placeholder hosts, documentation address
ranges, and credentials in their providers' shapes with made-up values.
Token-shaped values are joined from parts so that secret scanning of this
repository does not take the fixtures for leaked credentials."""

from __future__ import annotations

from pathlib import Path

import pytest

from bog.mask import mask


def tok(*parts: str) -> str:
    return "".join(parts)


GITHUB_TOKEN = tok("ghp_", "abcdefghijklmnopqrstuvwxyz0123456789")
ANTHROPIC_KEY = tok("sk-ant-", "api03-AbCdEf123456789012345")
AWS_KEY_ID = tok("AKIA", "IOSFODNN7EXAMPLE")
PEM = tok("-----BEGIN OPENSSH ", "PRIVATE KEY-----\nabc\n-----END OPENSSH ", "PRIVATE KEY-----")
JWT = tok("eyJ", "hbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U")


def test_a_leaky_text_keeps_its_hosts_and_loses_its_secrets() -> None:
    leaky = (
        f"Goal: Deployed to 192.0.2.20 and 198.51.100.1 with {GITHUB_TOKEN} and password=hunter2secret, "
        f"header Bearer abcdefghijklmnop1234567890, key {ANTHROPIC_KEY}, AWS {AWS_KEY_ID}, "
        "url https://bob:pa55word@example.invalid/x, version 1.2.3 stays.\nTerms: deploy"
    )
    masked = mask(leaky)
    for secret in (GITHUB_TOKEN, "hunter2secret", "abcdefghijklmnop1234567890", ANTHROPIC_KEY, AWS_KEY_ID, "pa55word"):
        assert secret not in masked
    assert "192.0.2.20 and 198.51.100.1" in masked
    assert "https://bob:[REDACTED]@example.invalid/x" in masked
    assert "version 1.2.3 stays" in masked
    assert "password=" in masked


REDACTED_CASES = [
    # keyword values
    ("PGPASSWORD=s3cretvalue psql", "PGPASSWORD=[REDACTED] psql"),
    ("AUTH_TOKEN: abcdef123", "AUTH_TOKEN: [REDACTED]"),
    ("export GITHUB_TOKEN=notaprefix123", "export GITHUB_TOKEN=[REDACTED]"),
    ("OPENAI_API_KEY='qwertyuiop'", "OPENAI_API_KEY=[REDACTED]"),
    ("MY_SERVICE_API_KEY = zzzzzz99", "MY_SERVICE_API_KEY = [REDACTED]"),
    ('set password="correct horse, battery;" ok', "set password=[REDACTED] ok"),
    ("token: 'abc' set", "token: [REDACTED] set"),
    ('{"api_key": "a b"}', '{"api_key": [REDACTED]}'),
    ("psk=SuperWifi99", "psk=[REDACTED]"),
    ("wpa_passphrase=wifipass2024", "wpa_passphrase=[REDACTED]"),
    # provider tokens
    (tok("key sk_", "live_4eC39HqLyjWDarjtT1zdp7dc"), "key [REDACTED]"),
    (tok("key rk_", "test_51HabcdefghijKLMNOP"), "key [REDACTED]"),
    (tok("hf_", "abcdefghijklmnopqrstuvwxyzABCD used"), "[REDACTED] used"),
    (tok("the AWS secret wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY here"), "the AWS secret [REDACTED] here"),
    (f"key: {PEM} end", "key: [REDACTED] end"),
    (f"tok {JWT}", "tok [REDACTED]"),
    (tok("gitlab glpat-", "x1Y2z3AbCdEfGhIjKlMn ok"), "gitlab [REDACTED] ok"),
    (tok("google AIza", "SyAbCdEfGhIjKlMnOpQrStUvWxYz0123456 ok"), "google [REDACTED] ok"),
    (tok("github github_pat_", "11AbCdEfG0aBcDeFgHiJkL ok"), "github [REDACTED] ok"),
    (tok("slack xoxb-", "1234567890-aBcDeFgHiJ ok"), "slack [REDACTED] ok"),
    # headers and command lines
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "Authorization: Basic [REDACTED]"),
    ("header Basic abcd1234efgh set", "header Basic [REDACTED] set"),
    ("sshpass -p 'pw12345' ssh box", "sshpass -p [REDACTED] ssh box"),
    ("run --password=hunter2x now", "run --password=[REDACTED] now"),
    ("run --password hunter2x now", "run --password [REDACTED] now"),
    ("docker login -u me -p Tok3nValue reg.example", "docker login -u me -p [REDACTED] reg.example"),
    ("curl -u admin:S3cret http://x.example/a", "curl -u admin:[REDACTED] http://x.example/a"),
    ("redis-cli -h db -a R3dispw ping", "redis-cli -h db -a [REDACTED] ping"),
    ("mysql -uroot -pS3cretPw shop", "mysql -uroot -p[REDACTED] shop"),
    ("mysqldump -uroot -pDumpPw1 shop", "mysqldump -uroot -p[REDACTED] shop"),
    ("mysqladmin -pAdm1nPw status", "mysqladmin -p[REDACTED] status"),
    ("mariadb-dump -pX12345 shop", "mariadb-dump -p[REDACTED] shop"),
    # URLs and addresses
    ("pull from https://deploy:Tr0ub4dor@git.example/r.git", "pull from https://deploy:[REDACTED]@git.example/r.git"),
    ("mail alice.b+x@example.com now", "mail [EMAIL] now"),
    ("wrote to alice@corp.example today", "wrote to [EMAIL] today"),
    ("a <PRIVATE>x\ny</private> b", "a [REDACTED] b"),
]


@pytest.mark.parametrize(("given", "expected"), REDACTED_CASES)
def test_secrets_are_masked(given: str, expected: str) -> None:
    assert mask(given) == expected


KEPT_CASES = [
    "mysql -u root -p shop",
    "deployed to my-boat",
    "nas.corp.example is up",
    "router.lan, nas-1.home and db.internal",
    "ssh pi@devbox now",
    "rsync -a x admin@buildhost:/srv",
    "use Path.home() and cache.local(key)",
    "added basic validation for inputs",
    "Basic handlingOfThings works",
    "secret rotation landed in fa79beb7c36aba266e35bceacd5b60cc50694010",
    "aws fix fa79beb7c36aba266e35bceacd5b60cc50694010",
    "max_tokens=100000",
    "--budget-tokens=200000",
    "tokenizer: cl100k_base",
    "CHUNK_TOKEN_BUDGET = 120000",
    "token_count: 123456789",
    "secret=12345678",
    "--password-file /run/pw",
    "docker login reg.example",
    "curl -u admin -X GET",
    "redis-cli -h db ping",
    "secret: none were used",
    "queue at ipps://printer.example:8631/printers/x now",
    "ssh://pi@boat.example/x",
    "Deployed to 192.0.2.20:8080",
    "at 2001:db8::1ff:fe23:4567:890a now",
    "ssh pi@my-boat.local and a.b-c.local.",
    "cloned git@github.com:org/repo.git",
    "git@codeberg.org:me/x",
    "git@forge.corp.example:me/x",
    "ssh admin@router.lan",
    "CLAUDE.local.md and settings.local.json",
    "commit fa79beb7c36aba266e35bceacd5b60cc50694010",
]


@pytest.mark.parametrize("text", KEPT_CASES)
def test_hosts_addresses_and_identifiers_stay(text: str) -> None:
    assert mask(text) == text


def test_ssh_config_is_never_read(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = work / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host my-boat\n    HostName nas.corp.example\n")
    monkeypatch.setenv("HOME", str(home))
    assert mask("deployed to my-boat, nas.corp.example is up") == "deployed to my-boat, nas.corp.example is up"
