"""The mask corpus is synthetic: placeholder hosts, documentation address
ranges, and credentials in their providers' shapes with made-up values.
Token-shaped values are joined from parts so that secret scanning of this
repository does not take the fixtures for leaked credentials."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bog.mask import mask, scrub, withhold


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


MUST_REDACT = [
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
    ("SECRET_KEY=not-a-real-key-42", "SECRET_KEY=[REDACTED]"),
    ("export JWT_SECRET_KEY=s3cretvalue", "export JWT_SECRET_KEY=[REDACTED]"),
    ("SECRET_KEY_BASE=s3cretvalue", "SECRET_KEY_BASE=[REDACTED]"),
    ("DB_PASS=s3cretvalue", "DB_PASS=[REDACTED]"),
    ("'password' => 'hunter2secret',", "'password' => [REDACTED],"),
    (':password => "hunter2secret",', ":password => [REDACTED],"),
    # subscripts, type annotations, := and ?=
    ("app.config['SECRET_KEY'] = 'flask-dev-value'", "app.config['SECRET_KEY'] = [REDACTED]"),
    ('os.environ["PGPASSWORD"] = "s3cretvalue"', 'os.environ["PGPASSWORD"] = [REDACTED]'),
    ("ENV['DB_PASS'] = 'hunter2secret'", "ENV['DB_PASS'] = [REDACTED]"),
    ('SECRET_KEY: str = "django-insecure-value"', "SECRET_KEY: str = [REDACTED]"),
    ('const apiKey: string = "abc123def456";', "const apiKey: string = [REDACTED];"),
    ('password := "hunter2secret"', "password := [REDACTED]"),
    ("DB_PASSWORD ?= devpass123", "DB_PASSWORD ?= [REDACTED]"),
    (tok("PresharedKey = Qm9nUHJlc2hhcmVk", "S2V5Rm9yVGVzdHNPbmx5MDEyMzQ="), "PresharedKey = [REDACTED]"),
    # the key of the PublicKey line that must survive: only the keyword tells them apart
    (tok("PrivateKey = yAnz5TF+lXXJte14", "tji3zlMNq+hd2rYUIgJBgB3fBmk="), "PrivateKey = [REDACTED]"),
    # provider tokens
    (tok("key sk_", "live_4eC39HqLyjWDarjtT1zdp7dc"), "key [REDACTED]"),
    (tok("key rk_", "test_51HabcdefghijKLMNOP"), "key [REDACTED]"),
    (tok("hf_", "abcdefghijklmnopqrstuvwxyzABCD used"), "[REDACTED] used"),
    (tok("the AWS secret wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY here"), "the AWS secret [REDACTED] here"),
    # the key on the line after its keyword: a continued command, a key pasted on its own line
    (
        tok("export AWS_SECRET_ACCESS_KEY=\\\n  wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"),
        "export AWS_SECRET_ACCESS_KEY=\\\n  [REDACTED]",
    ),
    (tok("the aws key\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "the aws key\n[REDACTED]"),
    (tok("the aws key\r\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "the aws key\r\n[REDACTED]"),
    # ... quoted, in inline code, as a list item or a quote, or inside a code fence
    (
        tok('export AWS_SECRET_ACCESS_KEY=\\\n  "wJalrXUtnFEMI/', 'K7MDENG/bPxRfiCYEXAMPLEKEY"'),
        'export AWS_SECRET_ACCESS_KEY=\\\n  "[REDACTED]"',
    ),
    (
        tok("aws_secret = (\n\t'wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY')"),
        "aws_secret = (\n\t'[REDACTED]')",
    ),
    (tok("the aws key\n`wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY`"), "the aws key\n`[REDACTED]`"),
    (tok("aws creds\n- wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "aws creds\n- [REDACTED]"),
    (tok("the aws key\n> wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "the aws key\n> [REDACTED]"),
    (
        tok("here is the aws secret:\n```\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n```"),
        "here is the aws secret:\n```\n[REDACTED]\n```",
    ),
    (
        tok("the aws key\n  ~~~text\n  wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n  ~~~"),
        "the aws key\n  ~~~text\n  [REDACTED]\n  ~~~",
    ),
    (tok("aws creds\n* wJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "aws creds\n* [REDACTED]"),
    (
        tok("Here is the aws secret:\n\n```\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n```"),
        "Here is the aws secret:\n\n```\n[REDACTED]\n```",
    ),
    (
        tok("the aws key\n```.env\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n```"),
        "the aws key\n```.env\n[REDACTED]\n```",
    ),
    (
        tok("the aws key\n```text title=x\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n```"),
        "the aws key\n```text title=x\n[REDACTED]\n```",
    ),
    (
        tok("the aws key\n````\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY\n````"),
        "the aws key\n````\n[REDACTED]\n````",
    ),
    (tok("the aws key\r\n```\r\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"), "the aws key\r\n```\r\n[REDACTED]"),
    (
        tok("the aws key\r\n \r\n```\r\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"),
        "the aws key\r\n \r\n```\r\n[REDACTED]",
    ),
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
    # URLs and private blocks
    ("pull from https://deploy:Tr0ub4dor@git.example/r.git", "pull from https://deploy:[REDACTED]@git.example/r.git"),
    ("a <PRIVATE>x\ny</private> b", "a [REDACTED] b"),
    ("dsn postgres://user:pass@db.example:5432/app", "dsn postgres://user:[REDACTED]@db.example:5432/app"),
    ("cache redis://:R3dispass@db.example:6379/0", "cache redis://:[REDACTED]@db.example:6379/0"),
    ("postgres://app:Summer-2024@db.example.com/app", "postgres://app:[REDACTED]@db.example.com/app"),
    ("https://deploy:pass.word9@git.example.net/r.git", "https://deploy:[REDACTED]@git.example.net/r.git"),
    ("amqp://guest:pa+ss2024@mq.example.com/vhost", "amqp://guest:[REDACTED]@mq.example.com/vhost"),
    ("postgres://app:p%40ssw0rd@db.example.com/app", "postgres://app:[REDACTED]@db.example.com/app"),
    ("mongodb+srv://app:Pa$$-w0rd@cluster.example.net/db", "mongodb+srv://app:[REDACTED]@cluster.example.net/db"),
    # a private block that opens inside userinfo is withheld whole, not cut at its "@"
    (
        "https://deploy:<private>pw@git.example/r and the code 4471</private> ok",
        "https://deploy:[REDACTED] ok",
    ),
    # webhook and provider tokens: Slack, Telegram, Discord, Twilio, Mailchimp, Azure
    (
        tok("hook https://hooks.slack.com/services/", "T0ABCDEFG/B0ABCDEFG/aBcDeFgHiJkLmNoPqRsTuVwX set"),
        "hook https://hooks.slack.com/services/[REDACTED] set",
    ),
    (tok("bot 123456789:", "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1 set"), "bot [REDACTED] set"),
    (
        tok("https://api.telegram.org/bot123456789:", "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1/sendMessage"),
        "https://api.telegram.org/bot[REDACTED]/sendMessage",
    ),
    (tok("discord MTk4NjIyNDgzNDcxOTI1MjQ4", ".Cl2FMQ.ZnCjm1XVW7vRze4b7Cq4se7kKWs ok"), "discord [REDACTED] ok"),
    (tok("twilio SK", "0123456789abcdef0123456789abcdef ok"), "twilio [REDACTED] ok"),
    (tok("mailchimp 0123456789abcdef0123456789abcdef", "-us12 ok"), "mailchimp [REDACTED] ok"),
    (
        tok("AccountName=acct;AccountKey=", "AbCdEfGhIjKlMnOp+/QrStUvWxYz0123456789==;EndpointSuffix=x"),
        "AccountName=acct;AccountKey=[REDACTED];EndpointSuffix=x",
    ),
    # Docker and Square tokens
    (tok("docker dckr_pat_", "AbCdEfGhIjKlMnOpQrStUvWxYz0 ok"), "docker [REDACTED] ok"),
    (tok("square sq0atp-", "AbCdEfGhIjKlMnOpQrStUv ok"), "square [REDACTED] ok"),
    # long mixed-case runs with a digit and no "=" padding: npm, Tailscale and unprefixed keys
    (tok("publish with npm_", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789 ok"), "publish with [REDACTED] ok"),
    (tok("join with tskey-auth-", "kAbC1dEfG2CNTRL-aBcDeFgHiJkLmNoPqRsTuVwXyZ012345 ok"), "join with [REDACTED] ok"),
    (tok("peer aBcDeFgHiJkLmNoPqRsT", "uVwXyZ0123456789aBcDeFg ok"), "peer [REDACTED] ok"),
    # backticks of inline code do not count toward a keyword value's length
    ("set `AUTH_TOKEN: abcdef123` here", "set `AUTH_TOKEN: [REDACTED] here"),
    ("set `password=hunter2x` here", "set `password=[REDACTED] here"),
    ("password=ab`cdefgh ok", "password=[REDACTED] ok"),
    # a value that starts with "/" but is not a lower-case path
    ("password=/Hunter2Secret ok", "password=[REDACTED] ok"),
    ("DB_PASS=/x9#kQ!2 ok", "DB_PASS=[REDACTED] ok"),
    ("token: /abc/def$ghi ok", "token: [REDACTED] ok"),
    # a single segment after "/" is not taken for a path
    ("passwd=/hunter2x ok", "passwd=[REDACTED] ok"),
    # a path with a digit in a segment, a suffix that is no mount mode, upper case
    (tok("api_key=/v1/keys/", "9c4e1a7f3b2d8e6c0a5f1b9d7e3c2a4f ok"), "api_key=[REDACTED] ok"),
    ("password=/hunter2/x ok", "password=[REDACTED] ok"),
    ("password=/x/y:secretpw ok", "password=[REDACTED] ok"),
    ("password=/Hunter/Secret ok", "password=[REDACTED] ok"),
    ('docker run --rm -v "$PWD":/workspace image', 'docker run --rm -v "$PWD":[REDACTED] image'),
]


SK_KEYS = [
    # an OpenAI project key: a long base64url tail that holds "-" and "_"
    tok(
        "sk-proj-",
        "6StFQB9IUniTSz5G6Bo_LXbdiyHWVYacNGgk1pl5lv9Ei4ZTyF8YUis4rlor9jzs_dyjZfCzXBlI6GZ7qN12fyDi-iBdC-",
        "pWoLbkx8AzGllWJvwyN5m9flmZUsajRQkzdouBHdB5Pz1IuEfpwvPRrJ2lzru5",
    ),
    tok(
        "sk-ant-api03-",
        "pQyMoBbv5BLAJq8U_wlE6KgnlG0fIv51yFBL90CCtMdzHP_",
        "hto2WEzvxO7tyOVQmIOW92rOokU5V4U_QB0Tc68Q-Y2jzJAA",
    ),
    # separators often enough that no run reaches 20 characters
    tok(
        "sk-ant-api03-",
        "pQyMoBbv5BLAJq8U_wlE6KgnlG0-fIv51yFBL9_0CCtMdzHP_",
        "hto2WEzvx-O7tyOVQmIOW9_2rOokU5V4U_QB0Tc68Q-Y2jzJAA",
    ),
    # an older key: 48 alphanumerics, with or without a digit
    tok("sk-", "l8wAqL5Gp5O9Atr9YDNyxzWhhBvokMvHqYzVrqQIk6kefbvX"),
    tok("sk-", "wGQmPAxbycvKSinMIkWYTuZOodakZwyHtIogwrOwcmeduZuZ"),
    # upper case alone: no long run and no long segment with a digit
    tok("sk-", "AbCdEfG-hIjKlMn_OpQrStU"),
    # lower-case hex groups: a Langfuse key, a UUID and 16 hex digits
    tok("sk-lf-", "3f2a9c1e-7b4d-4e8a-9f06-c5d1e2b3a4f7"),
    tok("sk-", "8e1b4c7a-2d5f-4a9e-b3c6-0f7e1d2a5b9c"),
    tok("sk-", "4f9a2c7e1b8d3a06"),
    # a segment of exactly eight with a digit
    tok("sk-", "3f2a9c1e-7b4d0e8a-9f06c5d1"),
    # a long lower-case run alone
    tok("sk-", "qwhzkxvbnmtrplsdfgjyacue"),
]


@pytest.mark.parametrize("key", SK_KEYS)
def test_sk_keys_are_masked(key: str) -> None:
    assert scrub(f"key {key} ok", []) == "key [REDACTED] ok"


ORDINARY_TEXT = [
    # Signal K topic keys and branch names start with "sk-"
    "sk-charts-v2-resources-provider-conflict",
    "learning/sk-alerts-plugin-raise-vs-delta-ingress",
    "fix/sk-tls-memory-footprint",
    # GitHub Actions permissions, in inline code and in a workflow
    "grant `id-token: write` to the job",
    "permissions:\n  id-token: write\n  contents: read",
    # a sudoers rule: NOPASSWD is a tag, and the command a path
    "deploy ALL=(root) NOPASSWD: /usr/bin/systemctl",
    "`deploy ALL=(root) NOPASSWD:/usr/bin/systemctl restart app`",
    # docker volume mounts from $PWD to a path of two or more segments
    'docker run --rm -v "$PWD":/srv/work image',
    'docker run --rm -v "$PWD":/srv/work:ro image',
    'docker run --rm -v "$PWD":/srv/work:rw image',
    'podman run --rm -v "$PWD":/srv/work:z image',
    'podman run --rm -v "$PWD":/srv/work:Z image',
]


@pytest.mark.parametrize("text", ORDINARY_TEXT)
def test_ordinary_text_survives_scrub(text: str) -> None:
    assert scrub(text, []) == text


@pytest.mark.parametrize(("given", "expected"), MUST_REDACT)
def test_secrets_are_masked(given: str, expected: str) -> None:
    assert mask(given) == expected


MUST_SURVIVE = [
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
    "aws fix\nfa79beb7c36aba266e35bceacd5b60cc50694010",
    "aws fix\n  - `fa79beb7c36aba266e35bceacd5b60cc50694010`",
    "secret rotation:\n```\nfa79beb7c36aba266e35bceacd5b60cc50694010\n```",
    # a keyword two lines up is too far away to vouch for a 40-character run;
    # only a code fence line may sit in between
    tok("the aws key\n\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"),
    tok("the aws key\nis below\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"),
    tok("the aws key\n```\n\nwJalrXUtnFEMI/", "K7MDENG/bPxRfiCYEXAMPLEKEY"),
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
    "fixed in fa79beb",
    "digest 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "session 123e4567-e89b-12d3-a456-426614174000",
    "ID 123E4567-E89B-12D3-A456-426614174000",
    "http://db.example:8080/status",
    "https://my-boat.local:3443/x",
    "postgres://user@db.example:5432/app",
    "route via 203.0.113.5/24",
    "listen on [2001:db8::2]:443",
    "PublicKey = yAnz5TF+lXXJte14tji3zlMNq+hd2rYUIgJBgB3fBmk=",
    "peer aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789aBcDeFg=",
    "md5 0123456789abcdef0123456789abcdef-used here",
    "bypass=enabled",
    "compass=northwest",
    "--pass-through=always",
    "x => y",
    "tokens.map(token => token.trim())",
    'Error::InvalidToken => write!(f, "invalid token"),',
    "tokens[0] = first_token",
    "x[token] == y",
    "if (password == expected)",
    "max_tokens := 4096",
    "cache[token] = user_session",
    "[api-key]: https://docs.example.com/api-keys",
    "tokens.map(token=>token.trim())",
    # email addresses, and the user@host shapes an email rule would take for one
    "mail alice.b+x@example.com now",
    "wrote to alice@corp.example today",
    "ssh deploy@build.example.com",
    "https://first.last@host.example.com/x",
    "mailto:alice@example.com",
    # a URL with no path does not reach across quotes to a later "@"
    '{"url":"https://example.com","email":"bob@example.com"}',
    "{'url':'https://example.com','email':'bob@example.com'}",
]


@pytest.mark.parametrize("text", MUST_SURVIVE)
def test_hosts_addresses_and_identifiers_stay(text: str) -> None:
    assert mask(text) == text


def test_ssh_config_is_never_read(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = work / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host my-boat\n    HostName nas.corp.example\n")
    monkeypatch.setenv("HOME", str(home))
    assert mask("deployed to my-boat, nas.corp.example is up") == "deployed to my-boat, nas.corp.example is up"


ACME = [re.compile(r"(?i)acme corp"), re.compile(r"ACME-\d+")]


def test_never_store_text_is_withheld() -> None:
    assert withhold("Visited ACME Corp about ACME-42 today", ACME) == "Visited [withheld] about [withheld] today"


def test_without_never_store_patterns_nothing_changes() -> None:
    text = "  Visited ACME Corp, token=abcdef123  \n"
    assert withhold(text, []) == text


def test_scrub_masks_and_withholds() -> None:
    assert scrub("ACME-42 token=abcdef123 at my-boat.local", ACME) == "[withheld] token=[REDACTED] at my-boat.local"
    assert scrub("PGPASSWORD=s3cretvalue psql", []) == "PGPASSWORD=[REDACTED] psql"


def test_a_never_store_match_inside_a_token_leaves_it_masked_whole() -> None:
    token = tok("ghp_", "abcdACMEfghijklmnopqrstuvwxyz0123")
    assert scrub(f"push with {token} ok", [re.compile("ACME")]) == "push with [REDACTED] ok"
