from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bog.config import Config, ConfigError, Extract, Models, Recall, Sweep, Umbrella, default_path, load
from bog.mask import scrub

FULL = """
never_store = ["(?i)acme corp", "ACME-[0-9]+"]
remote = "upstream"

[models]
summary = "claude-summary-test"
recall = "claude-recall-test"
extract = "claude-extract-test"

[umbrellas.acme]
paths = ["~/work/acme", "/srv/acme"]
owners = ["acme-corp"]

[umbrellas.hobby]
owners = ["my-handle"]

[aliases]
"repo:old-name" = "repo:my-handle/new-name"
"repo:other-org/renamed" = "repo:other-org/current"
"dir:~/w/Old Name" = "repo:my-handle/new-name"

[recall]
mode = "sync"
queries = false
pick = true
requery_every = 3
requery_max = 4
cap = 7
budget_tokens = 600
floor = -1.5

[sweep]
since = 2026-03-01T11:00:00+02:00
quiet_minutes = 45
every_minutes = 10
cap = 8

[extract]
skip_tools = ["mcp__notes__*", "WebSearch"]
quiet_minutes = 20
span_chars = 50000
span_minutes = 90
"""


def write(work: Path, text: str) -> Path:
    path = work / "config.toml"
    path.write_text(text)
    return path


def test_a_missing_file_is_the_defaults(work: Path) -> None:
    config = load(work / "absent.toml")
    assert config == Config()
    assert config.models == Models(summary="haiku", recall="haiku", extract="sonnet")
    assert config.recall == Recall(
        mode="worker",
        queries=True,
        pick=True,
        requery_every=None,
        requery_max=2,
        cap=5,
        budget_tokens=500,
        floor=None,
    )
    assert (config.never_store, config.umbrellas, dict(config.aliases)) == ((), (), {})
    assert config.remote == "origin"
    assert config.sweep == Sweep(since=None, quiet_minutes=30, every_minutes=15, cap=20)
    assert config.extract == Extract(skip_tools=(), quiet_minutes=30, span_chars=200_000, span_minutes=240)


def test_every_setting_is_read(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    config = load(write(work, FULL))
    assert config.models == Models("claude-summary-test", "claude-recall-test", "claude-extract-test")
    assert [p.pattern for p in config.never_store] == ["(?i)acme corp", "ACME-[0-9]+"]
    assert config.umbrellas == (
        Umbrella("acme", (work / "home" / "work" / "acme", Path("/srv/acme")), ("acme-corp",)),
        Umbrella("hobby", (), ("my-handle",)),
    )
    assert dict(config.aliases) == {
        "repo:old-name": "repo:my-handle/new-name",
        "repo:other-org/renamed": "repo:other-org/current",
        "dir:~/w/old name": "repo:my-handle/new-name",
    }
    assert config.recall == Recall("sync", False, True, 3, 4, 7, 600, -1.5)
    assert config.remote == "upstream"
    assert config.sweep == Sweep(datetime(2026, 3, 1, 9, 0, tzinfo=UTC), 45, 10, 8)
    assert config.extract == Extract(("mcp__notes__*", "WebSearch"), 20, 50_000, 90)


def test_a_partial_file_keeps_the_other_defaults(work: Path) -> None:
    config = load(write(work, '[models]\nrecall = "claude-recall-test"\n\n[recall]\nfloor = 2\n'))
    assert config.models == Models(recall="claude-recall-test")
    assert config.recall == Recall(floor=2.0)
    assert isinstance(config.recall.floor, float)


def test_the_default_path_is_under_home(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work))
    assert default_path() == work / ".bog" / "config.toml"


def test_configured_never_store_patterns_are_withheld_on_write(work: Path) -> None:
    config = load(write(work, FULL))
    assert scrub("Met ACME Corp about ACME-7, token=abcdef123", config.never_store) == (
        "Met [withheld] about [withheld], token=[REDACTED]"
    )
    unconfigured = load(work / "absent.toml")
    assert scrub("Met ACME Corp about ACME-7", unconfigured.never_store) == "Met ACME Corp about ACME-7"


def test_a_double_quoted_word_boundary_is_refused(work: Path) -> None:
    # In a double-quoted TOML string \b is a backspace: the pattern would never match.
    with pytest.raises(ConfigError) as raised:
        load(write(work, 'never_store = ["(?i)\\bacme\\b"]\n'))
    assert "never_store[0]" in str(raised.value)
    assert "single-quoted TOML literal string" in str(raised.value)


def test_a_file_that_is_not_utf8_is_refused_with_its_name(work: Path) -> None:
    path = work / "config.toml"
    path.write_bytes(b'never_store = ["caf\xe9"]\n')
    with pytest.raises(ConfigError, match="^" + re.escape(f"{path}: ")):
        load(path)


def test_a_directory_at_the_config_path_is_refused_with_its_name(work: Path) -> None:
    path = work / "config.toml"
    path.mkdir()
    with pytest.raises(ConfigError, match="^" + re.escape(f"{path}: ")):
        load(path)


def test_a_symlink_to_a_missing_file_is_refused_with_its_name(work: Path) -> None:
    path = work / "config.toml"
    path.symlink_to(work / "dotfiles" / "config.toml")
    with pytest.raises(ConfigError, match="^" + re.escape(f"{path}: ")):
        load(path)


def test_a_single_quoted_pattern_keeps_its_backslashes(work: Path) -> None:
    config = load(write(work, "never_store = ['(?i)\\bacme\\b']\n"))
    assert scrub("Met Acme, not Acmeville", config.never_store) == "Met [withheld], not Acmeville"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[models\n", "config.toml: invalid TOML"),
        ("colour = 1\n", "unknown key colour"),
        ("[recall]\ncapp = 3\n", "unknown key recall.capp"),
        ("[models]\nrecall = 3\n", "models.recall must be a non-empty string"),
        ('[models]\nrecall = ""\n', "models.recall must be a non-empty string"),
        ("models = 3\n", "models must be a table"),
        ('never_store = "x"\n', "never_store must be a list of non-empty strings"),
        ("never_store = [1]\n", "never_store must be a list of non-empty strings"),
        ('never_store = ["("]\n', "never_store[0] is not a valid pattern"),
        ('never_store = ["x", "a*"]\n', "never_store[1] matches empty text"),
        ('[umbrellas.acme]\npaths = ["work/acme"]\n', "umbrellas.acme.paths must be absolute: work/acme"),
        (
            '[umbrellas.acme]\npaths = ["~nosuchuserxyz/acme"]\n',
            "umbrellas.acme.paths cannot expand ~nosuchuserxyz/acme",
        ),
        ("[umbrellas.acme]\n", "umbrellas.acme needs paths or owners"),
        ('[umbrellas."two words"]\nowners = ["x"]\n', "umbrella name 'two words'"),
        ('[umbrellas.acme]\nowners = "acme-corp"\n', "umbrellas.acme.owners must be a list of non-empty strings"),
        ('[aliases]\n"repo:old" = 1\n', "aliases.repo:old must be a non-empty string"),
        ('[aliases]\n"repo:old" = "repo:https://git.example/o/n"\n', "aliases.repo:old must be repo:"),
        ('[aliases]\n"repo:old" = "repo:a/b/c"\n', "aliases.repo:old must be repo:[<owner>/]<name> or dir:~/<path>"),
        ('[aliases]\n"repo:a b" = "repo:o/n"\n', "alias 'repo:a b' must be repo:[<owner>/]<name> or dir:~/<path>"),
        ('[aliases]\n"umbrella:a" = "repo:o/n"\n', "alias 'umbrella:a' must be repo:"),
        ('[aliases]\n"repo:old" = "lang:python"\n', "aliases.repo:old must be repo:"),
        ('[aliases]\n"REPO:old" = "repo:o/n"\n', "alias 'REPO:old' must be repo:"),
        ('[aliases]\n"dir:~/w/../x" = "repo:o/n"\n', "alias 'dir:~/w/../x' must be dir:~/<path> with no trailing"),
        ('[aliases]\n"dir:/srv/x" = "repo:o/n"\n', "alias 'dir:/srv/x' must be dir:~/<path> with no trailing"),
        (
            '[aliases]\n"repo:old" = "dir:~/w/x/"\n',
            "aliases.repo:old must be dir:~/<path> with no trailing slash, no empty, '.' or '..' segment",
        ),
        ('[aliases]\nold = "repo:o/n"\n', "alias 'old' must be a full scope: write it as repo:old"),
        ('[aliases]\n"o/old" = "repo:o/n"\n', "alias 'o/old' must be a full scope: write it as repo:o/old"),
        ('[aliases]\n"repo:old" = "o/new"\n', "aliases.repo:old must be a full scope: write it as repo:o/new"),
        ("remote = 1\n", "remote must be a non-empty string"),
        ('remote = ""\n', "remote must be a non-empty string"),
        ('[recall]\nmode = "async"\n', "recall.mode must be one of worker, sync"),
        ('[recall]\nqueries = "yes"\n', "recall.queries must be true or false"),
        ("[recall]\ncap = 0\n", "recall.cap must be a positive integer"),
        ('[recall]\ncap = "5"\n', "recall.cap must be a positive integer"),
        ("[recall]\ncap = true\n", "recall.cap must be a positive integer"),
        ("[recall]\nrequery_every = -1\n", "recall.requery_every must be a positive integer"),
        ('[recall]\nfloor = "low"\n', "recall.floor must be a number"),
        ("[recall]\nfloor = nan\n", "recall.floor must be a number"),
        ("[recall]\nfloor = -inf\n", "recall.floor must be a number"),
        ("[sweep]\nsince = 2026-03-01T09:00:00\n", "sweep.since must be a date and time with an offset"),
        ("[sweep]\nsince = 2026-03-01\n", "sweep.since must be a date and time with an offset"),
        ('[sweep]\nsince = "2026-03-01T09:00:00Z"\n', "sweep.since must be a date and time with an offset"),
        ("[sweep]\nquiet_minutes = 0\n", "sweep.quiet_minutes must be a positive integer"),
        ("[sweep]\nevery_minutes = 1.5\n", "sweep.every_minutes must be a positive integer"),
        ("[sweep]\ncap = -1\n", "sweep.cap must be a positive integer"),
        ("[sweep]\nlimit = 3\n", "unknown key sweep.limit"),
        ('[extract]\nskip_tools = "WebSearch"\n', "extract.skip_tools must be a list of non-empty strings"),
        ('[extract]\nskip_tools = [""]\n', "extract.skip_tools must be a list of non-empty strings"),
        ("[extract]\nquiet_minutes = 0\n", "extract.quiet_minutes must be a positive integer"),
        ("[extract]\nspan_chars = 1.5\n", "extract.span_chars must be a positive integer"),
        ("[extract]\nspan_minutes = -1\n", "extract.span_minutes must be a positive integer"),
        ("[extract]\nskip = []\n", "unknown key extract.skip"),
        ("extract = 1\n", "extract must be a table"),
    ],
)
def test_an_invalid_setting_is_refused_with_its_key(work: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match="^" + re.escape(f"{work / 'config.toml'}: ")) as raised:
        load(write(work, text))
    assert message in str(raised.value)


def test_a_pattern_that_matches_empty_text_is_named_by_index_not_quoted(work: Path) -> None:
    with pytest.raises(ConfigError) as raised:
        load(write(work, "never_store = ['harbour-ledger|']\n"))
    assert "never_store[0]" in str(raised.value) and "harbour-ledger" not in str(raised.value)


def test_an_umbrella_name_may_hold_non_ascii_letters_and_is_read_composed(work: Path) -> None:
    text = '[umbrellas."sa\u0308a\u0308nto\u0308toimikunta"]\nowners = ["yhdistys"]\n'
    assert load(write(work, text)).umbrellas == (Umbrella("sääntötoimikunta", (), ("yhdistys",)),)


def test_an_alias_chain_resolves_to_its_last_scope(work: Path) -> None:
    text = '[aliases]\n"dir:~/w/first" = "repo:example-org/second"\n'
    text += '"repo:example-org/second" = "dir:~/w/third"\n"dir:~/w/third" = "repo:example-org/current"\n'
    assert dict(load(write(work, text)).aliases) == {
        "dir:~/w/first": "repo:example-org/current",
        "repo:example-org/second": "repo:example-org/current",
        "dir:~/w/third": "repo:example-org/current",
    }


def test_alias_keys_are_casefolded_and_targets_kept_as_written(work: Path) -> None:
    text = '[aliases]\n"repo:Example-Org/Old" = "repo:Example-Org/Mid"\n'
    text += '"repo:example-org/mid" = "repo:Example-Org/New"\n'
    assert dict(load(write(work, text)).aliases) == {
        "repo:example-org/old": "repo:Example-Org/New",
        "repo:example-org/mid": "repo:Example-Org/New",
    }


def test_alias_scopes_are_read_composed(work: Path) -> None:
    text = '[aliases]\n"dir:~/w/sa\u0308a\u0308nto\u0308" = "repo:yhdistys/sa\u0308a\u0308nto\u0308"\n'
    assert dict(load(write(work, text)).aliases) == {"dir:~/w/sääntö": "repo:yhdistys/sääntö"}


def test_a_credential_shaped_alias_is_refused_without_echoing_it(work: Path) -> None:
    password = "hunter" + "22"
    with pytest.raises(ConfigError) as raised:
        load(write(work, f'[aliases]\n"repo:old" = "dir:~/w/password={password}"\n'))
    assert "aliases.repo:old must be dir:~/<path>" in str(raised.value)
    assert password not in str(raised.value)


@pytest.mark.parametrize("side", ["key", "value"])
def test_the_full_scope_hint_for_a_token_shaped_alias_is_masked(work: Path, side: str) -> None:
    token = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    text = f'[aliases]\n"{token}" = "repo:o/n"\n' if side == "key" else f'[aliases]\n"repo:old" = "{token}"\n'
    with pytest.raises(ConfigError) as raised:
        load(write(work, text))
    assert "must be a full scope: write it as repo:" in str(raised.value)
    assert token not in str(raised.value)


@pytest.mark.parametrize(
    ("text", "cycle"),
    [
        ('[aliases]\n"repo:widget" = "repo:widget"\n', "repo:widget -> repo:widget"),
        ('[aliases]\n"repo:Widget" = "repo:widget"\n', "repo:widget -> repo:widget"),
        ('[aliases]\n"dir:~/w/x" = "repo:o/x"\n"repo:o/x" = "dir:~/W/X"\n', "dir:~/w/x -> repo:o/x -> dir:~/w/x"),
        (
            '[aliases]\n"repo:entry" = "repo:o/a"\n"repo:o/a" = "repo:o/b"\n"repo:o/b" = "repo:o/a"\n',
            "repo:o/a -> repo:o/b -> repo:o/a",
        ),
    ],
)
def test_an_alias_cycle_is_refused(work: Path, text: str, cycle: str) -> None:
    with pytest.raises(ConfigError) as raised:
        load(write(work, text))
    assert str(raised.value) == f"{work / 'config.toml'}: aliases form a cycle: {cycle}"


def test_alias_keys_that_differ_only_in_case_are_refused(work: Path) -> None:
    with pytest.raises(ConfigError) as raised:
        load(write(work, '[aliases]\n"repo:Org/old" = "repo:org/a"\n"repo:org/old" = "repo:org/b"\n'))
    assert str(raised.value) == f"{work / 'config.toml'}: alias 'repo:org/old' is given twice"
