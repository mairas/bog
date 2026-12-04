from __future__ import annotations

import re
from pathlib import Path

import pytest

from bog.config import Config, ConfigError, Models, Recall, Umbrella, default_path, load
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
old-name = "my-handle/new-name"
"other-org/renamed" = "other-org/current"

[engram.projects]
widget = "repo:example-org/widget"
"client-a-portal" = "umbrella:client-a"

[recall]
mode = "sync"
queries = false
pick = true
requery_every = 3
requery_max = 4
cap = 7
budget_tokens = 600
floor = -1.5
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
        pick=False,
        requery_every=None,
        requery_max=2,
        cap=5,
        budget_tokens=500,
        floor=None,
    )
    assert (config.never_store, config.umbrellas, dict(config.aliases)) == ((), (), {})
    assert dict(config.engram_projects) == {}
    assert config.remote == "origin"


def test_every_setting_is_read(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    config = load(write(work, FULL))
    assert config.models == Models("claude-summary-test", "claude-recall-test", "claude-extract-test")
    assert [p.pattern for p in config.never_store] == ["(?i)acme corp", "ACME-[0-9]+"]
    assert config.umbrellas == (
        Umbrella("acme", (work / "home" / "work" / "acme", Path("/srv/acme")), ("acme-corp",)),
        Umbrella("hobby", (), ("my-handle",)),
    )
    assert dict(config.aliases) == {"old-name": "my-handle/new-name", "other-org/renamed": "other-org/current"}
    assert config.recall == Recall("sync", False, True, 3, 4, 7, 600, -1.5)
    assert config.remote == "upstream"
    assert dict(config.engram_projects) == {"widget": "repo:example-org/widget", "client-a-portal": "umbrella:client-a"}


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
        ("[aliases]\nold = 1\n", "aliases.old must be a non-empty string"),
        ('[aliases]\nold = "https://git.example/o/n"\n', "aliases.old must be [<owner>/]<name>"),
        ('[aliases]\nold = "a/b/c"\n', "aliases.old must be [<owner>/]<name>"),
        ('[aliases]\n"a b" = "o/n"\n', "alias 'a b' must be [<owner>/]<name>"),
        ("remote = 1\n", "remote must be a non-empty string"),
        ("[engram]\nproject = 1\n", "unknown key engram.project"),
        ("engram = 1\n", "engram must be a table"),
        ("[engram.projects]\nwidget = 1\n", "engram.projects.widget must be a non-empty string"),
        (
            '[engram.projects]\nwidget = "example-org/widget"\n',
            "engram.projects.widget must be a scope: repo:[<owner>/]<name>",
        ),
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
    ],
)
def test_an_invalid_setting_is_refused_with_its_key(work: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match="^" + re.escape(f"{work / 'config.toml'}: ")) as raised:
        load(write(work, text))
    assert message in str(raised.value)


def test_an_alias_chain_resolves_to_its_last_identity(work: Path) -> None:
    text = '[aliases]\nfirst = "example-org/second"\n"example-org/second" = "example-org/third"\n'
    text += '"example-org/third" = "example-org/current"\n'
    assert dict(load(write(work, text)).aliases) == {
        "first": "example-org/current",
        "example-org/second": "example-org/current",
        "example-org/third": "example-org/current",
    }


def test_alias_keys_are_casefolded_and_targets_kept_as_written(work: Path) -> None:
    text = '[aliases]\n"Example-Org/Old" = "Example-Org/Mid"\n"example-org/mid" = "Example-Org/New"\n'
    assert dict(load(write(work, text)).aliases) == {
        "example-org/old": "Example-Org/New",
        "example-org/mid": "Example-Org/New",
    }


@pytest.mark.parametrize(
    ("text", "cycle"),
    [
        ('[aliases]\nwidget = "widget"\n', "widget -> widget"),
        ('[aliases]\nWidget = "widget"\n', "widget -> widget"),
        ('[aliases]\nfirst = "o/second"\n"o/second" = "first"\n', "first -> o/second -> first"),
        ('[aliases]\nentry = "o/a"\n"o/a" = "o/b"\n"o/b" = "o/a"\n', "o/a -> o/b -> o/a"),
    ],
)
def test_an_alias_cycle_is_refused(work: Path, text: str, cycle: str) -> None:
    with pytest.raises(ConfigError) as raised:
        load(write(work, text))
    assert str(raised.value) == f"{work / 'config.toml'}: aliases form a cycle: {cycle}"


def test_alias_keys_that_differ_only_in_case_are_refused(work: Path) -> None:
    with pytest.raises(ConfigError) as raised:
        load(write(work, '[aliases]\n"Org/old" = "org/a"\n"org/old" = "org/b"\n'))
    assert str(raised.value) == f"{work / 'config.toml'}: alias 'org/old' is given twice"
