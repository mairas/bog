from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bog.config import Config, ConfigError, Extract, Models, Recall, Retention, Sweep, Umbrella, default_path, load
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

[recall]
mode = "sync"
queries = false
pick = true
requery_every = 3
requery_max = 4
cap = 7
budget_tokens = 600
floor = -1.5
subagents = ["general-purpose", "Explore"]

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
live = true

[retention]
session_hours = 48
log_days = 30
"""


def write(work: Path, text: str) -> Path:
    path = work / "config.toml"
    path.write_text(text)
    return path


def test_a_missing_file_is_the_defaults(work: Path) -> None:
    config = load(work / "absent.toml")
    assert config == Config()
    assert config.models == Models(summary="haiku", recall="haiku", extract="haiku")
    assert config.recall == Recall(
        mode="worker",
        queries=True,
        pick=True,
        requery_every=3,
        requery_max=2,
        cap=5,
        budget_tokens=500,
        floor=None,
        subagents=("general-purpose",),
    )
    assert (config.never_store, config.umbrellas) == ((), ())
    assert config.remote == "origin"
    assert config.sweep == Sweep(since=None, quiet_minutes=30, every_minutes=15, cap=20)
    assert config.extract == Extract(skip_tools=(), quiet_minutes=30, span_chars=200_000, span_minutes=240, live=True)
    assert config.retention == Retention(session_hours=24, log_days=365)


def test_live_capture_can_be_turned_off(work: Path) -> None:
    assert load(write(work, "[extract]\nlive = false\n")).extract == Extract(live=False)


def test_mid_turn_requery_can_be_turned_off(work: Path) -> None:
    assert load(write(work, "[recall]\nrequery_every = 0\n")).recall == Recall(requery_every=None)


def test_subagent_recall_can_be_turned_off(work: Path) -> None:
    assert load(write(work, "[recall]\nsubagents = []\n")).recall == Recall(subagents=())


def test_every_setting_is_read(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    config = load(write(work, FULL))
    assert config.models == Models("claude-summary-test", "claude-recall-test", "claude-extract-test")
    assert [p.pattern for p in config.never_store] == ["(?i)acme corp", "ACME-[0-9]+"]
    assert config.umbrellas == (
        Umbrella("acme", (work / "home" / "work" / "acme", Path("/srv/acme")), ("acme-corp",)),
        Umbrella("hobby", (), ("my-handle",)),
    )
    assert config.recall == Recall("sync", False, True, 3, 4, 7, 600, -1.5, ("general-purpose", "Explore"))
    assert config.remote == "upstream"
    assert config.sweep == Sweep(datetime(2026, 3, 1, 9, 0, tzinfo=UTC), 45, 10, 8)
    assert config.extract == Extract(("mcp__notes__*", "WebSearch"), 20, 50_000, 90, live=True)
    assert config.retention == Retention(session_hours=48, log_days=30)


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
        ('[aliases]\n"repo:old" = "repo:o/n"\n', "unknown key aliases"),
        ("remote = 1\n", "remote must be a non-empty string"),
        ('remote = ""\n', "remote must be a non-empty string"),
        ('[recall]\nmode = "async"\n', "recall.mode must be one of worker, sync"),
        ('[recall]\nqueries = "yes"\n', "recall.queries must be true or false"),
        ("[recall]\ncap = 0\n", "recall.cap must be a positive integer"),
        ('[recall]\ncap = "5"\n', "recall.cap must be a positive integer"),
        ("[recall]\ncap = true\n", "recall.cap must be a positive integer"),
        ("[recall]\nrequery_every = -1\n", "recall.requery_every must be a positive integer, or 0 for off"),
        ("[recall]\nrequery_every = false\n", "recall.requery_every must be a positive integer, or 0 for off"),
        ("[recall]\nrequery_every = 0.0\n", "recall.requery_every must be a positive integer, or 0 for off"),
        ('[recall]\nfloor = "low"\n', "recall.floor must be a number"),
        ("[recall]\nfloor = nan\n", "recall.floor must be a number"),
        ("[recall]\nfloor = -inf\n", "recall.floor must be a number"),
        ('[recall]\nsubagents = "general-purpose"\n', "recall.subagents must be a list of non-empty strings"),
        ('[recall]\nsubagents = [""]\n', "recall.subagents must be a list of non-empty strings"),
        ("[recall]\nsubagents = [1]\n", "recall.subagents must be a list of non-empty strings"),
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
        ('[extract]\nlive = "yes"\n', "extract.live must be true or false"),
        ("extract = 1\n", "extract must be a table"),
        ("[retention]\nsession_hours = 0\n", "retention.session_hours must be a positive integer"),
        ("[retention]\nsession_hours = 1.5\n", "retention.session_hours must be a positive integer"),
        ("[retention]\nlog_days = 0\n", "retention.log_days must be a positive integer"),
        ("[retention]\nkeep = 3\n", "unknown key retention.keep"),
        ("retention = 1\n", "retention must be a table"),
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
