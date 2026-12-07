from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest
import yaml

from bog.store import files
from bog.store.files import Memory, MemoryFileError, filename, format_time, parse, render

T = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def memory(**changes: object) -> Memory:
    base = Memory(
        id=10412,
        kind="learning",
        title="uv run pytest can use another checkout's venv",
        summary="In a fresh worktree run the project's own interpreter",
        created=T,
        written_at=T + timedelta(days=3),
        source={"type": "explicit"},
        scope=("tool:uv", "lang:python"),
        tags=("pytest", "worktree"),
        body="The lesson.\n\nWhy it mattered.",
    )
    return replace(base, **changes)


def test_a_memory_round_trips() -> None:
    m = memory()
    assert parse(render(m)) == m


def test_the_file_is_frontmatter_then_the_body() -> None:
    text = render(memory())
    assert text.startswith("---\nid: 10412\nkind: learning\ntitle: ")
    head, body = text.split("\n---\n", 1)
    assert body == "The lesson.\n\nWhy it mattered.\n"
    assert "created: '2026-03-10T12:00:00Z'" in head, "timestamps are quoted ISO strings"
    assert "superseded_by: ''" in head, "empty optional fields are written"


def test_an_ordinary_memory_is_written_exactly() -> None:
    assert render(memory()) == (
        "---\nid: 10412\nkind: learning\ntitle: uv run pytest can use another checkout's venv\n"
        "summary: In a fresh worktree run the project's own interpreter\n"
        "scope: ['tool:uv', 'lang:python']\ntags: [pytest, worktree]\nstatus: ''\n"
        "created: '2026-03-10T12:00:00Z'\nwritten_at: '2026-03-13T12:00:00Z'\ninvalidated_at: ''\n"
        "supersedes: []\nsuperseded_by: ''\ncontradicts: []\nsource: {type: explicit}\n"
        "---\nThe lesson.\n\nWhy it mattered.\n"
    )


@pytest.mark.parametrize("loader", [files.LOADER, yaml.BaseLoader])
def test_a_next_line_character_round_trips_in_every_field(loader: type[yaml.BaseLoader]) -> None:
    # PyYAML folds a raw U+0085 inside a single-quoted scalar to a space.
    value = "mojibake t\u0085x"
    m = memory(title=value, summary=value, tags=("a", value), source={"type": "explicit", "note": value})
    assert parse(render(m)) == m
    head = yaml.load(render(m).split("---\n")[1], Loader=loader)
    assert (head["title"], head["summary"], head["tags"], head["source"]["note"]) == (value, value, ["a", value], value)


@pytest.mark.parametrize(
    "value", ["no", "0123", "1.10", "12:30:45", "fix: the bug", "yes", "null", "~", "2026-03-10", "a\n---\nb", "---"]
)
def test_yaml_lookalike_values_round_trip_unchanged(value: str) -> None:
    m = memory(title=value, summary=value, tags=(value,), body=value)
    back = parse(render(m))
    assert (back.title, back.summary, back.tags, back.body) == (value, value, (value,), value)


def test_supersession_fields_round_trip() -> None:
    m = memory(superseded_by=10413, invalidated_at=T + timedelta(hours=1), supersedes=(7, 9), contradicts=(11,))
    assert parse(render(m)) == m


def test_sub_second_times_keep_their_microseconds() -> None:
    m = memory(created=T + timedelta(microseconds=1500))
    assert parse(render(m)).created == T + timedelta(microseconds=1500)
    assert format_time(T + timedelta(microseconds=1500)) == "2026-03-10T12:00:00.001500Z"


def test_a_time_in_another_zone_is_read_as_utc() -> None:
    text = render(memory()).replace("2026-03-10T12:00:00Z", "2026-03-10T14:00:00+02:00")
    assert parse(text).created == T
    assert parse(text).created.tzinfo == UTC


def test_source_keeps_strings_and_lists() -> None:
    source = {"type": "extracted", "session": "s-1", "generation": "1", "cites": ("u-1", "u-2")}
    assert parse(render(memory(source=source))).source == source


def test_a_hand_written_file_with_crlf_line_ends_and_missing_optional_fields() -> None:
    text = (
        "---\r\nid: 5\r\nkind: note\r\ntitle: A note\r\ncreated: 2026-03-10T12:00:00Z\r\n"
        "written_at: 2026-03-10T12:00:00Z\r\nsource: {type: explicit}\r\n---\r\nBody text\r\n"
    )
    m = parse(text)
    assert (m.id, m.kind, m.title, m.summary, m.body, m.scope, m.superseded_by) == (
        5,
        "note",
        "A note",
        "",
        "Body text",
        (),
        None,
    )


def test_a_stored_key_is_read_and_dropped() -> None:
    m = memory(kind="checkpoint", status="open")
    text = render(m).replace("status: open\n", "key: wip/release\nstatus: open\n")
    assert "key: wip/release\n" in text
    assert parse(text) == m
    assert "key:" not in render(parse(text))


def test_a_non_ascii_scope_round_trips() -> None:
    m = memory(scope=("repo:yhdistys/sääntötoimikunta", "umbrella:sääntötoimikunta"))
    assert parse(render(m)) == m


@pytest.mark.parametrize(
    "scope", ["dir:~/My Projects/sääntö toimikunta", "dir:~/w/ leading and trailing ", "dir:~/w/no: [yaml]"]
)
def test_a_dir_scope_round_trips(scope: str) -> None:
    m = memory(scope=(scope,))
    assert parse(render(m)) == m


def test_a_hand_written_decomposed_scope_is_read_composed() -> None:
    text = render(memory(scope=("umbrella:sääntö",))).replace("sääntö", "sa\u0308a\u0308nto\u0308")
    assert parse(text).scope == ("umbrella:sääntö",)


TRICKY = [
    "no",
    "0123",
    "1.10",
    "12:30:45",
    "a: b",
    "# c",
    "'q' \"q\"",
    "\u00e4\u00f6 \u2028 \u0085 \t",
    "- x",
    "~",
    "null",
    "x" * 500,
]


def test_the_fast_loader_reads_what_the_pure_one_does() -> None:
    tricky = memory(
        title=" ".join(TRICKY),
        summary=TRICKY[-5],
        tags=tuple(TRICKY),
        source={"type": "explicit", "note": TRICKY[7], "list": tuple(TRICKY)},
    )
    head = render(tricky).split("---\n")[1]
    assert files.LOADER is getattr(yaml, "CBaseLoader", yaml.BaseLoader)
    assert yaml.load(head, Loader=files.LOADER) == yaml.load(head, Loader=yaml.BaseLoader)


def test_an_empty_body() -> None:
    m = memory(body="")
    assert render(m).endswith("---\n")
    assert parse(render(m)).body == ""


BROKEN = {
    "no frontmatter": "just text\n",
    "unclosed": "---\nid: 1\n",
    "not a mapping": "---\n- a\n---\n",
    "bad yaml": "---\nid: [1\n---\n",
    "no id": "---\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\nwritten_at: 2026-03-10T12:00:00Z\n"
    "source: {type: explicit}\n---\n",
    "id not a number": "---\nid: abc\n---\n",
    "unknown kind": "---\nid: 1\nkind: rumour\n---\n",
    "naive time": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00\nwritten_at: 2026-03-10T12:00:00Z\n"
    "source: {type: explicit}\n---\n",
    "unknown layer": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: rumour}\n---\n",
    "unknown field": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nsuperseded-by: 2\n---\n",
    "bad scope": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nscope: [planet:mars]\n---\n",
    "tags not a list": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\ntags: {a: b}\n---\n",
    "id past SQLite's integers": "---\nid: 9223372036854775808\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\n---\n",
    "supersedes past SQLite's integers": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nsupersedes: [99999999999999999999]\n---\n",
    "created before year 1 in UTC": "---\nid: 1\nkind: note\ntitle: x\ncreated: 0001-01-01T00:00:00+01:00\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\n---\n",
    "url scope": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nscope: ['repo:https://git.example/a/x']\n---\n",
    "dir with a .. segment": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nscope: ['dir:~/w/../x']\n---\n",
    "dir with a control character": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    'written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nscope: ["dir:~/w/a\\x07b"]\n---\n',
    "absolute dir": "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\nscope: ['dir:/srv/x']\n---\n",
    "created after year 9999 in UTC": "---\nid: 1\nkind: note\ntitle: x\ncreated: 9999-12-31T23:00:00-05:00\n"
    "written_at: 2026-03-10T12:00:00Z\nsource: {type: explicit}\n---\n",
}


@pytest.mark.parametrize("text", BROKEN.values(), ids=BROKEN.keys())
def test_a_broken_file_is_refused_with_a_reason(text: str) -> None:
    with pytest.raises(MemoryFileError):
        parse(text)


def test_a_refused_scope_is_reported_masked() -> None:
    token = "ghp_" + "a1B2c3D4e5" * 3 + "f6G7h8"
    text = (
        "---\nid: 1\nkind: note\ntitle: x\ncreated: 2026-03-10T12:00:00Z\n"
        f"written_at: 2026-03-10T12:00:00Z\nsource: {{type: explicit}}\nscope: ['repo:https://u:{token}@git.example/a/x']\n---\n"
    )
    with pytest.raises(MemoryFileError) as error:
        parse(text)
    assert "scope" in str(error.value)
    assert token not in str(error.value)


def test_a_refused_dir_scope_is_reported_with_the_dir_rules() -> None:
    with pytest.raises(MemoryFileError, match=re.escape("no trailing slash, no empty, '.' or '..' segment")):
        parse(BROKEN["dir with a .. segment"])


def test_the_filename_is_the_id_and_a_slug_of_the_title() -> None:
    assert filename(memory()) == "10412-uv-run-pytest-can-use-another-checkout-s-venv.md"
    assert filename(memory(title="Ääkköset: ÅÄÖ!")) == "10412-aakkoset-aao.md"
    assert filename(memory(title="???")) == "10412.md"
    assert len(filename(memory(title="word " * 40))) <= len("10412-") + 60 + len(".md")


def test_format_time_refuses_a_naive_time() -> None:
    with pytest.raises(ValueError):
        format_time(datetime(2026, 3, 10, 12, 0))
    assert format_time(datetime(2026, 3, 10, 14, 0, tzinfo=timezone(timedelta(hours=2)))) == "2026-03-10T12:00:00Z"
