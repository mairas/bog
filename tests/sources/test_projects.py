from __future__ import annotations

import re

import pytest

from bog.mask import REDACTED
from bog.sources.projects import MappingError, ProjectMap, canonical_project, parse_map

# Joined from parts, so that secret scanning does not take it for a leaked token.
TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6"


@pytest.mark.parametrize(
    ("name", "canonical"),
    [("widget", "widget"), ("  Widget ", "widget"), ("my--widget__tool", "my-widget_tool"), ("Café", "café")],
)
def test_canonical_project_is_engram_s_normal_form(name: str, canonical: str) -> None:
    assert canonical_project(name) == canonical


def test_parse_map_splits_a_name_and_a_scope() -> None:
    assert parse_map("widget=repo:example-org/widget") == ("widget", "repo:example-org/widget")
    assert parse_map("portal=umbrella:client-a") == ("portal", "umbrella:client-a")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("widget", "name=scope"),
        ("=repo:widget", "name=scope"),
        ("widget=", "is not a scope"),
        ("widget=example-org/widget", "is not a scope"),
        ("widget=repo:a/b/c", "is not a scope"),
        ("notes=dir:~/w/../notes", "is not a scope: dir:~/<path> with no trailing slash"),
        ("notes=dir:~/w/notes/", "is not a scope: dir:~/<path> with no trailing slash"),
    ],
)
def test_parse_map_refuses_what_is_not_a_name_and_a_scope(text: str, message: str) -> None:
    with pytest.raises(MappingError, match=message):
        parse_map(text)


def test_a_scope_holding_a_credential_is_refused_without_echoing_it() -> None:
    with pytest.raises(MappingError) as refused:
        parse_map(f"widget=repo:{TOKEN}")
    assert TOKEN not in str(refused.value) and REDACTED in str(refused.value)


def test_a_project_maps_by_its_canonical_name() -> None:
    projects = ProjectMap.build({"Widget": "repo:example-org/widget"}, ())
    assert projects.scope("widget") == "repo:example-org/widget"
    assert projects.scope("WIDGET") == "repo:example-org/widget"
    assert projects.scope("gadget") is None


def test_a_map_argument_overrides_the_config() -> None:
    projects = ProjectMap.build(
        {"widget": "repo:example-org/widget", "portal": "umbrella:client-a"},
        [("Widget", "repo:example-org/widget-two")],
    )
    assert projects.scope("widget") == "repo:example-org/widget-two"
    assert projects.scope("portal") == "umbrella:client-a"


def test_a_scope_is_used_as_written() -> None:
    projects = ProjectMap.build({"widget-legacy": "repo:Old-Widget"}, ())
    assert projects.scope("widget-legacy") == "repo:Old-Widget"


def test_a_map_argument_may_give_a_dir_scope_read_composed() -> None:
    assert parse_map("notes=dir:~/w/Muistiot/sa\u0308a\u0308nto\u0308") == ("notes", "dir:~/w/Muistiot/sääntö")


def test_two_names_for_one_project_with_different_scopes_are_refused() -> None:
    with pytest.raises(MappingError, match="widget"):
        ProjectMap.build({"Widget": "repo:example-org/widget", "widget": "repo:example-org/other"}, ())
    same = ProjectMap.build({"Widget": "repo:example-org/widget", "widget": "repo:example-org/widget"}, ())
    assert same.scope("widget") == "repo:example-org/widget"
    later = ProjectMap.build({}, [("widget", "repo:a/x"), ("Widget", "repo:a/y")])
    assert later.scope("widget") == "repo:a/y", "of two map arguments, the later wins"


def test_a_dir_scope_holding_never_store_text_is_refused_masked() -> None:
    never_store = (re.compile("(?i)client-a"),)
    for configured, overrides in (
        ({"board": "dir:~/w/Client-A/board"}, ()),
        ({}, [("board", "dir:~/w/Client-A/board")]),
    ):
        with pytest.raises(MappingError) as refused:
            ProjectMap.build(configured, overrides, never_store)
        assert str(refused.value) == "'dir:~/w/[withheld]/board' holds never_store text"
    assert ProjectMap.build({}, [("portal", "umbrella:client-a")], never_store).scope("portal") == "umbrella:client-a"
