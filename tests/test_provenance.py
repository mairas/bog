"""Provenance from the entries a lesson cites, and what a tool-sourced lesson may not do."""

from __future__ import annotations

from bog.provenance import SESSION, TOOL, USER, Cited, Provenance, derive, narrow

SESSION_SCOPE = ("repo:example-org/boat-ops", "dir:~/w/boat-ops")
PROMPT = Cited(USER)
REPLY = Cited(SESSION)
FETCHED = Cited(TOOL, ("WebFetch",))
READ = Cited(TOOL, ("Read", "Bash"))


def test_the_least_trusted_cited_entry_decides() -> None:
    assert derive([FETCHED, REPLY, PROMPT]) == Provenance(TOOL, ("WebFetch",))
    assert derive([FETCHED, REPLY]) == Provenance(TOOL, ("WebFetch",))
    assert derive([PROMPT, READ]) == Provenance(TOOL, ("Bash", "Read"))


def test_a_lesson_citing_the_agents_own_text_and_no_tool_result_is_the_sessions() -> None:
    assert derive([PROMPT, REPLY]) == Provenance(SESSION)
    assert derive([REPLY]) == Provenance(SESSION)


def test_a_lesson_citing_only_prompts_is_the_users() -> None:
    assert derive([PROMPT, PROMPT]) == Provenance(USER)


def test_a_lesson_citing_only_tool_results_is_the_tools_with_their_names() -> None:
    assert derive([FETCHED, READ, FETCHED]) == Provenance(TOOL, ("Bash", "Read", "WebFetch"))


def test_a_lesson_citing_nothing_has_no_provenance() -> None:
    assert derive([]) is None


def test_only_a_tool_lesson_may_not_supersede() -> None:
    assert Provenance(USER).may_supersede and Provenance(SESSION).may_supersede
    assert not Provenance(TOOL, ("WebFetch",)).may_supersede


def test_a_tool_lessons_everywhere_scope_is_narrowed_to_the_sessions_repo() -> None:
    tool = Provenance(TOOL, ("WebFetch",))
    assert narrow(("everywhere", "tool:uv"), tool, SESSION_SCOPE) == ("tool:uv", *SESSION_SCOPE)
    assert narrow(("everywhere", SESSION_SCOPE[0]), tool, SESSION_SCOPE) == SESSION_SCOPE
    assert narrow(("tool:uv",), tool, SESSION_SCOPE) == ("tool:uv",)
    assert narrow(("everywhere",), tool, ()) == ()


def test_other_lessons_keep_their_scope() -> None:
    assert narrow(("everywhere",), Provenance(USER), SESSION_SCOPE) == ("everywhere",)
    assert narrow(("everywhere",), Provenance(SESSION), SESSION_SCOPE) == ("everywhere",)
