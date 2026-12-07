from __future__ import annotations

import pytest

from bog.scopes import ScopeError, project_scope

REPO_OR_DIR = "must be repo:[<owner>/]<name> or dir:~/<path>"
DIR_RULES = "must be dir:~/<path> with no trailing slash, no empty, '.' or '..' segment"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("repo:https://git.example/o/n", REPO_OR_DIR),
        ("repo:a/b/c", REPO_OR_DIR),
        ("repo:a b", REPO_OR_DIR),
        ("umbrella:a", REPO_OR_DIR),
        ("lang:python", REPO_OR_DIR),
        ("everywhere", "must be a full scope: write it as repo:everywhere"),
        ("REPO:old", REPO_OR_DIR),
        ("dir:~/w/../x", DIR_RULES),
        ("dir:/srv/x", DIR_RULES),
        ("dir:~/w/x/", DIR_RULES),
        ("old", "must be a full scope: write it as repo:old"),
        ("o/old", "must be a full scope: write it as repo:o/old"),
    ],
)
def test_a_scope_that_is_not_a_full_repo_or_dir_scope_is_refused(text: str, message: str) -> None:
    with pytest.raises(ScopeError) as raised:
        project_scope(text)
    assert str(raised.value).startswith(message)


def test_a_credential_shaped_scope_is_refused_without_echoing_it() -> None:
    password = "hunter" + "22"
    with pytest.raises(ScopeError) as raised:
        project_scope(f"dir:~/w/password={password}")
    assert str(raised.value).startswith(DIR_RULES)
    assert password not in str(raised.value)


def test_the_full_scope_hint_for_a_token_shaped_name_is_masked() -> None:
    token = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    with pytest.raises(ScopeError) as raised:
        project_scope(token)
    assert "must be a full scope: write it as repo:" in str(raised.value)
    assert token not in str(raised.value)


@pytest.mark.parametrize("text", ["repo:widget", "repo:Example-Org/Widget", "dir:~/w/Old Name"])
def test_a_full_scope_is_returned_as_given(text: str) -> None:
    assert project_scope(text) == text


def test_a_scope_is_returned_composed() -> None:
    assert project_scope("dir:~/w/sääntö") == "dir:~/w/sääntö"
