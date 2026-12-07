from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import context
from bog.config import Config, Umbrella, load
from bog.context import Context, detect, remote_identity, search
from bog.scopes import fold
from bog.store.index import Hit
from bog.store.store import Draft, Store


@pytest.fixture(autouse=True)
def git_env(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test Author")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def repo(path: Path, **remotes: str) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    for name, url in remotes.items():
        git(path, "remote", "add", name, url)
    git(path, "commit", "-q", "--allow-empty", "-m", "start")
    return path


# Deeper than any recursive parser's stack.
DEEP = 100_000


def touch(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def home(work: Path) -> Path:
    home = work / "home"
    home.mkdir()
    return home


def test_each_project_in_a_fixture_tree_gets_its_scopes(home: Path) -> None:
    work = home
    client = work / "client-a"
    config = Config(
        umbrellas=(Umbrella("client-a", paths=(client,)), Umbrella("hobby", owners=("Example-Org",))),
        aliases={"dir:~/src/recall-eval": "repo:example-org/bog"},
    )

    widget = repo(client / "widget", origin="git@git.example:client-a/widget.git")
    touch(widget / "pyproject.toml", '[project]\nname = "widget"\n')
    touch(widget / "uv.lock")

    tool = repo(work / "src" / "tool", origin="https://git.example/example-org/tool.git")
    touch(tool / "package.json", '{"devDependencies": {"typescript": "^5"}}')
    git(tool, "worktree", "add", "-q", str(work / "elsewhere" / "tool-feature"))

    firmware = repo(work / "src" / "gauge", origin="ssh://git@git.example:2222/other-org/gauge")
    touch(firmware / "firmware" / "platformio.ini", "[env:esp32]\n")
    touch(firmware / "board" / "gauge.kicad_pro", "{}")
    touch(firmware / "tools" / "deep" / "go.mod", "module x\n")
    touch(firmware / ".venv" / "go.mod")
    touch(firmware / "web" / "Cargo.toml")
    (firmware / "web" / "src").mkdir()

    eval_repo = repo(work / "src" / "recall-eval")
    touch(eval_repo / "pyproject.toml", "[tool.uv]\npackage = false\n")

    scratch = client / "notes"
    scratch.mkdir()
    plain = work / "plain"
    plain.mkdir()

    expected = {
        widget: ("repo:client-a/widget", "dir:~/client-a/widget", "umbrella:client-a", "lang:python", "tool:uv"),
        widget / "src": (
            "repo:client-a/widget",
            "dir:~/client-a/widget",
            "umbrella:client-a",
            "lang:python",
            "tool:uv",
        ),
        tool: ("repo:example-org/tool", "dir:~/src/tool", "umbrella:hobby", "lang:javascript", "lang:typescript"),
        work / "elsewhere" / "tool-feature": ("repo:example-org/tool", "dir:~/src/tool", "umbrella:hobby"),
        firmware: (
            "repo:other-org/gauge",
            "dir:~/src/gauge",
            "lang:cpp",
            "lang:rust",
            "tool:cargo",
            "tool:kicad",
            "tool:platformio",
        ),
        firmware / "web" / "src": (
            "repo:other-org/gauge",
            "dir:~/src/gauge",
            "lang:cpp",
            "lang:rust",
            "tool:cargo",
            "tool:kicad",
            "tool:platformio",
        ),
        firmware / "tools" / "deep": (
            "repo:other-org/gauge",
            "dir:~/src/gauge",
            "lang:cpp",
            "lang:go",
            "lang:rust",
            "tool:cargo",
            "tool:kicad",
            "tool:platformio",
        ),
        eval_repo: ("dir:~/src/recall-eval", "umbrella:hobby", "lang:python", "tool:uv"),
        scratch: ("dir:~/client-a/notes", "umbrella:client-a"),
        plain: ("dir:~/plain",),
    }
    (widget / "src").mkdir()
    assert {d: detect(d, config).scopes for d in expected} == expected


def test_two_worktrees_of_one_repo_name_the_same_repo(home: Path) -> None:
    main = repo(home / "main-checkout")
    git(main, "worktree", "add", "-q", str(home / "feature-checkout"))
    (main / "src").mkdir()
    assert detect(main, Config()).scopes == ("dir:~/main-checkout",)
    assert detect(main / "src", Config()).scopes == ("dir:~/main-checkout",)
    assert detect(home / "feature-checkout", Config()).scopes == ("dir:~/main-checkout",)


def test_a_deleted_worktree_of_a_repo_without_a_remote_stands_for_its_repo(home: Path) -> None:
    main = repo(home / "widget")
    git(main, "worktree", "add", "-q", str(main / ".worktrees" / "feat"))
    shutil.rmtree(main / ".worktrees" / "feat")
    assert detect(main / ".worktrees" / "feat", Config()).scopes == ("dir:~/widget",)


def test_a_checkout_with_a_remote_is_scoped_by_its_repo_and_its_main_worktrees_dir(home: Path) -> None:
    main = repo(home / "w" / "widget", origin="git@git.example:example-org/widget.git")
    git(main, "worktree", "add", "-q", str(home / "w" / "widget-feature"))
    (main / "src").mkdir()
    both = ("repo:example-org/widget", "dir:~/w/widget")
    assert [detect(d, Config()).scopes for d in (main, main / "src", home / "w" / "widget-feature")] == [both] * 3


def test_aliases_leave_the_scopes_a_checkout_is_detected_with(home: Path) -> None:
    main = repo(home / "w" / "widget", origin="git@git.example:example-org/widget.git")
    found = ("repo:example-org/widget", "dir:~/w/widget")
    renamed = Config(aliases={"repo:example-org/widget": "repo:example-org/gadget", "dir:~/w/widget": "dir:~/w/gadget"})
    gained_a_remote = Config(aliases={"dir:~/w/widget": "repo:example-org/widget"})
    moved_to_another_repo = Config(aliases={"dir:~/w/widget": "repo:example-org/gadget"})
    for config in (renamed, gained_a_remote, moved_to_another_repo):
        assert detect(main, config).scopes == found


def test_a_directory_outside_git_is_scoped_by_its_path(home: Path) -> None:
    (home / "notes" / "2026").mkdir(parents=True)
    assert detect(home / "notes", Config()).scopes == ("dir:~/notes",)
    assert detect(home / "notes" / "2026", Config()).scopes == ("dir:~/notes/2026",)


def test_folders_of_the_same_name_get_different_scopes(home: Path) -> None:
    (home / "a" / "notes").mkdir(parents=True)
    (home / "b" / "notes").mkdir(parents=True)
    repo(home / "a" / "widget")
    repo(home / "b" / "widget")
    assert [detect(home / d, Config()).scopes for d in ("a/notes", "b/notes", "a/widget", "b/widget")] == [
        ("dir:~/a/notes",),
        ("dir:~/b/notes",),
        ("dir:~/a/widget",),
        ("dir:~/b/widget",),
    ]


def test_outside_home_and_at_home_itself_there_is_no_dir_scope(work: Path, home: Path) -> None:
    (work / "notes").mkdir()
    repo(work / "widget")
    assert detect(work / "notes", Config()).scopes == ()
    assert detect(work / "widget", Config()).scopes == ()
    assert detect(home, Config()).scopes == ()


def test_a_missing_directory_under_home_gets_no_dir_scope(home: Path) -> None:
    (home / "notes").mkdir()
    repo(home / "widget")
    assert detect(home / "gone", Config()).scopes == ()
    assert detect(home / "notes" / "gone", Config()).scopes == ()
    assert detect(home / "widget" / "gone", Config()).scopes == ()


def test_a_folder_whose_path_holds_never_store_text_gets_no_dir_scope(home: Path) -> None:
    config = Config(never_store=(re.compile("(?i)acme corp"),))
    (home / "Acme Corp" / "notes").mkdir(parents=True)
    repo(home / "Acme Corp" / "local")
    remote = repo(home / "Acme Corp" / "site", origin="git@git.example:example-org/site.git")
    assert detect(home / "Acme Corp" / "notes", config).scopes == ()
    assert detect(home / "Acme Corp" / "local", config).scopes == ()
    assert detect(remote, config).scopes == ("repo:example-org/site",)


def test_a_folder_reached_through_a_symlink_has_one_scope(work: Path, home: Path) -> None:
    (home / "real" / "project").mkdir(parents=True)
    (home / "link").symlink_to(home / "real")
    (work / "outside").symlink_to(home / "real")
    (home / "away").symlink_to(work)
    ways = (home / "real" / "project", home / "link" / "project", work / "outside" / "project")
    scopes = {detect(d, Config()).scopes for d in ways}
    assert scopes == {("dir:~/real/project",)}
    assert detect(home / "away", Config()).scopes == ()


def test_a_home_reached_through_a_symlink_still_holds_its_folders(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (work / "home-link").symlink_to(home)
    monkeypatch.setenv("HOME", str(work / "home-link"))
    (home / "notes").mkdir()
    assert detect(home / "notes", Config()).scopes == ("dir:~/notes",)
    assert detect(work / "home-link" / "notes", Config()).scopes == ("dir:~/notes",)


def test_a_folder_name_with_spaces_and_non_ascii_letters_is_scoped_composed(home: Path) -> None:
    decomposed = home / "My Projects" / "sa\u0308a\u0308nto\u0308 toimikunta"
    decomposed.mkdir(parents=True)
    repo(home / "w" / "tyo\u0308kalu")
    assert detect(decomposed, Config()).scopes == ("dir:~/My Projects/sääntö toimikunta",)
    assert detect(home / "w" / "tyo\u0308kalu", Config()).scopes == ("dir:~/w/työkalu",)


@pytest.mark.parametrize("name", ["line\nbreak", "password=" + "hunter" + "22"])
def test_a_folder_whose_path_fits_no_scope_gets_none(home: Path, name: str) -> None:
    (home / name).mkdir()
    touch(home / name / "go.mod", "module x\n")
    assert detect(home / name, Config()).scopes == ("lang:go",)


def test_an_alias_to_a_repo_gives_a_folder_without_a_remote_its_rank_and_umbrella(home: Path) -> None:
    old = repo(home / "w" / "old-name")
    notes = home / "w" / "notes"
    notes.mkdir()
    config = Config(
        umbrellas=(Umbrella("hobby", owners=("example-org",)),),
        aliases={"dir:~/w/old-name": "repo:example-org/widget", "dir:~/w/notes": "repo:example-org/notes"},
    )
    assert detect(old, config).scopes == ("dir:~/w/old-name", "umbrella:hobby")
    assert detect(notes, config).scopes == ("dir:~/w/notes", "umbrella:hobby")
    assert detect(old, config).boost(["repo:Example-Org/Widget"]) == context.REPO_BOOST
    assert detect(notes, config).boost(["repo:example-org/widget"]) == context.NO_MATCH_BOOST


def test_a_dir_memory_ranks_as_an_exact_match_in_a_session_there(home: Path, store: Store, now: datetime) -> None:
    (home / "x").mkdir()
    session = detect(home / "x", Config())
    everywhere = save(store, now, "Pin the toolchain", "everywhere")
    here = save(store, now + timedelta(minutes=1), "Pin the toolchain", "dir:~/X")
    elsewhere = save(store, now + timedelta(minutes=2), "Pin the toolchain", "dir:~/x/sub")
    assert ids(search(store, "toolchain", session)) == [here, everywhere, elsewhere]


def test_a_deleted_worktree_stands_for_its_parent_repo(work: Path) -> None:
    main = repo(work / "widget", origin="git@git.example:example-org/widget.git")
    git(main, "worktree", "add", "-q", str(main / ".worktrees" / "feat"))
    shutil.rmtree(main / ".worktrees" / "feat")
    assert detect(main / ".worktrees" / "feat", Config()).scopes == ("repo:example-org/widget",)


@pytest.mark.parametrize(
    ("checkout", "cwd"),
    [
        ("widget-worktrees/feat", "widget-worktrees/feat"),
        ("widget-worktrees/feat", "widget-worktrees/feat/src"),
        ("widget/.claude/worktrees/feat", "widget/.claude/worktrees/feat"),
        ("widget/.claude/worktrees/feat", "widget/.claude/worktrees/feat/src"),
    ],
)
def test_a_deleted_sibling_or_claude_worktree_stands_for_its_repo(work: Path, checkout: str, cwd: str) -> None:
    main = repo(work / "widget", origin="git@git.example:example-org/widget.git")
    git(main, "worktree", "add", "-q", str(work / checkout))
    shutil.rmtree(work / checkout)
    assert detect(work / cwd, Config()).scopes == ("repo:example-org/widget",)


def test_a_missing_worktrees_directory_with_no_worktree_name_stays_itself(work: Path) -> None:
    repo(work / "widget", origin="git@git.example:example-org/widget.git")
    assert detect(work / "widget-worktrees", Config()).scopes == ()


def test_a_missing_directory_gets_only_path_rules(work: Path) -> None:
    config = Config(umbrellas=(Umbrella("client-a", paths=(work / "client-a",)),))
    assert detect(work / "client-a" / "gone", config).scopes == ("umbrella:client-a",)
    assert detect(work / "gone", config).scopes == ()


def test_origin_wins_among_several_remotes_unless_configured(work: Path) -> None:
    fork = repo(
        work / "widget",
        upstream="https://git.example/example-org/widget",
        origin="https://git.example/fork-owner/widget",
    )
    assert detect(fork, Config()).scopes == ("repo:fork-owner/widget",)
    assert detect(fork, Config(remote="upstream")).scopes == ("repo:example-org/widget",)


def test_without_the_preferred_remote_the_first_by_name_is_used(work: Path) -> None:
    single = repo(work / "single", upstream="https://git.example/example-org/single")
    several = repo(
        work / "several",
        zeta="https://git.example/zeta-org/several",
        beta="https://git.example/beta-org/several",
    )
    assert detect(single, Config()).scopes == ("repo:example-org/single",)
    assert detect(several, Config()).scopes == ("repo:beta-org/several",)


def test_a_remote_that_fits_no_scope_falls_back_to_the_main_worktrees_path(home: Path) -> None:
    local = repo(home / "widget", origin="/srv/git/widget.git")
    odd = repo(home / "odd", origin="https://git.example/example-org/wid get")
    assert detect(local, Config()).scopes == ("dir:~/widget",)
    assert detect(odd, Config()).scopes == ("dir:~/odd",)


@pytest.mark.parametrize(
    "url", ["ssh://[git@host.invalid]/owner/repo", "https://[bad/owner/repo", "https://[foo]/owner/repo"]
)
def test_a_remote_url_that_cannot_be_parsed_falls_back_to_the_main_worktrees_path(home: Path, url: str) -> None:
    widget = repo(home / "client-a" / "widget", origin=url)
    touch(widget / "go.mod", "module widget\n")
    config = Config(umbrellas=(Umbrella("client-a", paths=(home / "client-a",)),))
    assert detect(widget, config).scopes == ("dir:~/client-a/widget", "umbrella:client-a", "lang:go")


def test_a_repo_folder_name_with_spaces_is_kept_in_its_dir_scope(home: Path) -> None:
    assert detect(repo(home / "two words"), Config()).scopes == ("dir:~/two words",)


def test_a_detached_checkout_keeps_its_repo(work: Path) -> None:
    main = repo(work / "widget", origin="git@git.example:example-org/widget.git")
    git(main, "checkout", "-q", "--detach")
    assert detect(main, Config()).scopes == ("repo:example-org/widget",)


def test_a_bare_repository_and_its_worktree_name_the_repo(home: Path) -> None:
    bare = home / "widget.git"
    git(home, "init", "-q", "--bare", str(bare))
    assert detect(bare, Config()).scopes == ("dir:~/widget.git",)
    git(bare, "remote", "add", "origin", "git@git.example:example-org/widget.git")
    git(bare, "worktree", "add", "-q", "--orphan", str(home / "widget-main"))
    touch(home / "widget-main" / "go.mod", "module widget\n")
    both = ("repo:example-org/widget", "dir:~/widget.git")
    assert detect(bare, Config()).scopes == both
    assert detect(home / "widget-main", Config()).scopes == (*both, "lang:go")


def test_a_session_on_an_old_remote_ranks_the_current_identity_as_its_repo(work: Path) -> None:
    renamed = repo(work / "widget", origin="https://git.example/example-org/old-widget")
    config = Config(aliases={"repo:example-org/old-widget": "repo:example-org/widget"})
    session = detect(renamed, config)
    assert session.scopes == ("repo:example-org/old-widget",)
    assert session.boost(["repo:example-org/widget"]) == context.REPO_BOOST
    assert session.boost(["repo:example-org/old-widget"]) == context.REPO_BOOST
    mixed = Config(aliases={"repo:example-org/old-widget": "repo:Example-Org/Widget"})
    assert detect(renamed, mixed).boost(["repo:example-org/widget"]) == context.REPO_BOOST


def test_an_alias_matches_a_remote_in_any_letter_case(work: Path) -> None:
    renamed = repo(work / "renamed", origin="https://git.example/Example-Org/Old-Widget")
    kept = repo(work / "kept", origin="https://git.example/Example-Org/Widget")
    config = Config(aliases={"repo:example-org/old-widget": "repo:example-org/widget"})
    assert detect(renamed, config).boost(["repo:Example-Org/Widget"]) == context.REPO_BOOST
    assert detect(kept, config).boost(["repo:example-org/old-widget"]) == context.REPO_BOOST
    assert detect(kept, config).scopes == ("repo:Example-Org/Widget",)


def test_repo_local_git_variables_do_not_redirect_detection(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = repo(work / "widget", origin="https://git.example/example-org/widget")
    other = repo(work / "other", origin="https://git.example/other-org/other")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_COMMON_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(other / ".git" / "objects"))
    monkeypatch.setenv("GIT_CONFIG", str(other / ".git" / "config"))
    assert detect(widget, Config()).scopes == ("repo:example-org/widget",)


def test_inherited_git_config_settings_do_not_add_a_remote(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = repo(work / "local")
    alone = detect(local, Config()).scopes
    injected = ("remote.origin.url", "https://git.example/other-org/other")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", injected[0])
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", injected[1])
    assert detect(local, Config()).scopes == alone
    monkeypatch.delenv("GIT_CONFIG_COUNT")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'{}'='{}'".format(*injected))
    assert detect(local, Config()).scopes == alone


def test_every_variable_git_lists_as_repo_local_is_cleared() -> None:
    listed = subprocess.run(["git", "rev-parse", "--local-env-vars"], check=True, capture_output=True, text=True)
    assert set(listed.stdout.split()) <= set(context.GIT_LOCAL_ENV_VARS)


def stub_git(work: Path, monkeypatch: pytest.MonkeyPatch, script: str | None) -> None:
    """A PATH holding only a `git` running the script, or no git at all."""
    bin_dir = work / "stub-bin"
    bin_dir.mkdir()
    if script is not None:
        stub = bin_dir / "git"
        stub.write_text(f"#!/bin/sh\n{script}\n")
        stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(bin_dir))


def test_without_git_only_path_rules_and_build_files_apply(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = repo(home / "client-a" / "widget", origin="https://git.example/example-org/widget")
    touch(widget / "go.mod", "module widget\n")
    stub_git(work, monkeypatch, None)
    config = Config(umbrellas=(Umbrella("client-a", paths=(home / "client-a",)),))
    assert detect(widget, config).scopes == ("umbrella:client-a", "lang:go")
    assert detect(widget / "src", config).scopes == ("umbrella:client-a",)


def test_a_git_that_outlasts_the_timeout_gives_no_repo(work: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = repo(home / "widget", origin="https://git.example/example-org/widget")
    touch(widget / "go.mod", "module widget\n")
    # exec, so the timeout kills the process holding the output pipes.
    stub_git(work, monkeypatch, "exec /bin/sleep 30")
    monkeypatch.setattr(context, "GIT_TIMEOUT_S", 0.2)
    assert detect(widget, Config()).scopes == ("lang:go",)


def test_an_umbrella_path_matches_through_a_symlink(work: Path) -> None:
    (work / "real").mkdir()
    (work / "link").symlink_to(work / "real")
    project = work / "real" / "project"
    project.mkdir()
    config = Config(umbrellas=(Umbrella("client-a", paths=(work / "link",)),))
    assert detect(project, config).scopes == ("umbrella:client-a",)
    assert detect(work / "link" / "project", config).scopes == ("umbrella:client-a",)


def test_a_worktree_outside_an_umbrella_path_takes_its_main_checkouts_umbrella(home: Path) -> None:
    main = repo(home / "client-a" / "widget")
    git(main, "worktree", "add", "-q", str(home / "trees" / "widget-feat"))
    config = Config(umbrellas=(Umbrella("client-a", paths=(home / "client-a",)),))
    assert detect(home / "trees" / "widget-feat", config).scopes == ("dir:~/client-a/widget", "umbrella:client-a")


def test_a_directory_without_git_still_reads_its_build_files(work: Path) -> None:
    touch(work / "scratch" / "Cargo.toml")
    assert detect(work / "scratch", Config()).scopes == ("lang:rust", "tool:cargo")


@pytest.mark.parametrize(
    ("name", "content", "scopes"),
    [
        ("pyproject.toml", b"[tool.uv]\n\xff\xfe\n", ("lang:python",)),
        ("pyproject.toml", b"[tool.uv\n", ("lang:python",)),
        ("pyproject.toml", b"[project]\nname = 'x'\n", ("lang:python",)),
        ("package.json", b'{"dependencies": {"typescript": "5"}, \xff}', ("lang:javascript",)),
        ("package.json", b"[1, 2]", ("lang:javascript",)),
        ("package.json", b'{"dependencies": ["typescript"]}', ("lang:javascript",)),
        ("package.json", b'{"dependencies": {"typescript": "5"}}', ("lang:javascript", "lang:typescript")),
        ("pyproject.toml", b"x = " + b"[" * DEEP + b"]" * DEEP + b"\n", ("lang:python",)),
        ("pyproject.toml", b"x = " + b"1" * 5000 + b"\n", ("lang:python",)),
        ("package.json", b'{"x": ' + b"[" * DEEP + b"]" * DEEP + b"}", ("lang:javascript",)),
    ],
)
def test_a_build_file_that_cannot_be_read_still_names_its_language(
    work: Path, name: str, content: bytes, scopes: tuple[str, ...]
) -> None:
    (work / name).write_bytes(content)
    assert detect(work, Config()).scopes == scopes


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_build_file_still_names_its_language(work: Path) -> None:
    path = work / "pyproject.toml"
    path.write_text("[tool.uv]\n")
    path.chmod(0)
    try:
        assert detect(work, Config()).scopes == ("lang:python",)
    finally:
        path.chmod(0o600)


@pytest.mark.parametrize(
    ("url", "identity"),
    [
        ("git@git.example:example-org/widget.git", "example-org/widget"),
        ("git.example:example-org/widget", "example-org/widget"),
        ("ssh://git@git.example:2222/example-org/widget.git", "example-org/widget"),
        ("https://git.example/example-org/widget", "example-org/widget"),
        ("https://git.example/example-org/widget.git/", "example-org/widget"),
        ("https://deploy@git.example/example-org/widget.git", "example-org/widget"),
        ("git://git.example/example-org/widget.git", "example-org/widget"),
        ("https://git.example/group/subgroup/widget.git", "subgroup/widget"),
        ("https://git.example/widget.git", "widget"),
        ("https://git.example/", None),
        ("https://git.example/example-org/wid%20get", None),
        ("https://git.example/example-org/.hidden", None),
        ("https://git.example/example-org/.git", None),
        ("/srv/git/widget.git", None),
        ("file:///srv/git/widget.git", None),
        ("../widget", None),
        ("", None),
        ("ssh://[git@host.invalid]/owner/repo", None),
        ("https://[bad/owner/repo", None),
        ("https://[foo]/owner/repo", None),
        ("git@git.example:yhdistys/sääntötoimikunta.git", "yhdistys/sääntötoimikunta"),
        ("https://git.example/yhdistys/sa\u0308a\u0308nto\u0308.git", "yhdistys/sääntö"),
        ("https://git.example/yhdistys/sään tö", None),
    ],
)
def test_a_remote_url_becomes_owner_and_name(url: str, identity: str | None) -> None:
    assert remote_identity(url) == identity


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def save(store: Store, now: datetime, title: str, *scope: str, body: str = "") -> int:
    return store.save(Draft("learning", title, "A summary", body, scope), now).id


SESSION = Context(
    ("repo:example-org/bog", "umbrella:client-a", "lang:python", "tool:uv"),
    aliases={"repo:recall-eval": "repo:example-org/bog", "dir:~/w/old-bog": "repo:example-org/bog"},
)


def ids(hits: list[Hit]) -> list[int]:
    return [h.memory.id for h in hits]


def test_an_exact_repo_memory_ranks_above_an_equal_everywhere_memory(store: Store, now: datetime) -> None:
    repo_id = save(store, now, "Retry the flaky upload", "repo:example-org/bog")
    everywhere_id = save(store, now + timedelta(minutes=1), "Retry the flaky upload", "everywhere")
    assert ids(store.search("flaky upload")) == [everywhere_id, repo_id]
    assert ids(search(store, "flaky upload", SESSION)) == [repo_id, everywhere_id]


def test_scope_tiers_order_equal_matches(store: Store, now: datetime) -> None:
    scopes = [
        ("repo:other-org/other",),
        (),
        ("everywhere",),
        ("lang:python", "repo:other-org/other"),
        ("umbrella:client-a",),
        ("repo:Example-Org/Bog",),
    ]
    saved = [save(store, now + timedelta(minutes=i), "Pin the toolchain", *s) for i, s in enumerate(scopes)]
    unmatched, unscoped, everywhere, lang, umbrella, repo = saved
    assert ids(search(store, "toolchain", SESSION)) == [repo, umbrella, lang, everywhere, unscoped, unmatched]


def test_an_alias_makes_an_old_identity_an_exact_repo_match(store: Store, now: datetime) -> None:
    old = save(store, now, "Freeze the eval prompts", "repo:recall-eval")
    everywhere = save(store, now + timedelta(minutes=1), "Freeze the eval prompts", "everywhere")
    assert ids(search(store, "eval prompts", SESSION)) == [old, everywhere]


def test_an_alias_matches_a_memory_scope_in_any_letter_case(store: Store, now: datetime) -> None:
    old = save(store, now, "Freeze the eval prompts", "repo:Recall-Eval")
    everywhere = save(store, now + timedelta(minutes=1), "Freeze the eval prompts", "everywhere")
    assert ids(search(store, "eval prompts", SESSION)) == [old, everywhere]


def test_a_twice_renamed_repos_oldest_identity_ranks_as_exact_repo(work: Path, store: Store, now: datetime) -> None:
    path = work / "config.toml"
    path.write_text(
        '[aliases]\n"repo:first-name" = "repo:example-org/second-name"\n'
        '"repo:example-org/second-name" = "repo:example-org/bog"\n'
    )
    session = Context(("repo:example-org/bog",), load(path).aliases)
    oldest = save(store, now, "Freeze the eval prompts", "repo:first-name")
    everywhere = save(store, now + timedelta(minutes=1), "Freeze the eval prompts", "everywhere")
    assert ids(search(store, "eval prompts", session)) == [oldest, everywhere]


def test_an_alias_from_a_dir_scope_carries_the_repo_boost(store: Store, now: datetime) -> None:
    old = save(store, now, "Freeze the eval prompts", "dir:~/W/Old-Bog")
    everywhere = save(store, now + timedelta(minutes=1), "Freeze the eval prompts", "everywhere")
    assert ids(search(store, "eval prompts", SESSION)) == [old, everywhere]


def test_an_alias_from_a_repo_scope_to_a_dir_scope_carries_the_boost() -> None:
    session = Context(("dir:~/w/widget",), aliases={"repo:example-org/widget": "dir:~/w/widget"})
    assert session.boost(["repo:Example-Org/Widget"]) == context.REPO_BOOST


@pytest.mark.parametrize(
    ("memory", "boost"),
    [
        ("dir:~/w/widget", context.REPO_BOOST),
        ("dir:~/W/Widget", context.REPO_BOOST),
        ("dir:~/w/widget/src", context.NO_MATCH_BOOST),
        ("dir:~/w", context.NO_MATCH_BOOST),
        ("repo:widget", context.NO_MATCH_BOOST),
    ],
)
def test_a_dir_scope_matches_exactly_in_any_letter_case(memory: str, boost: float) -> None:
    assert Context(("dir:~/w/widget", "lang:python")).boost([memory]) == boost


def test_a_dir_memory_ranks_as_an_exact_match(store: Store, now: datetime) -> None:
    session = Context(("dir:~/w/widget", "umbrella:client-a"))
    umbrella = save(store, now, "Pin the toolchain", "umbrella:client-a")
    here = save(store, now + timedelta(minutes=1), "Pin the toolchain", "dir:~/w/widget")
    assert ids(search(store, "toolchain", session)) == [here, umbrella]


def test_a_strong_unmatched_memory_is_still_returned_first(store: Store, now: datetime) -> None:
    weak = save(store, now, "Something else", "repo:example-org/bog", body="mentions the gasket once")
    strong = save(store, now, "Gasket gasket torque", "repo:other-org/other")
    assert ids(search(store, "gasket torque", SESSION)) == [strong, weak]


def test_the_boost_reaches_past_the_unboosted_limit(store: Store, now: datetime) -> None:
    repo = save(store, now, "Rotate logs", "repo:example-org/bog", body="rotate weekly")
    everywhere = save(store, now, "Rotate logs rotate", "everywhere")
    assert ids(store.search("rotate", limit=1)) == [everywhere]
    assert ids(search(store, "rotate", SESSION, limit=1)) == [repo]


def test_the_floor_drops_weak_hits_before_the_cut(store: Store, now: datetime) -> None:
    weak = [
        save(store, now + timedelta(minutes=i), f"Note {i}", "repo:example-org/bog", body="gasket") for i in range(3)
    ]
    strong = [
        save(store, now + timedelta(minutes=10 + i), f"Gasket torque {i}", "repo:other-org/other", body="torque")
        for i in range(2)
    ]
    rank = {h.memory.id: h.rank for h in store.search("gasket")}
    floor = (rank[weak[0]] + rank[strong[0]]) / 2
    assert ids(search(store, "gasket", SESSION, limit=2)) == weak[2:0:-1]
    assert sorted(ids(search(store, "gasket", SESSION, limit=2, floor=floor))) == strong
    assert all(h.rank <= floor for h in search(store, "gasket", SESSION, floor=floor))
    assert search(store, "gasket", SESSION, floor=rank[strong[0]] * 2) == []


def test_a_hit_at_the_floor_passes(store: Store, now: datetime) -> None:
    only = save(store, now, "Prefer the wired link", "everywhere")
    (hit,) = store.search("wired link")
    assert ids(search(store, "wired link", SESSION, floor=hit.rank)) == [only]


def test_the_hits_keep_their_bm25_rank(store: Store, now: datetime) -> None:
    save(store, now, "Prefer the wired link", "repo:example-org/bog")
    plain = store.search("wired link")
    assert [h.rank for h in search(store, "wired link", SESSION)] == [h.rank for h in plain]


def test_scopes_match_across_unicode_normal_forms_and_letter_case() -> None:
    session = Context(("umbrella:sääntö", "repo:yhdistys/työ"))
    assert session.boost(["umbrella:SA\u0308A\u0308NTO\u0308"]) == context.UMBRELLA_BOOST
    assert session.boost(["repo:Yhdistys/Tyo\u0308"]) == context.REPO_BOOST


def test_a_folded_scope_is_composed_again_after_casefolding() -> None:
    # U+01F0 has no capital, and casefolds to j and a combining caron.
    assert fold("dir:~/w/\u01f0") == "dir:~/w/\u01f0"
    assert fold("dir:~/w/J\u030c") == "dir:~/w/\u01f0"


@pytest.mark.parametrize(
    ("owner", "remote_owner"), [("sa\u0308a\u0308nto\u0308", "Sääntö"), ("Sääntö", "sa\u0308a\u0308nto\u0308")]
)
def test_an_umbrella_owner_matches_a_remote_across_normal_forms(work: Path, owner: str, remote_owner: str) -> None:
    widget = repo(work / "widget", origin=f"git@git.example:{remote_owner}/widget.git")
    config = Config(umbrellas=(Umbrella("yhdistys", owners=(owner,)),))
    assert "umbrella:yhdistys" in detect(widget, config).scopes


def test_detect_carries_the_configured_aliases(work: Path) -> None:
    config = Config(aliases={"repo:recall-eval": "repo:example-org/bog"})
    assert dict(detect(work, config).aliases) == {"repo:recall-eval": "repo:example-org/bog"}


def test_excluded_memories_are_dropped_before_the_cut(store: Store, now: datetime) -> None:
    held = save(store, now, "Gasket torque", "repo:example-org/bog")
    other = save(store, now, "Gasket", "everywhere", body="gasket")
    assert ids(search(store, "gasket torque", SESSION, limit=1)) == [held]
    assert ids(search(store, "gasket torque", SESSION, limit=1, exclude=lambda m: m.id == held)) == [other]
