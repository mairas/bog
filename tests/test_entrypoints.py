from __future__ import annotations

import pytest

from bog.entrypoints import ENTRYPOINT_ENV, WORKER_ENV, inert_hook


@pytest.mark.parametrize("entrypoint", ["sdk-cli", "sdk-ts", "sdk-py"])
def test_a_hook_under_an_sdk_entrypoint_is_inert(monkeypatch: pytest.MonkeyPatch, entrypoint: str) -> None:
    monkeypatch.delenv(WORKER_ENV, raising=False)
    monkeypatch.setenv(ENTRYPOINT_ENV, entrypoint)
    assert inert_hook()


@pytest.mark.parametrize("entrypoint", ["cli", "claude-desktop", "claude-vscode", "some-future-client", None])
def test_a_hook_under_any_other_entrypoint_runs(monkeypatch: pytest.MonkeyPatch, entrypoint: str | None) -> None:
    monkeypatch.delenv(WORKER_ENV, raising=False)
    if entrypoint is None:
        monkeypatch.delenv(ENTRYPOINT_ENV, raising=False)
    else:
        monkeypatch.setenv(ENTRYPOINT_ENV, entrypoint)
    assert not inert_hook()


def test_a_hook_in_a_worker_is_inert_under_any_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(WORKER_ENV, "1")
    monkeypatch.setenv(ENTRYPOINT_ENV, "cli")
    assert inert_hook()
