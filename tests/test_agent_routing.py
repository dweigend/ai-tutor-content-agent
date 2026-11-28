import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from stat import S_IMODE
from threading import Event
from typing import get_args

import pytest
from pydantic import ValidationError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials

from ai_tutor_content_agent.agent.contracts import (
    AgentRole,
    CredentialStoreError,
    FrozenRouteMap,
    ModelProfile,
    PaidFallbackForbiddenError,
    RouteResolutionError,
)
from ai_tutor_content_agent.agent.routing import (
    AppOwnedCodexCredentialSource,
    ModelRouteFactory,
    _ProviderCredentialSource,
    usage_limits_from_frozen,
)


def _credentials(suffix: str = "one") -> OpenAICodexCredentials:
    return OpenAICodexCredentials(
        access_token=f"fixture-access-{suffix}",
        refresh_token=f"fixture-refresh-{suffix}",
        account_id="test-account",
    )


def _profile(primary: str = "openai-codex:gpt-5.2-codex", **routes: str) -> ModelProfile:
    return ModelProfile(
        name="test",
        routes={role: routes.get(role, primary) for role in get_args(AgentRole.__value__)},
    )


def test_credentials_round_trip_and_atomic_replacement(tmp_path: Path) -> None:
    store = AppOwnedCodexCredentialSource(tmp_path)
    directory = tmp_path / "credentials"
    path = directory / "openai_codex.json"
    assert store.load() is None
    store.save(_credentials())
    assert S_IMODE(directory.stat().st_mode) == 0o700
    assert S_IMODE(path.stat().st_mode) == 0o600
    assert store.load() == _credentials()

    with path.open("rb") as old_file:
        store.save(_credentials("two"))
        assert json.load(old_file)["refresh_token"] == _credentials().refresh_token
    assert store.load() == _credentials("two")
    assert S_IMODE(directory.stat().st_mode) == 0o700
    assert list(directory.iterdir()) == [path]


@pytest.mark.asyncio
async def test_cancelled_provider_save_waits_for_credentials_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = Event()
    store = AppOwnedCodexCredentialSource(tmp_path)
    save = store.save

    def paused_save(credentials: OpenAICodexCredentials) -> None:
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(timeout=5)
        save(credentials)

    monkeypatch.setattr(store, "save", paused_save)
    credentials = _credentials()
    task = asyncio.create_task(_ProviderCredentialSource(store).save(credentials))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        assert store.load() is None
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    assert store.load() == credentials
    assert S_IMODE((tmp_path / "credentials" / "openai_codex.json").stat().st_mode) == 0o600


@pytest.mark.parametrize("symlink", ["data_dir", "directory", "file", "dangling_file"])
def test_credentials_reject_symlinks(tmp_path: Path, symlink: str) -> None:
    data = tmp_path / "data"
    external = tmp_path / "unrelated"
    AppOwnedCodexCredentialSource(external).save(_credentials())
    directory = data / "credentials"
    if symlink == "data_dir":
        data.symlink_to(external, target_is_directory=True)
    elif symlink == "directory":
        data.mkdir()
        directory.symlink_to(external / "credentials", target_is_directory=True)
    else:
        directory.mkdir(mode=0o700, parents=True)
        target = (
            external
            / "credentials"
            / ("missing" if symlink == "dangling_file" else "openai_codex.json")
        )
        (directory / "openai_codex.json").symlink_to(target)
    store = AppOwnedCodexCredentialSource(data)
    with pytest.raises(CredentialStoreError):
        store.load()
    with pytest.raises(CredentialStoreError):
        store.save(_credentials("two"))
    assert AppOwnedCodexCredentialSource(external).load() == _credentials()


@pytest.mark.parametrize("mode", [0o720, 0o702, 0o755])
def test_credentials_reject_shared_directory(tmp_path: Path, mode: int) -> None:
    store = AppOwnedCodexCredentialSource(tmp_path)
    store.save(_credentials())
    (tmp_path / "credentials").chmod(mode)
    with pytest.raises(CredentialStoreError, match="directory must be private"):
        store.load()
    with pytest.raises(CredentialStoreError, match="directory must be private"):
        store.save(_credentials("two"))


@pytest.mark.parametrize("wrong_owner", ["directory", "file"])
def test_credentials_reject_wrong_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_owner: str
) -> None:
    store = AppOwnedCodexCredentialSource(tmp_path)
    store.save(_credentials())
    uid = os.getuid()
    owners = (uid + 1,) if wrong_owner == "directory" else (uid, uid + 1)
    with monkeypatch.context() as patch:
        patch.setattr(os, "getuid", iter(owners).__next__)
        with pytest.raises(CredentialStoreError, match="user-owned"):
            store.load()
    with monkeypatch.context() as patch:
        patch.setattr(os, "getuid", iter(owners).__next__)
        with pytest.raises(CredentialStoreError, match="user-owned"):
            store.save(_credentials("two"))


def test_credentials_reject_loose_permissions_and_bad_json(tmp_path: Path) -> None:
    store = AppOwnedCodexCredentialSource(tmp_path)
    store.save(_credentials())
    path = tmp_path / "credentials" / "openai_codex.json"
    path.chmod(0o644)
    with pytest.raises(CredentialStoreError, match="private, user-owned regular file"):
        store.load()
    with pytest.raises(CredentialStoreError, match="private, user-owned regular file"):
        store.save(_credentials("two"))
    path.chmod(0o600)
    invalid = dict(access_token=_credentials().access_token, refresh_token="", account_id="test")
    path.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(CredentialStoreError) as captured:
        store.load()
    assert _credentials().access_token not in str(captured.value)


def test_codex_cli_credentials_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = tmp_path / "cli"
    cli.mkdir()
    creds = _credentials()
    cli_file = cli / "auth.json"
    cli_file.write_text(
        json.dumps(
            {
                "tokens": dict(
                    access_token=creds.access_token,
                    refresh_token=creds.refresh_token,
                    account_id=creds.account_id,
                )
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(cli))
    factory = ModelRouteFactory(tmp_path / "app")
    before = cli_file.read_bytes()
    with pytest.raises(RouteResolutionError, match="run login"):
        factory.resolve("orchestrator", factory.freeze(_profile()))
    assert cli_file.read_bytes() == before


def test_factory_resolves_providers_and_uses_frozen_routes(tmp_path: Path) -> None:
    AppOwnedCodexCredentialSource(tmp_path).save(_credentials())
    factory = ModelRouteFactory(tmp_path, openai_api_key="offline", openrouter_api_key="offline")
    profile = _profile(quiz="openai:gpt-5-mini", faq="openrouter:openai/gpt-5-mini")
    profile.fallback_routes["quiz"] = "openai-codex:gpt-5.2-codex"
    frozen = factory.freeze(profile)
    profile.routes["quiz"] = "openrouter:other"
    profile.fallback_routes.clear()
    assert frozen.fallback_routes["quiz"] == "openai-codex:gpt-5.2-codex"
    assert frozen.model_dump(mode="json")["routes"]["quiz"] == "openai:gpt-5-mini"
    with pytest.raises(TypeError):
        frozen.routes["quiz"] = "openai:replacement"  # ty: ignore[invalid-assignment]

    codex, codex_route = factory.resolve("author", frozen)
    openai, openai_route = factory.resolve("quiz", frozen)
    router, router_route = factory.resolve("faq", frozen)
    assert isinstance(codex, OpenAICodexModel)
    assert isinstance(openai, OpenAIChatModel)
    assert isinstance(router, OpenRouterModel)
    assert router.settings and dict(router.settings)["openrouter_provider"] == {
        "require_parameters": True
    }
    assert (codex_route, openai_route, router_route) == (
        "openai-codex:gpt-5.2-codex",
        "openai:gpt-5-mini",
        "openrouter:openai/gpt-5-mini",
    )


def test_factory_freezes_usage_limits(tmp_path: Path) -> None:
    profile = ModelProfile(
        name="limited",
        routes=_profile().routes,
        request_limit=0,
        tool_calls_limit=2,
        total_tokens_limit=300,
    )
    frozen = ModelRouteFactory(tmp_path).freeze(profile)
    assert (frozen.request_limit, frozen.tool_calls_limit, frozen.total_tokens_limit) == (0, 2, 300)
    limits = usage_limits_from_frozen(frozen)
    assert (limits.request_limit, limits.tool_calls_limit, limits.total_tokens_limit) == (0, 2, 300)


@pytest.mark.parametrize("field", ["request_limit", "tool_calls_limit", "total_tokens_limit"])
def test_profile_and_frozen_routes_reject_negative_limits(tmp_path: Path, field: str) -> None:
    profile = _profile()
    frozen = ModelRouteFactory(tmp_path).freeze(profile)
    with pytest.raises(ValidationError, match=field):
        ModelProfile.model_validate({**profile.model_dump(), field: -1})
    with pytest.raises(ValidationError, match=field):
        FrozenRouteMap.model_validate({**frozen.model_dump(), field: -1})


@pytest.mark.parametrize("fallback", ["openai:gpt-5-mini", "openrouter:openai/gpt-5-mini"])
def test_factory_paid_fallback_requires_opt_in(tmp_path: Path, fallback: str) -> None:
    factory = ModelRouteFactory(tmp_path, openai_api_key="offline", openrouter_api_key="offline")
    profile = _profile()
    profile.fallback_routes["editor"] = fallback
    with pytest.raises(PaidFallbackForbiddenError):
        factory.resolve("editor", factory.freeze(profile))
    allowed = profile.model_copy(update={"allow_paid_fallback": True})
    model, route = factory.resolve("editor", factory.freeze(allowed))
    assert isinstance(model, (OpenAIChatModel, OpenRouterModel))
    assert route == fallback


def test_factory_requires_supported_complete_profiles_and_keys(tmp_path: Path) -> None:
    factory = ModelRouteFactory(tmp_path)
    incomplete = _profile()
    del incomplete.routes["critic"]
    with pytest.raises(RouteResolutionError, match="critic"):
        factory.freeze(incomplete)
    for invalid in ("unsupported:model", "openai:", "openrouter:   "):
        with pytest.raises(RouteResolutionError, match="model route"):
            factory.freeze(_profile(invalid))
    invalid_fallback = _profile()
    invalid_fallback.fallback_routes["critic"] = "invalid:model"
    with pytest.raises(RouteResolutionError, match="model route"):
        factory.freeze(invalid_fallback)
    for route in ("openai:example", "openrouter:example/model"):
        frozen = factory.freeze(_profile(route))
        with pytest.raises(RouteResolutionError, match="API key"):
            factory.resolve("orchestrator", frozen)
        local = TestModel()
        overrides: Mapping[AgentRole, TestModel] = {"orchestrator": local}
        assert factory.resolve("orchestrator", frozen, override_models=overrides) == (local, route)
