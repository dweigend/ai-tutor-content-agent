"""Resolve job model routes and persist app-owned Codex credentials."""

import asyncio
import os
import stat
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import get_args
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexCredentialSource,
    OpenAICodexProvider,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import UsageLimits

from .contracts import (
    AgentRole,
    CredentialStoreError,
    FrozenRouteMap,
    ModelProfile,
    PaidFallbackForbiddenError,
    RouteResolutionError,
)

type ModelOverrides = Mapping[AgentRole, Model]

_CREDENTIAL_FILE = "openai_codex.json"
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_PROVIDERS = frozenset({"openai-codex", "openai", "openrouter"})


class _CredentialData(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    access_token: str = Field(min_length=1, repr=False)
    refresh_token: str = Field(min_length=1, repr=False)
    account_id: str = Field(min_length=1)


def _validate_file(fd: int) -> None:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise CredentialStoreError("Codex credentials must be a private, user-owned regular file")


class AppOwnedCodexCredentialSource:
    """Load and save Codex credentials under the application data directory."""

    def __init__(self, data_dir: Path) -> None:
        """Select the application data directory for credentials."""
        self._data_dir = data_dir

    @contextmanager
    def _open_directory(self, *, create: bool = False) -> Generator[int]:
        if create:
            self._data_dir.mkdir(parents=True, exist_ok=True)
        root = os.open(self._data_dir, _DIRECTORY_FLAGS)
        try:
            if create:
                try:
                    os.mkdir("credentials", mode=0o700, dir_fd=root)
                except FileExistsError:
                    pass
            fd = os.open("credentials", _DIRECTORY_FLAGS, dir_fd=root)
        finally:
            os.close(root)
        try:
            info = os.fstat(fd)
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise CredentialStoreError(
                    "Codex credentials directory must be private and user-owned"
                )
            yield fd
        finally:
            os.close(fd)

    def load(self) -> OpenAICodexCredentials | None:
        """Read and validate credentials if the app has configured them."""
        try:
            with self._open_directory() as directory:
                fd = os.open(_CREDENTIAL_FILE, _FILE_READ_FLAGS, dir_fd=directory)
                with os.fdopen(fd, "rb") as file:
                    _validate_file(file.fileno())
                    data = _CredentialData.model_validate_json(file.read())
        except FileNotFoundError:
            return None
        except (OSError, ValidationError):
            raise CredentialStoreError("Cannot read app-owned Codex credentials") from None
        return OpenAICodexCredentials(
            access_token=data.access_token,
            refresh_token=data.refresh_token,
            account_id=data.account_id,
        )

    def save_tokens(self, access_token: str, refresh_token: str, account_id: str) -> None:
        """Store the supplied login credentials using the app's credential format."""
        self.save(
            OpenAICodexCredentials(
                access_token=access_token,
                refresh_token=refresh_token,
                account_id=account_id,
            )
        )

    def save(self, credentials: OpenAICodexCredentials) -> None:
        """Atomically write credentials to a private file in the app directory."""
        try:
            data = _CredentialData(
                access_token=credentials.access_token,
                refresh_token=credentials.refresh_token,
                account_id=credentials.account_id,
            )
            with self._open_directory(create=True) as directory:
                self._replace_file(directory, data.model_dump_json())
        except (OSError, ValidationError):
            raise CredentialStoreError("Cannot save app-owned Codex credentials") from None

    def _replace_file(self, directory: int, contents: str) -> None:
        try:
            current = os.open(_CREDENTIAL_FILE, _FILE_READ_FLAGS, dir_fd=directory)
        except FileNotFoundError:
            pass
        else:
            try:
                _validate_file(current)
            finally:
                os.close(current)
        name = f".codex-{uuid4().hex}.tmp"
        fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_EXCL, 0o600, dir_fd=directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                _validate_file(file.fileno())
                file.write(contents)
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, _CREDENTIAL_FILE, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            try:
                os.unlink(name, dir_fd=directory)
            except FileNotFoundError:
                pass


async def _run_credential_io[T](operation: Callable[[], T]) -> T:
    task = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        settled = asyncio.gather(task, return_exceptions=True)
        while not settled.done():
            try:
                await asyncio.shield(settled)
            except asyncio.CancelledError:
                continue
        raise


class _ProviderCredentialSource(OpenAICodexCredentialSource):
    """Adapt optional local lookup to the SDK's asynchronous refresh protocol."""

    def __init__(self, store: AppOwnedCodexCredentialSource) -> None:
        self._store = store

    async def load(self) -> OpenAICodexCredentials:
        credentials = await _run_credential_io(self._store.load)
        if credentials is None:
            raise CredentialStoreError("OpenAI Codex credentials not configured; run login")
        return credentials

    async def save(self, credentials: OpenAICodexCredentials) -> None:
        await _run_credential_io(lambda: self._store.save(credentials))


def _parse_route(route: str) -> tuple[str, str]:
    provider, _, name = route.partition(":")
    if provider not in _PROVIDERS or not name or name != name.strip():
        raise RouteResolutionError("Expected an openai-codex, openai, or openrouter model route")
    return provider, name


def usage_limits_from_frozen(frozen: FrozenRouteMap) -> UsageLimits:
    """Build the shared usage limits for a frozen profile."""
    return UsageLimits(
        request_limit=frozen.request_limit,
        tool_calls_limit=frozen.tool_calls_limit,
        total_tokens_limit=frozen.total_tokens_limit,
    )


class ModelRouteFactory:
    """Build provider models from routes frozen when a job starts."""

    def __init__(
        self,
        data_dir: Path,
        openai_api_key: str | None = None,
        openrouter_api_key: str | None = None,
    ) -> None:
        """Configure the credential store and explicit provider keys."""
        self._codex_source = AppOwnedCodexCredentialSource(data_dir)
        self._openai_key = openai_api_key
        self._openrouter_key = openrouter_api_key

    def freeze(self, profile: ModelProfile) -> FrozenRouteMap:
        """Validate every role and copy the configured route and fallback mappings."""
        missing = set(get_args(AgentRole.__value__)) - profile.routes.keys()
        if missing:
            raise RouteResolutionError(f"Missing model routes: {', '.join(sorted(missing))}")
        for route in (*profile.routes.values(), *profile.fallback_routes.values()):
            _parse_route(route)
        return FrozenRouteMap(
            profile_name=profile.name,
            routes=profile.routes,
            fallback_routes=profile.fallback_routes,
            allow_paid_fallback=profile.allow_paid_fallback,
            request_limit=profile.request_limit,
            tool_calls_limit=profile.tool_calls_limit,
            total_tokens_limit=profile.total_tokens_limit,
        )

    def resolve(
        self,
        role: AgentRole,
        frozen: FrozenRouteMap,
        *,
        override_models: ModelOverrides | None = None,
    ) -> tuple[Model, str]:
        """Return the model and route used for a role."""
        route = frozen.routes[role]
        if override_models is not None and role in override_models:
            return override_models[role], route
        provider, name = _parse_route(route)
        if provider != "openai-codex":
            return self._paid_model(provider, name), route

        if self._codex_source.load() is not None:
            return OpenAICodexModel(name, provider=self._codex_provider), route

        fallback = frozen.fallback_routes.get(role)
        if fallback is not None:
            provider, name = _parse_route(fallback)
            if provider != "openai-codex":
                if not frozen.allow_paid_fallback:
                    raise PaidFallbackForbiddenError(f"Paid fallback is disabled for {role}")
                return self._paid_model(provider, name), fallback
        raise RouteResolutionError("OpenAI Codex credentials not configured; run login")

    @cached_property
    def _codex_provider(self) -> OpenAICodexProvider:
        # Share the SDK refresh lock across roles using this application's credentials.
        return OpenAICodexProvider(credential_source=_ProviderCredentialSource(self._codex_source))

    def _paid_model(self, provider: str, name: str) -> Model:
        if provider == "openai":
            if not self._openai_key:
                raise RouteResolutionError("OpenAI API key not configured")
            return OpenAIChatModel(name, provider=OpenAIProvider(api_key=self._openai_key))
        if not self._openrouter_key:
            raise RouteResolutionError("OpenRouter API key not configured")
        return OpenRouterModel(
            name,
            provider=OpenRouterProvider(api_key=self._openrouter_key),
            settings=OpenRouterModelSettings(openrouter_provider={"require_parameters": True}),
        )
