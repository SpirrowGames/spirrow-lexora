"""A concrete model name behind a codex chain is refused by name
(T-naysayer-tool-roundtrip-s0 msg-1376 / msg-1404 / msg-1405).

Tier ingress (``apply_ingress``) looks the request up by the tier name, so a
request that named the concrete codex model (``gpt-6.3-astra``) instead of a
tier reached the codex backend without redaction. Decided
([security-tighten], msg-1404): refuse it with a 4xx before any backend is
called, and do not silently re-read it as a tier. Tier requests keep
working and keep being redacted. Both the production config and the S0
measurement config are checked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from lexora.api.routes import (
    get_backend,
    get_backend_router,
    get_cost_tracker,
    get_metrics_collector,
    get_rate_limiter,
    get_retry_handler,
    get_stats_collector,
    is_rate_limit_enabled,
)
from lexora.backends.base import ModelNotFoundError
from lexora.config import BackendSettings, RoutingSettings, Settings, TierSettings, create_settings
from lexora.decide.config import DecisionSettings
from lexora.main import create_app
from lexora.services.rate_limiter import RateLimiter
from lexora.services.retry_handler import RetryHandler
from lexora.services.router import BackendRouter
from lexora.services.stats import StatsCollector
from tests.api.test_trace_id import ALL_ROUTES, _backend

ROOT = Path(__file__).resolve().parent.parent
PRODUCTION = ROOT / "config" / "lexora_config.yaml"
MEASUREMENT = ROOT / "config" / "s0_measurement.yaml"
CODEX_MODEL = "gpt-6.3-astra"
SECRET = "sk-proj-abcdefghij1234567890KLMNOP"
#: (config, the tier that reaches codex there)
CONFIGS = [
    pytest.param(PRODUCTION, "naysayer", id="production"),
    pytest.param(MEASUREMENT, "s0-measure", id="measurement"),
]
_METHODS = ("chat_completions", "completions", "embeddings", "chat_completions_stream", "completions_stream")


@pytest.fixture
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _settings(path: Path) -> Settings:
    settings = create_settings(path)
    return settings.model_copy(update={"decision": DecisionSettings(log_path=":memory:")})


def _mocked_router(settings: Settings) -> tuple[BackendRouter, dict[str, MagicMock]]:
    """The real router for ``settings``, with every backend replaced by a mock
    so a call to any of them is observable."""
    router = BackendRouter(routing_settings=settings.routing, vllm_settings=settings.vllm)
    mocks = {name: _backend() for name in router.backends}
    router._backends.update(mocks)  # noqa: SLF001 - observe calls, keep routing logic real
    return router, mocks


def _client(settings: Settings, router: BackendRouter) -> TestClient:
    # No ``with``: the lifespan does not run, so nothing is started; the
    # app still carries the real routes and the ModelNotFoundError handler.
    app = create_app(settings=settings)
    app.dependency_overrides[get_backend] = lambda: router.default_backend
    app.dependency_overrides[get_backend_router] = lambda: router
    app.dependency_overrides[get_stats_collector] = lambda: StatsCollector()
    app.dependency_overrides[get_retry_handler] = lambda: RetryHandler(
        max_retries=1, base_delay=0.01, max_delay=0.1, jitter=False
    )
    app.dependency_overrides[get_rate_limiter] = lambda: RateLimiter(default_rate=1000.0, default_burst=1000)
    app.dependency_overrides[is_rate_limit_enabled] = lambda: False
    app.dependency_overrides[get_metrics_collector] = lambda: None
    app.dependency_overrides[get_cost_tracker] = lambda: None
    return TestClient(app)


def _body(template: dict[str, Any], model: str) -> dict[str, Any]:
    body = dict(template, model=model)
    if "messages" in body:
        body["messages"] = [{"role": "user", "content": f"token {SECRET}"}]
    for key in ("prompt", "input"):
        if key in body:
            body[key] = f"token {SECRET}"
    return body


def _called(mocks: dict[str, MagicMock]) -> list[str]:
    return [name for name, m in mocks.items() if any(getattr(m, meth).called for meth in _METHODS)]


def _sent(backend: MagicMock) -> dict[str, Any]:
    for meth in _METHODS:
        mock = getattr(backend, meth)
        if mock.called:
            return mock.call_args.args[0]
    raise AssertionError("backend not called")


@pytest.mark.parametrize(("config", "tier"), CONFIGS)
def test_by_name_codex_request_is_refused_before_the_backend(in_tmp: Path, config: Path, tier: str) -> None:
    router, mocks = _mocked_router(_settings(config))
    with pytest.raises(ModelNotFoundError) as info:
        router.get_backend_for_model(CODEX_MODEL)
    assert info.value.reason == "codex_by_name"
    with pytest.raises(ModelNotFoundError) as info:
        router.get_backend_name_for_model(CODEX_MODEL)
    assert info.value.reason == "codex_by_name"
    # Not silently re-read as the tier.
    assert router.resolve_model(CODEX_MODEL) == CODEX_MODEL
    assert _called(mocks) == []


@pytest.mark.parametrize(("config", "tier"), CONFIGS)
@pytest.mark.parametrize(("path", "template"), ALL_ROUTES)
def test_by_name_codex_request_is_4xx_and_no_backend_is_called(
    in_tmp: Path, config: Path, tier: str, path: str, template: dict[str, Any]
) -> None:
    settings = _settings(config)
    router, mocks = _mocked_router(settings)
    response = _client(settings, router).post(path, json=_body(template, CODEX_MODEL))
    assert response.status_code == 404, response.text
    assert "through a tier" in response.text
    assert _called(mocks) == []


@pytest.mark.parametrize(("config", "tier"), CONFIGS)
@pytest.mark.parametrize(("path", "template"), ALL_ROUTES)
def test_tier_request_still_reaches_codex_redacted(
    in_tmp: Path, config: Path, tier: str, path: str, template: dict[str, Any]
) -> None:
    settings = _settings(config)
    router, mocks = _mocked_router(settings)
    target = settings.routing.tiers[tier].backend
    response = _client(settings, router).post(path, json=_body(template, tier))
    assert response.status_code == 200, response.text
    assert _called(mocks) == [target]
    sent = repr(_sent(mocks[target]))
    assert SECRET not in sent


@pytest.mark.parametrize(("config", "tier"), CONFIGS)
@pytest.mark.asyncio
async def test_codex_model_is_not_advertised(in_tmp: Path, config: Path, tier: str) -> None:
    settings = _settings(config)
    router = BackendRouter(routing_settings=settings.routing, vllm_settings=settings.vllm)
    for backend in router.backends.values():
        backend.list_models = MagicMock(side_effect=_listing)  # type: ignore[method-assign]
    ids = [m["id"] for m in (await router.list_all_models())["data"]]
    assert CODEX_MODEL not in ids
    assert tier in ids


async def _listing() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": CODEX_MODEL, "object": "model"}]}


def test_codex_behind_a_fallback_wrapper_is_refused_by_name(tmp_path: Path) -> None:
    """The whole chain, not one name: a model declared by a fallback wrapper
    whose primary is codex is refused too, while a non-codex backend's
    model stays routable by name."""
    routing = RoutingSettings(
        enabled=True,
        default_backend="gemini",
        backends={
            "gemini": BackendSettings(type="gemini", url="https://example.invalid", models=["gem-1"]),
            "codex": BackendSettings(
                type="codex",
                models=[CODEX_MODEL],
                codex={"codex_home": str(tmp_path / "h"), "state_db_path": str(tmp_path / "c.db")},
            ),
            "wrapped": BackendSettings(
                type="fallback", models=["wrapped-1"], fallback={"primary": "codex", "fallback": "gemini"}
            ),
        },
        tiers={"t": TierSettings(backend="wrapped", redact=True)},
    )
    settings = Settings(routing=routing)
    router = BackendRouter(routing_settings=settings.routing, vllm_settings=settings.vllm)
    for name in (CODEX_MODEL, "wrapped-1"):
        with pytest.raises(ModelNotFoundError) as info:
            router.get_backend_for_model(name)
        assert info.value.reason == "codex_by_name"
    assert router.get_backend_name_for_model("gem-1") == "gemini"
    assert router.get_backend_name_for_model("t") == "wrapped"


SHARED = "shared-1"


def _codex(tmp_path: Path, tag: str, models: list[str]) -> BackendSettings:
    return BackendSettings(
        type="codex",
        models=models,
        codex={"codex_home": str(tmp_path / f"h-{tag}"), "state_db_path": str(tmp_path / f"{tag}.db")},
    )


def _gemini(models: list[str]) -> BackendSettings:
    return BackendSettings(type="gemini", url="https://example.invalid", models=models)


def _collision_backends(tmp_path: Path, case: str) -> dict[str, BackendSettings]:
    """Backend declarations where ``SHARED`` is declared by two backends.

    Dict order is declaration order, so the ``*_first`` / ``*_second``
    pairs exercise both registration orders (PR #142 gate round 2,
    objection 1: a codex declaration first must not slip a non-codex
    duplicate past the ambiguity check)."""
    if case == "codex_first":
        return {"codex": _codex(tmp_path, "a", [CODEX_MODEL, SHARED]), "gemini": _gemini([SHARED, "gem-1"])}
    if case == "codex_second":
        return {"gemini": _gemini([SHARED, "gem-1"]), "codex": _codex(tmp_path, "a", [CODEX_MODEL, SHARED])}
    if case == "two_codex":
        return {
            "gemini": _gemini(["gem-1"]),
            "codex": _codex(tmp_path, "a", [CODEX_MODEL, SHARED]),
            "codex2": _codex(tmp_path, "b", [CODEX_MODEL, SHARED]),
        }
    if case == "wrapper_first":
        # A fallback wrapper over codex is built after every other backend,
        # so it is the second writer whatever its YAML position.
        return {
            "wrapped": BackendSettings(
                type="fallback", models=[SHARED], fallback={"primary": "codex", "fallback": "gemini"}
            ),
            "codex": _codex(tmp_path, "a", [CODEX_MODEL]),
            "gemini": _gemini([SHARED, "gem-1"]),
        }
    raise AssertionError(case)


COLLISION_CASES = ["codex_first", "codex_second", "two_codex", "wrapper_first"]


def _collision_router(tmp_path: Path, case: str) -> BackendRouter:
    routing = RoutingSettings(
        enabled=True,
        default_backend="gemini",
        backends=_collision_backends(tmp_path, case),
        tiers={"t": TierSettings(backend="gemini", redact=False)},
    )
    settings = Settings(routing=routing)
    return BackendRouter(routing_settings=settings.routing, vllm_settings=settings.vllm)


@pytest.mark.parametrize("case", COLLISION_CASES)
def test_shared_name_across_codex_chain_is_ambiguous_in_both_lookups(tmp_path: Path, case: str) -> None:
    """R-1a ambiguity wins over the codex by-name refusal, in every
    registration order and backend combination: a name declared by two
    backends is ``ambiguous`` through both lookups, never ``codex_by_name``
    and never routed."""
    router = _collision_router(tmp_path, case)
    for lookup in (router.get_backend_for_model, router.get_backend_name_for_model):
        with pytest.raises(ModelNotFoundError) as info:
            lookup(SHARED)
        assert info.value.reason == "ambiguous", (case, lookup.__name__)
    # The shared name is in neither by-name index, so no index can disagree
    # with the lookup (advertised == routable).
    assert SHARED not in router._model_to_backend  # noqa: SLF001
    assert SHARED not in router._codex_by_name  # noqa: SLF001
    # The two indexes never share a name.
    assert not set(router._model_to_backend) & set(router._codex_by_name)  # noqa: SLF001
    # The unshared names keep their own outcome. Every codex backend must
    # serve the pinned model first, so two codex chains share it as well:
    # there it is ambiguous too, not ``codex_by_name``.
    with pytest.raises(ModelNotFoundError) as info:
        router.get_backend_for_model(CODEX_MODEL)
    assert info.value.reason == ("ambiguous" if case == "two_codex" else "codex_by_name")
    assert router.get_backend_name_for_model("gem-1") == "gemini"


@pytest.mark.parametrize("case", COLLISION_CASES)
@pytest.mark.asyncio
async def test_shared_name_across_codex_chain_is_not_advertised(tmp_path: Path, case: str) -> None:
    router = _collision_router(tmp_path, case)

    async def listing() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": i, "object": "model"} for i in (SHARED, CODEX_MODEL, "gem-1")],
        }

    for backend in router.backends.values():
        backend.list_models = MagicMock(side_effect=listing)  # type: ignore[method-assign]
    ids = [m["id"] for m in (await router.list_all_models())["data"]]
    assert SHARED not in ids
    assert CODEX_MODEL not in ids
    assert "gem-1" in ids
    assert "t" in ids
