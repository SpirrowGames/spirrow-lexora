"""Non-streaming /v1/chat/completions says which backend served it
(T-chat-completions-reports-serving-backend, Bohr msg-1502 rev.1).

The ``lexora`` field carries ``backend`` -- the same value the ledger's
``backend`` column gets (``answer_route.served_backend``) -- and
``backend_type``. Expected values are written out independently, not read
back from the ledger, so a stale route read by both sides would still fail.
"""

from __future__ import annotations

import copy
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from lexora.backends.answer_route import AnswerRoute, set_answer_route
from lexora.backends.base import BackendUnavailableError
from lexora.config import RoutingSettings, VLLMSettings
from lexora.services.cost_tracker import CostTracker
from lexora.services.router import BackendRouter
from tests.api.test_trace_id import CHAT_RESPONSE, _app, _backend

BODY = {"model": "naysayer", "messages": [{"role": "user", "content": "hi"}]}


def _client(backend: Any, ledger: CostTracker | None, name: str, types: dict[str, str]) -> TestClient:
    app = _app(backend, ledger, backend_name=name)
    from lexora.api.routes import get_backend_router

    router = app.dependency_overrides[get_backend_router]()
    router.get_backend_type = MagicMock(side_effect=types.get)
    router.tier_ingress = MagicMock(return_value=None)
    return TestClient(app)


def _ledger_backends(db: Path) -> list[str]:
    with sqlite3.connect(db) as conn:
        return [r[0] for r in conn.execute("SELECT backend FROM request_costs ORDER BY id")]


def test_plain_backend_reports_its_name_and_type_and_keeps_the_body(tmp_path: Path) -> None:
    """T3: a vllm tier. Every other field is the backend's, unchanged."""
    expected_rest = copy.deepcopy(CHAT_RESPONSE)
    backend = _backend()
    db = tmp_path / "c.db"
    resp = _client(backend, CostTracker(db), "light", {"light": "vllm"}).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 200
    body = resp.json()
    assert body.pop("lexora") == {"backend": "light", "backend_type": "vllm"}
    assert body == expected_rest
    assert _ledger_backends(db) == ["light"]


def _stamping(route: AnswerRoute, response: dict[str, Any]) -> AsyncMock:
    async def call(_request: dict[str, Any]) -> dict[str, Any]:
        set_answer_route(route)
        return dict(response)

    return AsyncMock(side_effect=call)


def test_fallback_answer_reports_the_route_not_the_requested_wrapper(tmp_path: Path) -> None:
    """T1: the tier names the wrapper; Gemini answered as the fallback. An
    upstream ``lexora`` key does not survive (Einstein advisory 3)."""
    backend = _backend()
    backend.chat_completions = _stamping(
        AnswerRoute("gemini-fallback", "gemini-fallback", backend_type="gemini"),
        {**CHAT_RESPONSE, "lexora": {"backend": "spoofed", "backend_type": "vllm"}},
    )
    db = tmp_path / "c.db"
    resp = _client(backend, CostTracker(db), "naysayer-wrapper", {"naysayer-wrapper": "fallback"}).post(
        "/v1/chat/completions", json=BODY
    )
    assert resp.status_code == 200
    assert resp.json()["lexora"] == {"backend": "gemini-fallback", "backend_type": "gemini"}
    assert _ledger_backends(db) == ["gemini-fallback"]


def test_retry_reports_the_attempt_that_succeeded(tmp_path: Path) -> None:
    """T5 (Einstein advisory 1): a failed attempt stamps one route, the
    successful one another; the response names the second."""
    calls = {"n": 0}

    async def call(_request: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            set_answer_route(AnswerRoute("gemini-fallback", "gemini-fallback", backend_type="gemini"))
            raise BackendUnavailableError("down")
        set_answer_route(AnswerRoute("codex", "codex", "gpt-5-codex", backend_type="codex"))
        return dict(CHAT_RESPONSE)

    backend = _backend()
    backend.chat_completions = AsyncMock(side_effect=call)
    db = tmp_path / "c.db"
    resp = _client(backend, CostTracker(db), "naysayer-wrapper", {"naysayer-wrapper": "fallback"}).post(
        "/v1/chat/completions", json=BODY
    )
    assert resp.status_code == 200
    assert calls["n"] == 2
    assert resp.json()["lexora"] == {"backend": "codex", "backend_type": "codex"}
    assert _ledger_backends(db) == ["codex"]


def test_field_is_present_without_a_ledger_and_at_zero_tokens() -> None:
    """T4: the field does not depend on whether a row is written."""
    backend = _backend()
    backend.chat_completions = AsyncMock(return_value={**CHAT_RESPONSE, "usage": {}})
    resp = _client(backend, None, "light", {"light": "vllm"}).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 200
    assert resp.json()["lexora"] == {"backend": "light", "backend_type": "vllm"}


def test_unconfigured_name_gets_no_guessed_type() -> None:
    """Einstein advisory 2: no type is borrowed from another name."""
    resp = _client(_backend(), None, "light", {}).post("/v1/chat/completions", json=BODY)
    assert resp.json()["lexora"] == {"backend": "light", "backend_type": None}


def test_legacy_single_backend_mode_types_default_as_vllm() -> None:
    """Einstein advisory 4: legacy mode's ``default`` backend."""
    router = BackendRouter(RoutingSettings(enabled=False), VLLMSettings())
    assert router.get_backend_type("default") == "vllm"
    assert router.get_backend_type("gemini-fallback") is None
