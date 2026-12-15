"""The S0 measurement config and its isolation (T-naysayer-tool-roundtrip-s0).

msg-1336 condition 1: the measurement tier cannot be called from the
conductor or from the production naysayer route. Human ruling of
2026-12-11 (on msg-1365 (A)): the measurement tier only drops the fixed
per-run limit and the start-up inequality; production §7.4, the production
config and the production naysayer route are unchanged.

What this file can show is the repository side: the production config has
no measurement tier and no S0 flag, the measurement config binds 127.0.0.1
only and serves nothing but its own tier, and a config that sets an S0 flag
anywhere else does not load. That the conductor runs on another host than
the measurement process is not something a test here can show.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from lexora.backends.base import ModelNotFoundError
from lexora.backends.codex import CodexBackend
from lexora.config import S0_MEASUREMENT_HOST, Settings, create_settings
from lexora.services.router import BackendRouter

ROOT = Path(__file__).resolve().parent.parent
PRODUCTION = ROOT / "config" / "lexora_config.yaml"
MEASUREMENT = ROOT / "config" / "s0_measurement.yaml"
S0_TIER = "s0-measure"


def _router(settings: Settings) -> BackendRouter:
    return BackendRouter(routing_settings=settings.routing, vllm_settings=settings.vllm)


@pytest.fixture
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Relative data paths (state DB etc.) land here, not in the repo.
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---- production is unchanged ---------------------------------------------


def test_production_config_has_no_s0_flag_tier_or_guard() -> None:
    prod = create_settings(PRODUCTION)
    assert prod.s0_guard is None
    assert S0_TIER not in prod.routing.tiers
    for name, backend in prod.routing.backends.items():
        if backend.codex is not None:
            assert backend.codex.tool_relay is False, name
            assert backend.codex.progress_silence_s is None, name


def test_production_naysayer_keeps_its_fixed_limit_and_inequality() -> None:
    prod = create_settings(PRODUCTION)
    naysayer = prod.routing.backends[prod.routing.tiers["naysayer"].backend]
    assert naysayer.type == "fallback" and naysayer.fallback is not None
    fb = naysayer.fallback
    assert fb.mode == "codex_only"
    assert fb.slot_wait_s + fb.codex_timeout_s + fb.floor_s <= fb.caller_budget_s


def test_production_router_refuses_the_measurement_tier(in_tmp: Path) -> None:
    router = _router(create_settings(PRODUCTION))
    with pytest.raises(ModelNotFoundError):
        router.get_backend_for_model(S0_TIER)


def test_production_and_measurement_share_no_codex_state() -> None:
    prod = create_settings(PRODUCTION).routing.backends["codex"].codex
    meas = create_settings(MEASUREMENT).routing.backends["s0-codex"].codex
    assert prod is not None and meas is not None
    prod_home, meas_home = PurePosixPath(prod.codex_home), PurePosixPath(meas.codex_home)
    assert prod_home != meas_home
    assert prod_home not in meas_home.parents and meas_home not in prod_home.parents
    assert "codex-home-s0" in meas_home.name
    assert meas.state_db_path != prod.state_db_path
    assert meas.data_controls_file != prod.data_controls_file


# ---- the measurement process ---------------------------------------------


def test_measurement_binds_loopback_on_its_own_port() -> None:
    meas, prod = create_settings(MEASUREMENT), create_settings(PRODUCTION)
    assert meas.server.host == S0_MEASUREMENT_HOST == "127.0.0.1"
    assert meas.server.port == 8119
    assert meas.s0_guard is not None
    assert meas.s0_guard.production_status_url == "http://127.0.0.1:8110/v1/naysayer/status"


#: SNAPSHOT of the ports registered on the services host in the deploy
#: registry (Magickit ``host_task_targets``). This is a hand-copied snapshot,
#: not a live read: it was read by Bohr in msg-1402 and re-read by Heisenberg
#: on 2026-12-12 and 2026-12-14 (cognilens 8111, conclair 8115, lexora 8110, prismind 8112,
#: vllm-32b 8000). A service registered later is NOT reflected here until
#: someone updates this set, so this test cannot catch a later collision.
#: Before deploying the measurement process, re-read the registry and
#: update this set. 8111 is the production Cognilens. The measurement
#: process must not take any of them. Not being registered is not proof the
#: port is free; the bind is checked on the host after deploy (msg-1403 /
#: msg-1404 start condition 7).
REGISTERED_SERVICE_PORTS = frozenset({8000, 8110, 8111, 8112, 8115})


def test_measurement_port_is_not_a_registered_service_port() -> None:
    meas = create_settings(MEASUREMENT)
    assert meas.server.port not in REGISTERED_SERVICE_PORTS


def test_measurement_port_is_the_one_teardown_and_its_unit_check() -> None:
    """The teardown checks nothing listens on the measurement port; it has to
    be the same port, in the script default and in the unit."""
    from tests.test_s0_teardown import td

    port = create_settings(MEASUREMENT).server.port
    assert td.Teardown.__dataclass_fields__["port"].default == port
    # ``from_env`` with S0_PORT unset is what the unit runs if the line is
    # ever dropped; it must land on the same port (PR #142 gate round 2,
    # advisory 3).
    env = {
        "S0_HOME": "/srv/s0/home",
        "S0_WORK": "/srv/s0/work",
        "S0_SERVICE_USER": "lexora-s0",
        "PROD_CONFIG": "/etc/lexora/config.yaml",
        "PROD_PYTHON": "/usr/bin/python3",
    }
    assert td.Teardown.from_env(env).port == port
    unit = (ROOT / "deploy" / "s0" / "lexora-s0-teardown.service").read_text(encoding="utf-8")
    assert f"Environment=S0_PORT={port}\n" in unit


def test_measurement_has_one_codex_only_tier_with_redaction() -> None:
    routing = create_settings(MEASUREMENT).routing
    assert list(routing.tiers) == [S0_TIER]
    tier = routing.tiers[S0_TIER]
    assert tier.redact is True
    assert tier.unrouted is None
    assert [b.type for b in routing.backends.values()] == ["codex"]
    assert routing.classifier.enabled is False


def test_measurement_router_serves_only_its_tier(in_tmp: Path) -> None:
    router = _router(create_settings(MEASUREMENT))
    assert isinstance(router.get_backend_for_model(S0_TIER), CodexBackend)
    for name in ("naysayer", "heavy", "light", "frontier", "claude-code-opus"):
        with pytest.raises(ModelNotFoundError):
            router.get_backend_for_model(name)


def test_measurement_tier_has_no_fixed_run_limit_only_silence(in_tmp: Path) -> None:
    """msg-1365 (A): the tier sits on the codex backend directly, so neither
    the wrapper's ``codex_timeout_s`` nor the start-up inequality is on its
    path, and with ``progress_silence_s`` set ``_execute`` reads codex with no
    overall limit (``tests/backends/test_codex_watchdog.py`` pins that a slow
    run with new content far past the silence is not cut)."""
    settings = create_settings(MEASUREMENT)
    tier = settings.routing.tiers[S0_TIER]
    assert settings.routing.backends[tier.backend].type == "codex"
    backend = _router(settings).get_backend_for_model(S0_TIER)
    assert isinstance(backend, CodexBackend)
    assert backend.progress_silence_s == 180
    assert backend.tool_relay is True


def test_measurement_codex_turns_every_tool_off_like_production() -> None:
    from lexora.backends.codex import (
        TOOL_DISABLE_OVERRIDE_KEYS,
        model_catalog_path,
        override_key,
        protected_override_problems,
    )

    prod = create_settings(PRODUCTION).routing.backends["codex"].codex
    meas = create_settings(MEASUREMENT).routing.backends["s0-codex"].codex
    assert prod is not None and meas is not None
    assert sorted(override_key(o) for o in meas.cli_overrides) == sorted(TOOL_DISABLE_OVERRIDE_KEYS)
    assert protected_override_problems(meas.cli_overrides) == []
    catalog = model_catalog_path(meas.cli_overrides)
    assert catalog is not None and PurePosixPath(meas.codex_home) in PurePosixPath(catalog).parents
    # Same overrides as production apart from the catalog's home.
    strip = [o for o in prod.cli_overrides if not o.startswith("model_catalog_json")]
    assert [o for o in meas.cli_overrides if not o.startswith("model_catalog_json")] == strip


# ---- the S0 flags cannot appear anywhere else ------------------------------


def _with(base: dict[str, Any], **server: Any) -> dict[str, Any]:
    return {**base, "server": {**base.get("server", {}), **server}}


@pytest.mark.parametrize("flag", [{"tool_relay": True}, {"progress_silence_s": 60}])
def test_s0_flags_refused_outside_measurement_process(
    tmp_path: Path, flag: dict[str, Any]
) -> None:
    import yaml

    base = yaml.safe_load(MEASUREMENT.read_text(encoding="utf-8"))
    base["routing"]["backends"]["s0-codex"]["codex"].pop("tool_relay")
    base["routing"]["backends"]["s0-codex"]["codex"].pop("progress_silence_s")
    base["routing"]["backends"]["s0-codex"]["codex"].update(flag)

    def load(cfg: dict[str, Any]) -> Settings:
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return create_settings(path)

    load(base)  # loopback + guard: loads
    with pytest.raises(ValueError, match="server.host must be '127.0.0.1'"):
        load(_with(base, host="0.0.0.0"))
    without_guard = {k: v for k, v in base.items() if k != "s0_guard"}
    with pytest.raises(ValueError, match="must carry 's0_guard'"):
        load(without_guard)


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:8110/v1/naysayer/status",
        "https://127.0.0.1:8110/v1/naysayer/status",
        "http://127.0.0.1:8110/health",
    ],
)
def test_guard_reads_production_on_loopback_only(tmp_path: Path, url: str) -> None:
    import yaml

    base = yaml.safe_load(MEASUREMENT.read_text(encoding="utf-8"))
    base["s0_guard"]["production_status_url"] = url
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(ValueError):
        create_settings(path)
