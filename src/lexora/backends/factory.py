"""Backend factory for creating backend instances."""

import os
from collections.abc import Mapping

from lexora.backends.anthropic import AnthropicBackend
from lexora.backends.base import Backend
from lexora.backends.claude_code import ClaudeCodeBackend
from lexora.backends.codex import CODEX_MODEL_PIN, CodexBackend
from lexora.backends.codex_data_controls import DataControls
from lexora.backends.codex_verification import CodexStateStore
from lexora.backends.fallback import WEBHOOK_ENV, FallbackBackend
from lexora.backends.gemini import GeminiBackend
from lexora.backends.openai_compatible import OpenAICompatibleBackend
from lexora.backends.vllm import VLLMBackend
from lexora.config import BackendSettings
from lexora.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_api_key(settings: BackendSettings) -> str | None:
    """Resolve API key from settings or environment variable.

    Args:
        settings: Backend settings.

    Returns:
        API key string or None if not configured.
    """
    # Direct API key takes precedence
    if settings.api_key:
        return settings.api_key

    # Try environment variable
    if settings.api_key_env:
        api_key = os.environ.get(settings.api_key_env)
        if api_key:
            return api_key
        logger.warning(
            "api_key_env_not_found",
            env_var=settings.api_key_env,
        )

    return None


def create_backend(name: str, settings: BackendSettings) -> Backend:
    """Create a backend instance from settings.

    Args:
        name: Backend name (used for logging and error messages).
        settings: Backend configuration settings.

    Returns:
        Backend instance.

    Raises:
        ValueError: If backend type is unknown.
    """
    if settings.type == "vllm":
        logger.info(
            "creating_vllm_backend",
            name=name,
            url=settings.url,
        )
        return VLLMBackend(
            base_url=settings.url,
            timeout=settings.timeout,
            connect_timeout=settings.connect_timeout,
            name=name,
            thinking_mode=settings.thinking_mode,
            reasoning_effort=settings.reasoning_effort,
        )
    elif settings.type == "openai_compatible":
        api_key = resolve_api_key(settings)
        if api_key is None:
            logger.warning(
                "openai_compatible_no_api_key",
                name=name,
                url=settings.url,
            )
        logger.info(
            "creating_openai_compatible_backend",
            name=name,
            url=settings.url,
            has_api_key=api_key is not None,
            model_mapping_count=len(settings.model_mapping),
        )
        return OpenAICompatibleBackend(
            base_url=settings.url,
            api_key=api_key,
            timeout=settings.timeout,
            connect_timeout=settings.connect_timeout,
            model_mapping=settings.model_mapping,
            name=name,
        )
    elif settings.type == "gemini":
        api_key = resolve_api_key(settings)
        if api_key is None:
            logger.warning(
                "gemini_no_api_key",
                name=name,
                url=settings.url,
            )
        logger.info(
            "creating_gemini_backend",
            name=name,
            url=settings.url,
            has_api_key=api_key is not None,
            model_mapping_count=len(settings.model_mapping),
        )
        model_names = settings.get_model_names()
        return GeminiBackend(
            base_url=settings.url,
            api_key=api_key,
            timeout=settings.timeout,
            connect_timeout=settings.connect_timeout,
            model_mapping=settings.model_mapping,
            name=name,
            health_check_model=model_names[0] if model_names else None,
            paid_key_acknowledged=settings.paid_key_acknowledged,
            default_max_tokens=settings.default_max_tokens,
            governance_gate_enabled=settings.governance_gate_enabled,
        )
    elif settings.type == "anthropic":
        api_key = resolve_api_key(settings)
        if api_key is None:
            logger.warning(
                "anthropic_no_api_key",
                name=name,
                url=settings.url,
            )
        logger.info(
            "creating_anthropic_backend",
            name=name,
            url=settings.url,
            has_api_key=api_key is not None,
            model_mapping_count=len(settings.model_mapping),
        )
        return AnthropicBackend(
            base_url=settings.url,
            api_key=api_key,
            timeout=settings.timeout,
            connect_timeout=settings.connect_timeout,
            model_mapping=settings.model_mapping,
            name=name,
            default_max_tokens=settings.default_max_tokens,
            error_passthrough=settings.error_passthrough,
        )
    elif settings.type == "claude_code":
        # Extract extra config from model_mapping (factory convention)
        cli_model = settings.model_mapping.get("model", "sonnet")
        allowed_tools_str = settings.model_mapping.get("allowed_tools", "")
        allowed_tools = [t.strip() for t in allowed_tools_str.split(",") if t.strip()] if allowed_tools_str else None
        working_dir = settings.model_mapping.get("working_dir")
        max_turns_str = settings.model_mapping.get("max_turns")
        max_turns = int(max_turns_str) if max_turns_str else None

        logger.info(
            "creating_claude_code_backend",
            name=name,
            cli_model=cli_model,
            has_allowed_tools=allowed_tools is not None,
        )
        return ClaudeCodeBackend(
            model=cli_model,
            timeout=settings.timeout,
            allowed_tools=allowed_tools,
            working_dir=working_dir,
            max_turns=max_turns,
            model_mapping=settings.model_mapping,
            name=name,
        )
    elif settings.type == "codex":
        # T-naysayer-codex-backend PR-1. Construction starts no subprocess
        # and reads no credential: a host with no CLI and no login still
        # boots, and every request is refused by the verification gate
        # (CodexNotVerifiedError) until verify_codex has passed.
        codex = settings.codex
        if codex is None:  # config validator guarantees this; keep mypy honest
            raise ValueError(f"codex backend '{name}' has no 'codex:' section")
        names = settings.get_model_names()
        served = settings.model_mapping.get(names[0], names[0]) if names else ""
        if served != CODEX_MODEL_PIN.model:
            # msg-687 G: the limits in CODEX_MODEL_PIN were read for one
            # model; serving another would make them silently wrong.
            raise ValueError(
                f"codex backend '{name}': configured model {served!r} is not the pinned "
                f"model {CODEX_MODEL_PIN.model!r} (CODEX_MODEL_PIN in backends/codex.py); "
                f"re-read the catalog and update the pin together with the config"
            )
        logger.info(
            "creating_codex_backend",
            name=name,
            model_mapping_count=len(settings.model_mapping),
        )
        return CodexBackend(
            codex_home=codex.codex_home,
            state_store=CodexStateStore(codex.state_db_path),
            codex_bin=codex.codex_bin,
            bwrap_bin=codex.bwrap_bin,
            ro_binds=codex.ro_binds,
            cli_overrides=codex.cli_overrides,
            model_mapping=settings.model_mapping,
            models=settings.get_model_names(),
            timeout=settings.timeout,
            max_concurrency=codex.max_concurrency,
            tool_relay=codex.tool_relay,
            progress_silence_s=codex.progress_silence_s,
            data_controls=DataControls(codex.data_controls_file),
            name=name,
        )
    elif settings.type == "fallback":
        raise ValueError(
            f"fallback backend '{name}' wraps other backends; the router builds it "
            f"with create_fallback_backend once they exist"
        )
    else:
        raise ValueError(f"Unknown backend type: {settings.type}")


def create_fallback_backend(
    name: str,
    settings: BackendSettings,
    backends: Mapping[str, Backend],
    *,
    fallback_timeout_s: float | None = None,
) -> FallbackBackend:
    """Build a ``type: fallback`` backend over two already-built backends.

    T-naysayer-codex-backend msg-448 B-1. ``RoutingSettings`` has checked
    that ``primary`` names a codex backend and ``fallback`` a gemini one; the
    isinstance check keeps that honest at runtime. The webhook URL is read
    from ``LEXORA_FALLBACK_WEBHOOK_URL`` here and nowhere else (B-3).
    ``fallback_timeout_s``: the Gemini backend's own configured timeout
    (msg-687 C); the router passes it, ``None`` means unknown.
    """
    section = settings.fallback
    if section is None:  # config validator guarantees this
        raise ValueError(f"fallback backend '{name}' has no 'fallback:' section")
    primary = backends[section.primary]
    if not isinstance(primary, CodexBackend):
        raise ValueError(f"fallback backend '{name}': primary '{section.primary}' is not a codex backend")
    logger.info(
        "creating_fallback_backend",
        name=name,
        primary=section.primary,
        fallback=section.fallback,
        mode=section.mode,
    )
    return FallbackBackend(
        name=name,
        primary=primary,
        fallback=backends[section.fallback] if section.fallback is not None else None,
        fallback_name=section.fallback,
        mode=section.mode,
        webhook_url=os.environ.get(WEBHOOK_ENV) or None,
        caller_budget_s=section.caller_budget_s,
        slot_wait_s=section.slot_wait_s,
        codex_timeout_s=section.codex_timeout_s,
        fallback_floor_s=section.floor_s,
        fallback_timeout_s=fallback_timeout_s,
    )
