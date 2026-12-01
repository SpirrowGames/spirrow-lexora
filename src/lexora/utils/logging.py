"""Logging configuration using structlog."""

import logging
import sys
from typing import Literal

import structlog


def setup_logging(
    level: str = "INFO",
    format: Literal["json", "console"] = "console",  # noqa: A002
) -> None:
    """Configure structlog for the application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        format: Output format - 'json' for production, 'console' for development.
    """
    # Set up standard logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper()),
    )

    # Common processors
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if format == "json":
        # JSON format for production
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        # Console format for development
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging to use structlog
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    quiet_http_client_loggers()


#: Loggers of the HTTP client library whose INFO records carry full request URLs.
HTTP_CLIENT_LOGGERS = ("httpx", "httpcore")


def quiet_http_client_loggers() -> None:
    """Keep httpx / httpcore below WARNING out of the logs, whatever the app level.

    httpx logs every request at INFO as ``HTTP Request: POST <full URL> ...``.
    Some of those URLs are credentials: the Discord webhook of the codex
    fallback notices (``LEXORA_FALLBACK_WEBHOOK_URL``) was written to the
    journal, and from there to syslog, on every notice (found 2026-12-01).
    The request lines also add nothing this service does not log itself:
    each backend call has its own structured event (``chat_completion_success``,
    ``anthropic_upstream_response``, ...), and the vLLM health probe alone wrote
    three lines every two minutes into a journal that holds about two days.

    Not lowered with ``level=DEBUG`` either: httpx's DEBUG records carry the
    same URLs. To see them while debugging, raise these loggers on purpose.
    """
    for name in HTTP_CLIENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a structured logger instance.

    Args:
        name: Logger name. If None, uses the caller's module name.

    Returns:
        Configured structlog logger.
    """
    return structlog.get_logger(name)
