"""httpx / httpcore request lines stay out of the logs (2026-12-01).

httpx logs ``HTTP Request: POST <full URL>`` at INFO, and the codex fallback
notices POST to a Discord webhook whose URL is a credential.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import httpx
import pytest

from lexora.utils.logging import HTTP_CLIENT_LOGGERS, setup_logging

SECRET_URL = "https://discord.example/api/webhooks/123/secret-token-abc"


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved_root = (root.level, list(root.handlers))
    saved = {name: logging.getLogger(name).level for name in HTTP_CLIENT_LOGGERS}
    yield
    root.setLevel(saved_root[0])
    root.handlers[:] = saved_root[1]
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


def _setup(level: str) -> None:
    """``setup_logging`` as in production. Under pytest the root logger already
    has handlers, so its ``basicConfig`` leaves the root level alone; set it the
    way it is set in the service, or httpx would be quiet for the wrong reason."""
    setup_logging(level=level, format="json")
    logging.getLogger().setLevel(getattr(logging, level))


@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
def test_http_client_loggers_are_quiet_below_warning(level: str) -> None:
    _setup(level)
    for name in HTTP_CLIENT_LOGGERS:
        logger = logging.getLogger(name)
        assert not logger.isEnabledFor(logging.INFO)
        assert logger.isEnabledFor(logging.WARNING)
    assert logging.getLogger("lexora").isEnabledFor(getattr(logging, level))  # the app keeps its level


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_a_request_writes_no_url() -> None:
    _setup("INFO")
    # setup_logging replaces the root handlers (pytest's caplog included), so
    # collect after it, on the root, where a propagated httpx record would land.
    collect = _Collect()
    logging.getLogger().addHandler(collect)
    transport = httpx.MockTransport(lambda request: httpx.Response(204))
    with httpx.Client(transport=transport) as client:
        client.post(SECRET_URL, json={"content": "x"})
    logging.getLogger("lexora.probe").info("app line")  # the handler does collect
    assert [r.name for r in collect.records] == ["lexora.probe"]
    assert all("secret-token-abc" not in r.getMessage() for r in collect.records)
