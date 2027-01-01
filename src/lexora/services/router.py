"""Backend router for multi-model support."""

import asyncio
from typing import Any

from lexora.backends.base import Backend, BackendError, ModelNotFoundError
from lexora.backends.factory import create_backend, create_fallback_backend
from lexora.backends.fallback import FallbackBackend
from lexora.backends.vllm import VLLMBackend
from lexora.config import RoutingSettings, VLLMSettings
from lexora.ingress.gate import TierIngress
from lexora.utils.logging import get_logger

logger = get_logger(__name__)


class BackendRouter:
    """Routes requests to appropriate backends based on model name.

    Supports multi-backend configuration where different models can be served
    by different backend instances.

    Args:
        routing_settings: Routing configuration.
        vllm_settings: Legacy single-backend settings (used when routing disabled).
    """

    def __init__(
        self,
        routing_settings: RoutingSettings,
        vllm_settings: VLLMSettings,
    ) -> None:
        """Initialize the backend router.

        Args:
            routing_settings: Routing configuration.
            vllm_settings: Legacy single-backend settings.
        """
        self._routing_enabled = routing_settings.enabled
        self._default_backend_name = routing_settings.default_backend
        self._backends: dict[str, Backend] = {}
        #: Backends that opted into GET /health. Absent name == checked, so
        #: legacy single-backend mode keeps its probe without saying so.
        self._health_checked: dict[str, bool] = {}
        self._model_to_backend: dict[str, str] = {}
        #: Model names declared by more than one backend. T-silent-routing
        #: R-1a: request-time routing for these names is refused (see
        #: ``get_backend_for_model``); at boot we warn once with the full
        #: list of competing backends so an operator does not have to grep
        #: ``model_route_registered`` INFO lines to find the collision.
        self._ambiguous_models: dict[str, list[str]] = {}

        self._tier_to_backend: dict[str, str] = {}
        self._tier_to_model: dict[str, str] = {}
        #: Per-tier ingress settings (ADR-14 §7.3; msg-802 §5): computed once
        #: here so the ingress gate never walks backend settings per request.
        self._tier_ingress: dict[str, TierIngress] = {}
        #: Concrete model names declared by a backend whose chain contains
        #: codex (``RoutingSettings.chain_has_codex``), mapped to that backend.
        #: They are kept OUT of the by-name index, as ambiguous names are: a
        #: by-name request skips tier ingress and its redaction (S-1), which
        #: is keyed on the tier name (T-naysayer-tool-roundtrip-s0 msg-1376 /
        #: msg-1404). Refused in ``get_backend_for_model`` and left out of
        #: ``/v1/models``. Pinned by
        #: ``tests/test_router_codex_by_name.py::test_by_name_codex_request_is_refused_before_the_backend``.
        self._codex_by_name: dict[str, str] = {}
        #: Config ``type`` of every backend, by config name (``vllm``,
        #: ``gemini``, ``fallback`` ...). Read by ``get_backend_type`` so a
        #: response can say what kind of backend served it
        #: (T-chat-completions-reports-serving-backend).
        self._backend_types: dict[str, str] = {}

        if self._routing_enabled and routing_settings.backends:
            # Multi-backend mode using factory.
            #
            # First pass: build ``_ambiguous_models`` from the declarations.
            # This has to complete before the second pass registers routes,
            # because the log line for a route needs to know whether the
            # name is ambiguous — otherwise an operator reading the boot
            # log would see three ``model_route_registered`` INFO lines and
            # no cue that only one of the three is reachable.
            declared_by: dict[str, list[str]] = {}
            for name, settings in routing_settings.backends.items():
                # dedupe: a single backend declaring the same model twice
                # is at most one route candidate, not two. It is a config
                # oddity but not the ambiguity R-1a is about.
                for model_name in {m.name for m in settings.models}:
                    declared_by.setdefault(model_name, []).append(name)
            for model_name, backend_names in declared_by.items():
                if len(backend_names) > 1:
                    self._ambiguous_models[model_name] = backend_names
                    logger.warning(
                        "model_declaration_ambiguous",
                        model=model_name,
                        backends=backend_names,
                        note=(
                            "same model name is declared by multiple "
                            "backends; requests naming it directly will be "
                            "refused with 404. Use a tier name instead, or "
                            "rename the model in all but one backend."
                        ),
                    )

            # ``type: fallback`` wraps two other backends, so it is built
            # after every other backend exists (T-naysayer-codex-backend B-1).
            ordered = sorted(
                routing_settings.backends.items(), key=lambda item: item[1].type == "fallback"
            )
            for name, settings in ordered:
                if settings.type == "fallback":
                    # Gemini's own timeout bounds the fallback call too
                    # (msg-687 C: min(gemini timeout, deadline - now)).
                    target = settings.fallback.fallback if settings.fallback else None
                    fallback_timeout_s = (
                        routing_settings.backends[target].timeout
                        if target in routing_settings.backends
                        else None
                    )
                    self._backends[name] = create_fallback_backend(
                        name, settings, self._backends, fallback_timeout_s=fallback_timeout_s
                    )
                else:
                    self._backends[name] = create_backend(name, settings)
                self._backend_types[name] = settings.type
                self._health_checked[name] = settings.health_check
                if not settings.health_check:
                    logger.info("backend_health_check_skipped", backend=name)

                # Map models to this backend
                for model_info in settings.models:
                    if model_info.name in self._ambiguous_models:
                        # Do not register a by-name route for an ambiguous
                        # name: the second/third writer would silently
                        # overwrite the first, and the winner would be
                        # decided by YAML declaration order (T-silent-
                        # routing msg-078 §1.1). Leave it absent from the
                        # by-name index so ``get_backend_for_model`` treats
                        # it as "ambiguous, refuse", not "found in one
                        # arbitrary backend".
                        continue
                    if routing_settings.chain_has_codex(name):
                        # No by-name route into a codex chain: only a tier
                        # applies redaction (msg-1404 [security-tighten]).
                        # Duplicate detection does not depend on either
                        # index: the first pass above counted every
                        # declaration (codex or not) in ``declared_by``,
                        # and the ``_ambiguous_models`` skip just above
                        # runs before this branch, so a name shared with
                        # any other backend never reaches either index,
                        # whatever the declaration order. Pinned by
                        # ``tests/test_router_codex_by_name.py::test_shared_name_across_codex_chain_is_ambiguous_in_both_lookups``.
                        self._codex_by_name[model_info.name] = name
                        logger.info(
                            "model_route_codex_tier_only",
                            model=model_info.name,
                            backend=name,
                        )
                        continue
                    self._model_to_backend[model_info.name] = name
                    logger.info(
                        "model_route_registered",
                        model=model_info.name,
                        backend=name,
                        url=settings.url,
                        type=settings.type,
                    )

            # Register tier mappings
            for tier_name, tier_settings in routing_settings.tiers.items():
                if tier_settings.backend in self._backends:
                    self._tier_to_backend[tier_name] = tier_settings.backend
                    self._tier_ingress[tier_name] = TierIngress(
                        redact=tier_settings.redact,
                        codex_chain=routing_settings.chain_has_codex(tier_settings.backend),
                        unrouted=tier_settings.unrouted,
                    )
                    # Resolve model name: explicit > backend's first model
                    backend_settings = routing_settings.backends[tier_settings.backend]
                    model_name = tier_settings.model
                    if model_name is None and backend_settings.models:
                        model_name = backend_settings.models[0].name
                    if model_name:
                        self._tier_to_model[tier_name] = model_name
                    logger.info(
                        "tier_registered",
                        tier=tier_name,
                        backend=tier_settings.backend,
                        model=model_name,
                    )
                else:
                    logger.warning(
                        "tier_backend_not_found",
                        tier=tier_name,
                        backend=tier_settings.backend,
                    )

            # A fallback backend records the tier(s) that reach it on its
            # shadow comparison rows (B-5); requests reach it with the tier
            # already resolved to a model, so it cannot see the tier itself.
            for name, backend in self._backends.items():
                if isinstance(backend, FallbackBackend):
                    tiers = sorted(t for t, b in self._tier_to_backend.items() if b == name)
                    backend.tier_label = ",".join(tiers) or None

            logger.info(
                "multi_backend_routing_enabled",
                backends=list(self._backends.keys()),
                default=self._default_backend_name,
            )
        else:
            # Single backend mode (legacy)
            self._backends["default"] = VLLMBackend(
                base_url=vllm_settings.url,
                timeout=vllm_settings.timeout,
                connect_timeout=vllm_settings.connect_timeout,
                name="default",
            )
            self._backend_types["default"] = "vllm"
            self._default_backend_name = "default"
            logger.info(
                "single_backend_mode",
                url=vllm_settings.url,
            )

    def _tiers_reaching(self, backend_names: list[str], model: str) -> list[str]:
        """Tier aliases that serve ``model`` on one of ``backend_names``.

        The remedy half of a refusal message has to be built from the
        config that is loaded right now (T-silent-routing W-2). Telling a
        caller "use a tier name instead" is only true when some tier
        actually reaches one of the backends declaring the name they
        asked for: two backends can share a model name without either
        being exposed as a tier, and in that arrangement the advice would
        send the caller looking for a tier that does not exist. Naming a
        remedy that is not there is the same class of defect as routing
        silently — the gateway would be stating something about itself
        that is not so.

        Reaching a declaring backend is necessary and not sufficient
        (T-silent-routing R-6). A backend that declares the contested
        name can also serve other models, and one of those may be the
        model its tier resolves to; that tier reaches the right backend
        and answers with the wrong model. Offering it converts a refusal
        into a redirect, and unlike the fall-through this branch removed,
        the substitution is the one the gateway named. Both halves are
        therefore required:

        * the tier's backend is one of the backends that declared
          ``model`` — a tier may point ``model:`` at the contested name
          while routing to a backend whose ``models:`` never listed it,
          and sending a caller there is a remedy invented rather than
          found; and
        * the tier resolves to ``model`` itself.

        A tier absent from ``_tier_to_model`` (its backend declares no
        models and the tier sets no ``model:``) drops out on the second
        condition, correctly: ``resolve_model`` passes such a tier name
        upstream unchanged, so it is not a route to ``model`` either.

        Returns the tier names in declaration order, deduplicated.
        """
        wanted = set(backend_names)
        return [
            tier
            for tier, backend in self._tier_to_backend.items()
            if backend in wanted and self._tier_to_model.get(tier) == model
        ]

    def _ambiguous_model_message(self, model: str) -> str:
        """Build the 404 message for an ambiguous by-name request (W-2).

        Names every backend that declares ``model`` (the operator needs to
        know which declarations collided, not which one would have won),
        then either lists the tier aliases that actually serve ``model``
        on those backends or says plainly that the name cannot be routed.

        The closing sentence of each branch states exactly the condition
        ``_tiers_reaching`` tests, because the two move together. When
        that filter was "reaches one of these backends", saying "no tier
        routes to any of those backends" was a true report of an empty
        result. Now that the filter also requires the tier to resolve to
        ``model``, the same sentence would be false in the case the
        narrowing was made for: a tier reaches the backends and is
        withheld because it serves something else. The predicate that
        decides what is listed and the claim made when nothing is has to
        be the same predicate, or the message trades a wrong remedy for a
        well-formed falsehood.
        """
        declared = self._ambiguous_models[model]
        alternatives = self._tiers_reaching(declared, model)
        head = (
            f"Model '{model}' is declared by multiple backends "
            f"({', '.join(declared)}); the router cannot pick one without "
            f"guessing."
        )
        if alternatives:
            return (
                f"{head} Use one of these tier names instead, each of which "
                f"resolves to '{model}': {', '.join(alternatives)}."
            )
        return (
            f"{head} No tier routes to '{model}' on any of those backends, "
            f"so this name is not routable through this gateway. See GET "
            f"/v1/models for the names it does accept."
        )

    def _refuse_codex_by_name(self, model: str) -> None:
        """Refuse a by-name request for a model served by a codex chain.

        Called only for names that were not a tier alias. Tier ingress
        (``apply_ingress``) looks the request up by the tier name, so a
        request naming the concrete model behind a codex chain reached the
        codex backend unredacted (T-naysayer-tool-roundtrip-s0 msg-1376).
        It is refused here, before any backend is called, instead of being
        silently re-read as a tier ([security-tighten], msg-1404).
        """
        backend_name = self._codex_by_name.get(model)
        if backend_name is None:
            return
        logger.warning("model_codex_by_name_refused", model=model, backend=backend_name)
        raise ModelNotFoundError(
            message=(
                f"Model '{model}' is served by a codex backend and can only be "
                f"requested through a tier, which applies redaction. See GET "
                f"/v1/models for the tier names this gateway accepts."
            ),
            model_name=model,
            reason="codex_by_name",
        )

    def get_backend_for_model(self, model: str) -> Backend:
        """Get the appropriate backend for a model.

        Lookup order (T-silent-routing R-1a-5): the ambiguity check applies
        only to the *requested* name. If ``model`` is a tier alias the tier
        wins, and the concrete model name that the tier resolves to is
        never itself checked for ambiguity — that concrete name is an
        internal detail of the tier's declaration, not a request field, so
        submitting the tier ``light`` must route even though the concrete
        model ``Qwen3.8-27B`` is declared by three backends.

        Args:
            model: Model name.

        Returns:
            Backend instance for the model.

        Raises:
            ModelNotFoundError: When ``model`` is neither a registered tier
                nor a declared model name (R-2: unknown), or when the name
                is declared by two or more backends (R-1a: ambiguous). Both
                cases surface to the caller as HTTP 404. Also raised (reason
                ``codex_by_name``) when a by-name request resolves to a
                backend whose chain contains codex: only a tier applies
                redaction, so the concrete name is refused.
            BackendError: When the resolved backend name does not exist in
                the router's backend map. This is a configuration defect
                rather than a routing decision — it would only happen when
                the router is asked to look up a backend by a name it did
                not build (e.g., a corrupted lookup table).
        """
        # 1) Tier alias wins (public API surface).
        backend_name = self._tier_to_backend.get(model)
        if backend_name is None:
            # 2) Ambiguous by-name request: refuse rather than pick a
            # winner. This runs before the by-name lookup so an ambiguous
            # name never resolves, even if a later change accidentally
            # registered a route for it.
            if model in self._ambiguous_models:
                declared = self._ambiguous_models[model]
                logger.warning(
                    "model_ambiguous_refused",
                    model=model,
                    backends=declared,
                )
                raise ModelNotFoundError(
                    message=self._ambiguous_model_message(model),
                    model_name=model,
                    reason="ambiguous",
                )
            # 3) A concrete name behind a codex chain: refuse (msg-1404).
            # It would skip tier ingress and its redaction.
            self._refuse_codex_by_name(model)
            # 4) By-name index.
            backend_name = self._model_to_backend.get(model)
        if backend_name is None:
            # R-2 scope: fall-through refusal applies only in
            # multi-backend routing mode. Legacy single-backend mode
            # (``routing.enabled: false``) is the "one backend accepts
            # everything, model name is ignored" arrangement — refusing
            # unknown names there would break every existing caller and
            # is not what this branch is against (the failure this branch
            # is against is *silent* routing decisions between multiple
            # candidates, and single mode has no candidates to pick
            # between).
            if not self._routing_enabled:
                backend_name = self._default_backend_name
            else:
                # Multi-backend mode. R-2: refuse rather than silently
                # fall through to ``default_backend`` — that was the
                # 2026-08 failure ("model=frontier silently answered by
                # heavy under the vLLM name") this branch exists to fix.
                logger.warning(
                    "model_unknown_refused",
                    model=model,
                    default_backend=self._default_backend_name,
                )
                raise ModelNotFoundError(
                    message=(
                        f"Model '{model}' is not registered. See GET "
                        f"/v1/models for the tier aliases and concrete "
                        f"model names this gateway accepts."
                    ),
                    model_name=model,
                    reason="unknown",
                )

        backend = self._backends.get(backend_name)
        if backend is None:
            raise BackendError(
                f"No backend available for model '{model}' "
                f"(looked for backend '{backend_name}')"
            )

        logger.debug(
            "routing_request",
            model=model,
            backend=backend_name,
        )
        return backend

    def get_backend_name_for_model(self, model: str) -> str:
        """Get the backend name for a model.

        Raises the same errors as ``get_backend_for_model`` for the same
        reasons: this is the name-lookup twin of the backend-lookup path,
        used by the stats collector to attribute a request to a backend.
        If the router would refuse the request in one, the answer to "which
        backend does this name go to" is not "the default" — it is "no
        answer", and callers must not silently attribute the request to a
        backend that will never see it.

        Args:
            model: Model name.

        Returns:
            Backend name.

        Raises:
            ModelNotFoundError: Same cases as ``get_backend_for_model``.
        """
        backend_name = self._tier_to_backend.get(model)
        if backend_name is None:
            if model in self._ambiguous_models:
                # Same generated message as ``get_backend_for_model``: this
                # exception reaches the caller through the same handler, so
                # a shorter variant here would make the advice the client
                # sees depend on which of the two lookups the endpoint used.
                raise ModelNotFoundError(
                    message=self._ambiguous_model_message(model),
                    model_name=model,
                    reason="ambiguous",
                )
            self._refuse_codex_by_name(model)
            backend_name = self._model_to_backend.get(model)
        if backend_name is None:
            # Same single/multi-mode split as get_backend_for_model — the
            # stats attribution path must not raise in single mode where
            # get_backend_for_model does not.
            if not self._routing_enabled:
                return self._default_backend_name
            raise ModelNotFoundError(
                message=f"Model '{model}' is not registered.",
                model_name=model,
                reason="unknown",
            )
        return backend_name

    def resolve_model(self, model: str) -> str:
        """Resolve tier name to actual model name.

        If the model is a tier name, returns the configured model name.
        Otherwise returns the model name as-is.

        Args:
            model: Model or tier name.

        Returns:
            Resolved model name.
        """
        return self._tier_to_model.get(model, model)

    def is_tier(self, name: str) -> bool:
        """Return True if ``name`` is a registered tier alias.

        Kept separate from ``resolve_model`` because tier detection cannot be
        derived from ``resolved != requested``: a tier can legitimately share
        its concrete model name (e.g. a tier deliberately named after the
        model it fronts), and the callsite must not confuse "tier alias" with
        "coincidentally-equal name". Consumed by the cost tracker to record
        the tier alongside — and distinct from — the resolved model ID.

        Args:
            name: Candidate name.

        Returns:
            True iff ``name`` is a registered tier.
        """
        return name in self._tier_to_backend

    def tier_ingress(self, name: str) -> TierIngress | None:
        """The ingress settings of tier ``name``; None when it is not a tier."""
        return self._tier_ingress.get(name)

    def get_backend_by_name(self, name: str) -> Backend | None:
        """Get a backend by its name.

        Args:
            name: Backend name.

        Returns:
            Backend instance or None if not found.
        """
        return self._backends.get(name)

    def get_backend_type(self, name: str) -> str | None:
        """The config ``type`` of backend ``name`` (``vllm``, ``gemini`` ...).

        None when ``name`` is not a configured backend -- e.g. the ledger's
        constant ``gemini-fallback``, which names a route, not a backend; its
        type travels on the ``AnswerRoute`` instead. Never guessed from
        another name.
        """
        return self._backend_types.get(name)

    @property
    def default_backend(self) -> Backend:
        """Get the default backend.

        Returns:
            Default backend instance.
        """
        return self._backends[self._default_backend_name]

    @property
    def backends(self) -> dict[str, Backend]:
        """Get all backends.

        Returns:
            Dictionary of backend name to instance.
        """
        return self._backends

    @property
    def routing_enabled(self) -> bool:
        """Check if multi-backend routing is enabled.

        Returns:
            True if routing is enabled.
        """
        return self._routing_enabled

    async def health_check(self) -> dict[str, bool | None]:
        """Check health of every backend that opted into being checked.

        ``None`` means the backend was skipped (``health_check: false``), not
        that it is unhealthy or absent -- callers must keep those apart, since
        a skipped backend still serves traffic.

        Backends are probed concurrently. Serially, the total was the sum of
        every probe, so one slow remote API set the latency of the whole
        endpoint: measured 2026-08-11, a single unauthenticated
        ``openai_compatible`` backend stalled ``GET /health`` for 20-40s while
        every other probe stayed at its usual few milliseconds.

        Returns:
            Backend name -> True (healthy) / False (unhealthy) / None (skipped).
        """
        checked = [
            (name, backend)
            for name, backend in self._backends.items()
            if self._health_checked.get(name, True)
        ]

        results = await asyncio.gather(
            *(backend.health_check() for _, backend in checked),
            return_exceptions=True,
        )

        health: dict[str, bool | None] = {
            name: None for name in self._backends if name not in dict(checked)
        }
        for (name, _), result in zip(checked, results):
            if isinstance(result, BaseException):
                # A probe that raised has not said the backend is down; it has
                # said the probe failed. Reporting False is the safe reading
                # for a health endpoint, but log it so the two are separable.
                logger.warning(
                    "backend_health_check_error", backend=name, error=str(result)
                )
                health[name] = False
            else:
                health[name] = bool(result)
        return health

    async def list_all_models(self) -> dict[str, Any]:
        """List models and tier aliases from all backends.

        Every configured tier is emitted as its own entry so callers reading
        ``/v1/models`` can see the tier names the router actually accepts
        (``naysayer``, ``heavy``, ``frontier``, ...) alongside the concrete
        model IDs that back them. Tier entries carry ``resolved_model`` so
        an env override (e.g. ``LEXORA_FRONTIER_MODEL``) is observable here
        rather than needing a separate probe.

        Every entry -- tier aliases included -- carries the four fields the
        OpenAI Model object declares: ``id`` / ``object`` / ``created`` /
        ``owned_by``. Omitting them does not raise in ``openai-python`` (it
        builds responses through a non-validating path), which is worse than
        a crash: the attributes come back as ``None`` on fields declared
        ``int`` / ``str`` and blow up later and elsewhere, in
        ``datetime.fromtimestamp(m.created)`` or a group-by on ``owned_by``.
        Strictly-validating clients (``Model.model_validate``, typed Go/TS
        clients, a schema-checking proxy) do reject the entry outright.

        The two values for a tier alias:

        * ``owned_by: "lexora"`` is a fact, not a placeholder. A tier alias is
          defined by this gateway, not by the upstream vendor that serves the
          resolved model.
        * ``created: 0`` is a sentinel meaning "no creation time exists". A
          tier alias is a config entry, not a published artifact. Mirroring
          the resolved model's ``created`` was considered and rejected: it
          would assert "this alias was created when that model was", which is
          false, and a fabricated-but-plausible timestamp is worse than an
          obvious epoch sentinel.

        The additive keys (``type`` / ``backend`` / ``resolved_model``) are
        kept: extra fields do not fail OpenAI-client validation, only missing
        declared ones do.

        In multi-backend mode the advertised set is narrowed to the routable
        set (T-silent-routing W-3): a backend's upstream may serve names this
        gateway does not declare — vLLM keeps the pre-rename alias alongside
        the current model ID — and after R-1a / R-2 those names are refused
        with 404. Advertising them would make ``/v1/models`` describe a
        gateway that does not exist. Concrete IDs therefore appear only when
        exactly one backend declares them.

        The narrowing runs **both** ways (T-models-advertise-side): the
        advertised set is the routable set, not merely a subset of it. This
        used to stop at the subset, on the reasoning that a declared name
        the upstream does not report is still reachable through the tier
        alias that resolves to its backend. That reasoning has two holes,
        and the shipped config fell into both at once. ``list_models`` is
        not a catalogue for every backend — ``ClaudeCodeBackend`` returns a
        hardcoded empty list, because the Claude Code CLI has no catalogue
        to report — so "an upstream reported it" answers "does not exist"
        about a model that demonstrably routes; and no shipped tier maps to
        ``claude_code``, so the consolation about tier reachability was
        false for it. Both shipped ``claude-code-*`` names were routable
        and absent from ``/v1/models``, making the whole backend
        undiscoverable through the API.

        The rule that replaces the proxy is the one already applied to
        tier aliases: a name this gateway declares is advertised on this
        gateway's own authority. W-3 is not weakened by it — the set being
        advertised is the routable one, so an ambiguous name (404 by R-1a)
        and an upstream-only name (404 by R-2) are both still held out.

        A concrete row's ``backend`` is the backend that declares the
        model (T-silent-routing R-7), which is not the same as the backend
        whose upstream reported it — backends sharing an upstream each
        report the whole catalogue. ``backend`` is the field a client
        would read to learn where a name goes, so it has to agree with
        ``get_backend_name_for_model``.

        Returns:
            Combined models list in OpenAI format.
        """
        all_models: list[dict[str, Any]] = []

        #: Track which unroutable names we have already filtered so the log
        #: line is issued once per name per listing, not once per copy —
        #: three backends proxying one upstream would otherwise report the
        #: same name three times.
        _filtered_unroutable: set[str] = set()
        #: Track ``(backend, model)`` pairs already reported as belonging
        #: to another backend, so the DEBUG line is issued once per pair
        #: even if an upstream repeats a row inside one payload.
        _skipped_foreign: set[tuple[str, str]] = set()
        #: Track ids we have already emitted so one id cannot produce two
        #: rows. After the declaration check below, two *backends* can no
        #: longer both emit an id — a row survives only for the single
        #: backend ``_model_to_backend`` names — so what remains for this
        #: guard is one upstream payload listing the same id twice, which
        #: includes legacy single-backend mode, where that check does not
        #: run at all.
        _seen_ids: set[str] = set()

        for name, backend in self._backends.items():
            try:
                models_response = await backend.list_models()
                for model in models_response.get("data", []):
                    model_id = model.get("id")
                    # T-silent-routing W-3: never enumerate a name in
                    # /v1/models that ``get_backend_for_model`` will refuse
                    # with 404. Listing an id the router will not route is
                    # exactly the class of failure this branch is against
                    # ("advertised endpoint that structurally 404s").
                    #
                    # The routable-by-name set is ``_model_to_backend``
                    # exactly: tier aliases are appended separately below,
                    # ambiguous names were deliberately left out of the
                    # index at registration, and a name only the upstream
                    # knows about was never in it. Filtering on membership
                    # therefore covers all three refusal cases with one
                    # test rather than only the ambiguous one.
                    #
                    # T-silent-routing R-7: membership answers "may this
                    # row exist"; it does not answer "whose row is it".
                    # Backends may share an upstream — the shipped config
                    # points three at one vLLM server — and then each of
                    # them reports the whole catalogue, including names
                    # another backend declared. Accepting on membership
                    # alone stamps ``backend`` with whichever backend the
                    # iteration reached first, and the dedupe below then
                    # discards the declaring backend's row as a repeat,
                    # so the listing states a route the router does not
                    # take. Comparing against the declaring backend
                    # decides both questions with one lookup.
                    #
                    # Only in multi-backend mode. Legacy single-backend
                    # mode routes every name to the one backend, so
                    # everything the upstream advertises is routable there
                    # and ``_model_to_backend`` is empty — filtering on it
                    # would empty the listing instead of narrowing it.
                    if self._routing_enabled and isinstance(model_id, str):
                        declaring_backend = self._model_to_backend.get(model_id)
                        if declaring_backend is None:
                            if model_id not in _filtered_unroutable:
                                _filtered_unroutable.add(model_id)
                                if model_id in self._ambiguous_models:
                                    # Ambiguity is an operator-fixable
                                    # config fault, so it stays at WARNING.
                                    logger.warning(
                                        "list_models_ambiguous_filtered",
                                        model=model_id,
                                        backends=self._ambiguous_models[model_id],
                                    )
                                else:
                                    # An upstream serving more names than
                                    # this gateway declares is ordinary
                                    # (vLLM keeps legacy aliases), and
                                    # nothing is being routed here, so this
                                    # is not the silent-decision case. The
                                    # loud surface for these names is the
                                    # request-time ``model_unknown_refused``
                                    # WARNING, which is unaffected.
                                    logger.debug(
                                        "list_models_unroutable_filtered",
                                        model=model_id,
                                        backend=name,
                                    )
                            continue
                        if declaring_backend != name:
                            # Reachable, just not through this backend.
                            # This is a duplicate suppressed, not a name
                            # filtered out: the row is emitted when the
                            # loop reaches ``declaring_backend``. It must
                            # not be recorded as ``unroutable``, because
                            # that event name asserts no backend serves
                            # the model while the same response carries
                            # it — the failure this branch removes from
                            # the API surface, re-created on the log
                            # surface.
                            if (name, model_id) not in _skipped_foreign:
                                _skipped_foreign.add((name, model_id))
                                logger.debug(
                                    "list_models_other_backend_declaration",
                                    model=model_id,
                                    reported_by=name,
                                    declared_by=declaring_backend,
                                )
                            continue
                    # Deduplicate by id. The cross-backend case this
                    # started as — three vllm backends on one upstream all
                    # returning the same row — no longer arrives here:
                    # the declaration check above admits a row for exactly
                    # one backend per id, so the copies are dropped there,
                    # by the backend that does not own them rather than by
                    # whichever copy happened to be second. What still
                    # reaches this guard is a single upstream listing one
                    # id twice in one payload, and legacy single-backend
                    # mode, where the declaration check does not run. Both
                    # would otherwise put two rows with the same ``id`` in
                    # one response.
                    if isinstance(model_id, str) and model_id in _seen_ids:
                        continue
                    if isinstance(model_id, str):
                        _seen_ids.add(model_id)
                    # Add backend info to model
                    model["backend"] = name
                    all_models.append(model)
            except BackendError as e:
                logger.warning(
                    "list_models_backend_error",
                    backend=name,
                    error=str(e),
                )

        # T-models-advertise-side: fill in the routable names no upstream
        # reported, so the advertised set is the routable set rather than
        # a subset of it.
        #
        # ``_model_to_backend`` is the by-name routable set exactly — an
        # ambiguous name was deliberately left out of it at registration,
        # so iterating it advertises every *routable* declaration and no
        # merely *declared* one. That distinction is the whole reason
        # this loop reads the index rather than the config: advertising
        # every declared name would put ambiguous names back into a
        # listing that R-1a refuses to route.
        #
        # ``_seen_ids`` keeps this additive. A name the declaring
        # backend's upstream did report already has a row carrying the
        # vendor's own ``created`` / ``owned_by``, and that row is the
        # more truthful one; this loop must fill the gap, not overwrite
        # what was actually reported.
        #
        # Legacy single-backend mode keeps an empty index (every name
        # routes to the one backend), so this loop is a no-op there and
        # the listing stays exactly what the upstream said.
        for model_id, declaring_backend_name in self._model_to_backend.items():
            if model_id in _seen_ids:
                continue
            # Deliberately redundant today, and kept anyway. This loop
            # walks dict keys, so no id can repeat inside it, and
            # ``_seen_ids`` has no reader after this loop -- the tier
            # loop below does not consult it. Deleting this line changes
            # no behaviour. It stays so that every producer phase in this
            # method maintains ``_seen_ids`` the same way (guard, add,
            # append), because whoever writes a third phase will copy the
            # nearest neighbour, and a phase that does not add is the one
            # that breaks the next one.
            _seen_ids.add(model_id)
            all_models.append(
                {
                    "id": model_id,
                    "object": "model",
                    # Same two values, and the same reasoning, as a tier
                    # row below. No upstream vouched for this row: it
                    # exists because this gateway's config declares the
                    # name and this gateway routes it. ``owned_by``
                    # records who asserts the row, which is what the
                    # gateway can actually know — the vendor string is
                    # not knowable here, and a plausible invented one
                    # would be worse than an honest one. ``created: 0``
                    # is the "no creation time exists" sentinel for the
                    # same reason it is on a tier row.
                    "created": 0,
                    "owned_by": "lexora",
                    # Additive marker, in the idiom `type: "tier"`
                    # already established below: an upstream-reported row
                    # carries no `type`, so a client can tell a row this
                    # gateway asserts from one an upstream confirmed
                    # without having to read `owned_by` as a proxy.
                    "type": "declared",
                    # R-7: the declaring backend, which is exactly what
                    # ``get_backend_name_for_model`` will answer.
                    "backend": declaring_backend_name,
                }
            )

        # Tier aliases. Emitted after backend models so a listing consumer
        # reading top-down sees concrete IDs first, then the tier names that
        # route to them. `object` is left as "model" for OpenAI-client
        # compatibility, with `type: "tier"` as an additive marker.
        for tier_name, backend_name in self._tier_to_backend.items():
            all_models.append(
                {
                    "id": tier_name,
                    "object": "model",
                    # See the docstring: `owned_by` is a fact, `created: 0` is
                    # a sentinel, and neither is mirrored from the resolved
                    # model.
                    "created": 0,
                    "owned_by": "lexora",
                    "type": "tier",
                    "backend": backend_name,
                    "resolved_model": self._tier_to_model.get(tier_name),
                }
            )

        return {
            "object": "list",
            "data": all_models,
        }

    async def close(self) -> None:
        """Close all backends."""
        for backend in self._backends.values():
            await backend.close()
