import asyncio
import contextlib
import logging
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import litellm
from fastapi import HTTPException
from litellm import acompletion

from koleslaw_api.config import Settings
from koleslaw_api.prompts.system import classify_enhancement_type, get_system_prompt
from koleslaw_api.schemas.enhance import (
    EnhanceChunk,
    EnhanceRequest,
    EnhanceResponse,
    ModelInfo,
    Usage,
)
from koleslaw_api.services.reasoning import PartKind, ReasoningSplitter, split_reasoning

# How much of a rejected model string to echo back in the 400 — enough to
# debug a legitimate typo, capped so a hostile over-long value isn't reflected.
_MAX_MODEL_ECHO = 80


def resolve_allowed_model(requested: str | None, settings: Settings) -> str:
    """Resolve a caller-supplied model to a permitted model id, or raise 400.

    Callers may select only ``settings.default_model`` or a tag explicitly
    listed in ``settings.allowed_models``. Cloud models are server-internal
    fallback only — never caller-selectable — so a caller cannot route requests
    to a paid provider on our account, whether directly (``openai/gpt-4o``) or
    by naming a bogus ``ollama_chat/*`` tag that would 404 into the cloud
    fallback. Matching is exact (after trimming); a prefix rule would miss that
    second path. See docs/security-review-2026-07-19.md (T1-A).
    """
    if requested is None or not requested.strip():
        return settings.default_model
    model = requested.strip()
    allowed = {settings.default_model, *settings.allowed_models}
    if model not in allowed:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model[:_MAX_MODEL_ECHO]}' is not available. See GET /v1/models for the models you can use."
            ),
        )
    return model


# ── Binary attachment routing ────────────────────────────────────────
#
# /v1/chat/upload turns an attached binary file into an image_url content
# block, which only a vision-capable model can accept. Our self-hosted default
# is a text-only fine-tune, so it answers such a request with a 400 ("model
# does not support multimodal requests"). Those requests therefore have to be
# routed to the vision-capable cloud tier or refused up front.

# The formats the vision-capable cloud tier actually accepts. Anything else
# binary (PDF, audio, video, office documents) used to be base64-encoded into
# an image_url block anyway and failed deep inside the provider; refusing it
# here turns a confusing backend error into a clear one, and stops a large
# unusable file from being encoded and shipped at all.
SUPPORTED_IMAGE_MIMES = frozenset(
    {
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
    }
)

# Plan that may not spend metered provider budget on attachments. The seeded
# public playground key is IP-capped, not account-capped, so routing it to the
# cloud tier would put unauthenticated traffic straight onto paid inference,
# five files of up to 10 MB a time.
ATTACHMENT_DENIED_PLAN = "anonymous"


def model_supports_vision(model: str) -> bool:
    """Whether LiteLLM reports image-input support for this model id.

    An id LiteLLM does not know answers False. Our own Ollama tags are not in
    its capability map, and False is the safe direction: guessing "yes" sends
    images to a model that rejects them, which is the bug this replaces.
    """
    try:
        return bool(litellm.supports_vision(model=model))
    except Exception:
        return False


def resolve_attachment_model(model: str, settings: Settings, plan: str | None) -> str:
    """Return a model able to accept image input, or raise 403/422.

    The returned model is chosen by the server, never by the caller, so this is
    the same server-internal lane the T1-A allowlist in ``resolve_allowed_model``
    keeps callers out of. A caller still cannot name a cloud model; it can only
    attach an image and have the server decide where that has to run.
    """
    if model_supports_vision(model):
        return model

    if plan == ATTACHMENT_DENIED_PLAN:
        raise HTTPException(
            status_code=403,
            detail=(
                "Image attachments need an account. Sign in at https://koleslaw.ai "
                "to create a free API key, or attach a text file instead."
            ),
        )

    fallback = settings.fallback_model
    if not fallback or not model_supports_vision(fallback):
        raise HTTPException(
            status_code=422,
            detail=("Image attachments are not available right now. Attach a text file instead."),
        )
    return fallback


class LLMServiceError(Exception):
    def __init__(self, message: str, code: str, detail: str | None = None):
        super().__init__(message)
        self.code = code
        self.detail = detail


# Failures that mean the backend serving the model is unreachable or not
# serving it right now — worth retrying on another tier, unlike auth or
# bad-request errors, which would fail identically anywhere. NotFoundError
# counts: a GPU instance that lost its model registration answers 404, which
# says nothing about whether a cloud model can take the request.
_AVAILABILITY_ERRORS = (
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
    litellm.NotFoundError,
)

# LiteLLM reports some provider HTTP errors as APIConnectionError no matter what
# status the provider actually sent: an Ollama 400 arrives as one, wrapping the
# provider's JSON body. APIConnectionError is also the exact signal the
# availability fallback exists for (a reclaimed GPU), so without this a plain
# bad request would be retried on the metered cloud tier and fail there too, at
# cost. Parse the wrapped status and treat the codes that mean "this request is
# wrong" as non-retryable.
_UPSTREAM_STATUS_RE = re.compile(
    r"""(?:status_?code|code)\\?["']?\s*[:=]\s*\\?["']?(\d{3})|error\s+code:\s*(\d{3})""",
    re.IGNORECASE,
)

# 404 is deliberately absent: an instance that lost its model registration
# answers 404, and that IS an availability problem (see _AVAILABILITY_ERRORS).
# 408, 429 and every 5xx are absent for the same reason — another tier may well
# serve what this one could not.
_NON_RETRYABLE_UPSTREAM_STATUSES = frozenset({400, 401, 403, 413, 422})

_GENERIC_LLM_ERROR = "Something went wrong generating a response. Please try again."


def wrapped_upstream_status(exc: Exception) -> int | None:
    """The provider-reported HTTP status embedded in a LiteLLM error message."""
    match = _UPSTREAM_STATUS_RE.search(str(exc))
    if match is None:
        return None
    raw = match.group(1) or match.group(2)
    return int(raw) if raw else None


def user_facing_llm_error(exc: Exception) -> str:
    """A short, safe message for a client.

    Provider exception text carries backend identity, model tags and raw
    upstream JSON. It used to reach callers verbatim — streamed into the chat
    body, and put in the error field of every LLMServiceError response. Full
    detail still goes to the log; only this string leaves the process.
    """
    if isinstance(exc, LLMServiceError):
        # Already mapped from the provider error and already sanitised.
        return str(exc)
    if isinstance(exc, litellm.ContextWindowExceededError):
        return "That request is too large for the model. Try shortening it or removing an attachment."
    if isinstance(exc, litellm.RateLimitError):
        return "The service is busy right now. Please try again in a moment."
    if isinstance(exc, litellm.AuthenticationError):
        return "The service is temporarily misconfigured. Please try again later."
    if isinstance(exc, litellm.BadRequestError):
        return "That request could not be processed. Try changing the prompt or removing an attachment."
    if isinstance(exc, _AVAILABILITY_ERRORS):
        # Includes a wrapped provider 4xx, which reads as a transport error
        # here; the generic retry wording is still accurate enough for a client.
        return "The model is temporarily unavailable. Please try again in a moment."
    return _GENERIC_LLM_ERROR


Messages = list[dict[str, str]]
# Builds the model input for one model id.  Called again for the fallback
# model, because a local model and a cloud model need different messages.
MessagesBuilder = Callable[[str], Messages]


def is_local_model(model: str) -> bool:
    """Served by our Ollama tier, whose Modelfile carries the system prompt."""
    return model.startswith("ollama_chat/")


def register_local_models(models: Iterable[str]) -> None:
    """Tell LiteLLM about our served Ollama tags so it never looks them up.

    For an ``ollama_chat/*`` model missing from its cost map, LiteLLM's
    ``completion()`` asks the server for model info with a blocking
    ``POST /api/show`` on a worker thread from the default executor, bounded
    only by LiteLLM's 6000 s request timeout and the OS connect limit (over a
    minute against an address that drops SYNs).  None of that counts against
    ``timeout=``, and a few stuck
    lookups fill the pool that every other LiteLLM call (the cloud fallback
    included) queues on.  In the 2026-11-17 outage this held requests for
    minutes before their 30 s stream timeout even started.  The lookup only
    fills in token costs (ours are zero) and tool-calling support (unused).
    """
    entry = {
        "litellm_provider": "ollama_chat",
        "mode": "chat",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    local = {m: dict(entry) for m in models if is_local_model(m)}
    if local:
        litellm.register_model(local)


def with_context(content: str, context: str | None) -> str:
    """A user turn for a local model, with the caller's context appended."""
    if not context:
        return content
    return (
        f"{content}\n\n--- Additional Context ---\n"
        f"Context about the use case, to inform enhancement decisions:\n\n{context}"
    )


@dataclass(frozen=True, slots=True)
class ModelStream:
    """An opened model stream and the model that is serving it."""

    model: str
    deltas: AsyncGenerator["StreamDelta", None]


@dataclass(frozen=True, slots=True)
class StreamDelta:
    """One split piece of a LiteLLM stream.  ``finish_reason`` rides on text."""

    kind: PartKind
    text: str
    finish_reason: str | None = None


async def split_completion_stream(response: AsyncIterable[Any]) -> AsyncGenerator[StreamDelta, None]:
    """Run a LiteLLM stream through the reasoning splitter.

    Native ``reasoning_content`` and inline ``<think>`` blocks come out as
    thinking.  A chunk's finish_reason is attached to its last text piece,
    or to an empty text piece when it has none, so callers see the same
    terminal chunk they always did.
    """
    splitter = ReasoningSplitter()
    async for chunk in response:
        choice = chunk.choices[0]
        reasoning = getattr(choice.delta, "reasoning_content", None)
        parts = splitter.feed(choice.delta.content or "", reasoning if isinstance(reasoning, str) else None)
        finish_reason = choice.finish_reason
        if not finish_reason:
            for part in parts:
                yield StreamDelta(part.kind, part.text)
            continue
        parts += splitter.flush()
        last_text = max((i for i, p in enumerate(parts) if p.kind == "text"), default=None)
        for i, part in enumerate(parts):
            yield StreamDelta(part.kind, part.text, finish_reason if i == last_text else None)
        if last_text is None:
            yield StreamDelta("text", "", finish_reason)
    for part in splitter.flush():
        yield StreamDelta(part.kind, part.text)


@asynccontextmanager
async def deadline(seconds: float, model: str, waiting_for: str) -> AsyncIterator[None]:
    """A hard ``asyncio`` deadline that fails as an availability error.

    The overrun is raised as ``litellm.Timeout`` so the fallback logic treats
    it exactly like a timeout LiteLLM noticed itself.
    """
    try:
        async with asyncio.timeout(seconds):
            yield
    except TimeoutError as exc:
        raise litellm.Timeout(
            message=f"No {waiting_for} from {model} within {seconds:g}s",
            model=model,
            llm_provider=model.split("/", 1)[0],
        ) from exc


# Marks a stream that ended before its first chunk.
_END: Any = object()


async def _resume(first: Any, rest: AsyncIterator[Any]) -> AsyncGenerator[Any, None]:
    """The stream again, starting with the chunk already read off it."""
    if first is _END:
        return
    yield first
    async for chunk in rest:
        yield chunk


async def _close_quietly(response: Any) -> None:
    """Release an abandoned stream's connection.  Best effort."""
    aclose = getattr(response, "aclose", None)
    if aclose is None:
        return
    with contextlib.suppress(Exception):
        await aclose()


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        if settings.anthropic_api_key:
            os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key.get_secret_value()
        if settings.openai_api_key:
            os.environ["OPENAI_API_KEY"] = settings.openai_api_key.get_secret_value()
        os.environ["OLLAMA_API_BASE"] = settings.ollama_base_url
        register_local_models([settings.default_model, *settings.allowed_models])

    def _resolve_model(self, request: EnhanceRequest) -> str:
        # Defense in depth: routes validate at the boundary, but the service
        # never calls acompletion with an unvalidated model either (T1-A).
        return resolve_allowed_model(request.model, self._settings)

    @staticmethod
    def resolve_enhancement_type(request: EnhanceRequest) -> str:
        if request.enhancement_type == "auto":
            return classify_enhancement_type(request.prompt)
        return request.enhancement_type

    def _build_messages(self, request: EnhanceRequest, resolved_type: str, model: str) -> list[dict[str, str]]:
        # Ollama-served models define their SYSTEM prompt in the Modelfile
        # (kept next to the weights in the model repo / S3). Sending no
        # system message lets it apply — a request-level one would override
        # it. Cloud fallback models have no Modelfile, so they still get the
        # per-type prompt; without it they'd answer the prompt instead of
        # enhancing it.
        if is_local_model(model):
            return [{"role": "user", "content": with_context(request.prompt, request.context)}]
        system_prompt = get_system_prompt(resolved_type, request.context)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.prompt},
        ]

    @staticmethod
    def _log_llm_error(exc: Exception, model: str) -> None:
        logging.getLogger(__name__).error(
            "LLM call failed: model=%s, type=%s, error=%s", model, type(exc).__name__, exc
        )

    def _primary_retries(self, model: str) -> int:
        """LiteLLM retries for the first call.  A local-tier model with a
        cloud fallback gets none: a dead or reclaimed GPU fails every retry
        the same way, and each one can burn a full timeout (4 x 90s sync)
        before the fallback answers.  Fail once, fall back at once."""
        fallback = self._settings.fallback_model
        if fallback and fallback != model and model.startswith("ollama_chat/"):
            return 0
        return 3

    def _fall_back_or_raise(self, model: str, exc: Exception) -> str:
        """Return the fallback model for an availability failure on the local
        tier, or raise the mapped error.

        A GPU instance replacement (deploy, future spot reclaim) is a ~4 min
        serving gap; requests degrade to the configured cloud model instead
        of surfacing it. Only ollama_chat/* primaries qualify — a cloud
        model failing is not an availability problem another cloud model
        is likely to dodge, and its errors should stay visible.
        """
        self._log_llm_error(exc, model)
        fallback = self._settings.fallback_model
        if (
            not fallback
            or fallback == model
            or not model.startswith("ollama_chat/")
            or not isinstance(exc, _AVAILABILITY_ERRORS)
            # A provider 4xx that LiteLLM wrapped as a transport error is a bad
            # request, not an outage; paying the cloud tier to fail identically
            # helps nobody.
            or wrapped_upstream_status(exc) in _NON_RETRYABLE_UPSTREAM_STATUSES
        ):
            raise self._map_exception(exc) from exc
        logging.getLogger(__name__).warning(
            "Model %s unavailable (%s); falling back to %s", model, type(exc).__name__, fallback
        )
        return fallback

    def _map_exception(self, exc: Exception) -> LLMServiceError:
        # The message is the sanitised one: every caller here has already sent
        # the raw exception to the log via _log_llm_error, and this string is
        # what the HTTP error handler and the MCP tool hand back to a caller.
        message = user_facing_llm_error(exc)
        if isinstance(exc, litellm.AuthenticationError):
            return LLMServiceError(message, "authentication_error")
        if isinstance(exc, litellm.RateLimitError):
            return LLMServiceError(message, "rate_limit_error")
        if isinstance(exc, litellm.BadRequestError):
            return LLMServiceError(message, "bad_request")
        if isinstance(exc, litellm.NotFoundError):
            return LLMServiceError(message, "model_not_found")
        # A wrapped provider 4xx reports as a transport error but is really a
        # client error; 502 would tell the caller to retry something that fails
        # the same way every time.
        wrapped = wrapped_upstream_status(exc)
        if wrapped in (401, 403):
            return LLMServiceError(message, "authentication_error")
        if wrapped in _NON_RETRYABLE_UPSTREAM_STATUSES:
            return LLMServiceError(message, "bad_request")
        if isinstance(exc, (litellm.Timeout, litellm.APIConnectionError)):
            return LLMServiceError(message, "connection_error")
        if isinstance(exc, litellm.ServiceUnavailableError):
            return LLMServiceError(message, "service_unavailable")
        return LLMServiceError(message, "llm_error", detail=type(exc).__name__)

    async def enhance(self, request: EnhanceRequest, resolved_type: str | None = None) -> EnhanceResponse:
        resolved = resolved_type or self.resolve_enhancement_type(request)
        model, response = await self.complete_messages(
            lambda model: self._build_messages(request, resolved, model), self._resolve_model(request)
        )
        return EnhanceResponse(
            # Reasoning is never part of a one-shot answer (Chrome, hook, MCP).
            enhanced_prompt=split_reasoning(response.choices[0].message.content).text,
            model_used=model,
            usage=Usage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            ),
        )

    async def complete_messages(self, build_messages: MessagesBuilder, model: str) -> tuple[str, Any]:
        """One non-streaming completion on ``model``, falling back on failure.

        Returns the model that answered and LiteLLM's response.  The sync
        path gets no bytes until the whole generation is done, so the sync
        timeout is a hard deadline on queue wait + generation, enforced here
        rather than left to LiteLLM.  A local-tier timeout raises before any
        byte reaches the caller; the fallback turns it into a cloud answer,
        and Ollama drops the abandoned request from its queue on disconnect.
        """
        try:
            return model, await self._complete(build_messages, model, self._primary_retries(model))
        except Exception as exc:
            model = self._fall_back_or_raise(model, exc)
        try:
            return model, await self._complete(build_messages, model, 3)
        except Exception as exc:
            self._log_llm_error(exc, model)
            raise self._map_exception(exc) from exc

    async def _complete(self, build_messages: MessagesBuilder, model: str, retries: int) -> Any:
        timeout = self._settings.llm_sync_timeout_seconds
        async with deadline(timeout, model, "a response"):
            return await acompletion(
                model=model,
                messages=build_messages(model),
                timeout=timeout,
                num_retries=retries,
            )

    async def enhance_stream(
        self, request: EnhanceRequest, resolved_type: str | None = None
    ) -> AsyncGenerator[EnhanceChunk, None]:
        resolved = resolved_type or self.resolve_enhancement_type(request)
        stream = await self.stream_messages(
            lambda model: self._build_messages(request, resolved, model), self._resolve_model(request)
        )
        async for piece in stream.deltas:
            if piece.kind == "text":
                yield EnhanceChunk(delta=piece.text, finish_reason=piece.finish_reason)

    async def stream_messages(self, build_messages: MessagesBuilder, model: str) -> ModelStream:
        """Open a split stream on ``model``, falling back before the first byte.

        ``build_messages`` is called once per model tried, so the fallback
        gets input shaped for it.  A failure while the stream is being read
        is raised as ``LLMServiceError``; it cannot fall back without
        duplicating output.

        The stream timeout is a hard deadline on everything up to the first
        chunk: LiteLLM's thread-pool hop, connection setup, Ollama's queue
        (it sends nothing until a slot frees) and the first token.  LiteLLM's
        own ``timeout=`` is per socket operation and covers none of the time
        spent before its request starts, so it alone let requests hang for
        minutes in the 2026-11-17 outage.  After the first chunk the deadline
        is off: an active generation streams far more often than the ceiling
        and is never cut off.  See also OLLAMA_MAX_QUEUE on the instance,
        which 503s excess queue depth instantly for the same reason.
        """
        try:
            return await self._open_stream(build_messages, model, self._primary_retries(model))
        except Exception as exc:
            model = self._fall_back_or_raise(model, exc)
        try:
            return await self._open_stream(build_messages, model, 3)
        except Exception as exc:
            self._log_llm_error(exc, model)
            raise self._map_exception(exc) from exc

    async def _open_stream(self, build_messages: MessagesBuilder, model: str, retries: int) -> ModelStream:
        timeout = self._settings.llm_stream_timeout_seconds
        response: Any = None
        try:
            async with deadline(timeout, model, "a first chunk"):
                response = await acompletion(
                    model=model,
                    messages=build_messages(model),
                    stream=True,
                    timeout=timeout,
                    num_retries=retries,
                )
                chunks = aiter(response)
                first = await anext(chunks, _END)
        except BaseException:
            await _close_quietly(response)
            raise
        return ModelStream(model, self._read_stream(_resume(first, chunks), model))

    async def _read_stream(self, response: AsyncIterable[Any], model: str) -> AsyncGenerator[StreamDelta, None]:
        try:
            async for piece in split_completion_stream(response):
                yield piece
        except Exception as exc:
            self._log_llm_error(exc, model)
            raise self._map_exception(exc) from exc

    async def get_available_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []

        # Query Ollama for locally available models
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._settings.ollama_base_url}/api/tags")
                resp.raise_for_status()
                for m in resp.json().get("models", []):
                    name = m.get("name", "")
                    if not name:
                        continue
                    models.append(
                        ModelInfo(
                            id=f"ollama_chat/{name}",
                            name=name,
                            provider="ollama",
                            tier="local",
                        )
                    )
        except Exception:
            logging.getLogger(__name__).warning("Failed to fetch models from Ollama")

        # Add cloud provider models if API keys are configured
        if self._settings.anthropic_api_key:
            models.extend(
                [
                    ModelInfo(
                        id="anthropic/claude-haiku-4-5", name="Claude Haiku 4.5", provider="anthropic", tier="fast"
                    ),
                    ModelInfo(
                        id="anthropic/claude-sonnet-4-5", name="Claude Sonnet 4", provider="anthropic", tier="standard"
                    ),
                ]
            )
        if self._settings.openai_api_key:
            models.extend(
                [
                    ModelInfo(id="openai/gpt-4o-mini", name="GPT-4o Mini", provider="openai", tier="fast"),
                    ModelInfo(id="openai/gpt-4o", name="GPT-4o", provider="openai", tier="premium"),
                ]
            )

        # Only advertise what a caller can actually select — same allowlist
        # resolve_allowed_model enforces — so /v1/models never lists a model the
        # LLM endpoints would 400 (cloud/fallback + unserved tags drop out; T1-A).
        allowed = {self._settings.default_model, *self._settings.allowed_models}
        return [m for m in models if m.id in allowed]
