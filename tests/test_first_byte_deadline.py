"""Outage path: a dead GPU tier must spill to the cloud fallback on time.

During the 2026-11-17 GPU outage some requests hung for minutes instead of
falling back after the 30 s stream timeout.  Two causes:

- LiteLLM's ``acompletion`` runs the sync ``completion()`` in the default
  thread pool, and for an ``ollama_chat/*`` model LiteLLM does not know, that
  makes a blocking ``POST /api/show`` (no deadline but the OS connect
  timeout).  None of that time counts against ``timeout=``, and stuck calls
  fill the pool so every later LLM call queues behind them, the cloud
  fallback included.
- ``timeout=`` is a per-socket-operation limit, not a deadline, and
  ``/v1/chat`` passed none at all and had no fallback.

So the service registers its local models with LiteLLM (no ``/api/show``),
and wraps the open and the first chunk in a hard ``asyncio`` deadline, on
every path.
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest
from httpx import AsyncClient
from pydantic import SecretStr

from koleslaw_api.config import Settings
from koleslaw_api.schemas.enhance import EnhanceRequest
from koleslaw_api.services.llm import LLMService, LLMServiceError

FALLBACK = "anthropic/claude-haiku-4-5"
LOCAL = "ollama_chat/prompt-enhance-nemotron-q4:latest"
EXTRA_LOCAL = "ollama_chat/prompt-enhance-overlap:latest"
DEADLINE = 0.2
# Far longer than DEADLINE, far shorter than a hang: a test that fails
# fails in seconds instead of sitting on the suite.
GUARD = 5.0
# Each fix commit removes the marker from the cases it makes pass.
_RED_MODEL_INFO = pytest.mark.xfail(strict=True, reason="LiteLLM looks up unknown Ollama models via /api/show")
_RED_DEADLINE = pytest.mark.xfail(strict=True, reason="timeout= is not a deadline to the first chunk")
_RED_CHAT = pytest.mark.xfail(strict=True, reason="/v1/chat has no deadline and no fallback")


@pytest.fixture
def settings() -> Settings:
    # Overrides the conftest fixture for this module: fallback enabled and a
    # deadline short enough to test in real time.
    return Settings(
        database_url="postgresql+asyncpg://localhost:5432/test",
        redis_url="redis://localhost:6379/0",
        api_key_hash_secret=SecretStr("test-secret"),
        session_secret=SecretStr("test-session-secret"),
        environment="development",
        default_model=LOCAL,
        allowed_models=[EXTRA_LOCAL],
        fallback_model=FALLBACK,
        llm_stream_timeout_seconds=DEADLINE,
        llm_sync_timeout_seconds=DEADLINE,
    )


def _chunk(content: str, finish_reason: str | None = None) -> MagicMock:
    chunk = MagicMock(choices=[MagicMock(delta=MagicMock(content=content), finish_reason=finish_reason)])
    del chunk.choices[0].delta.reasoning_content
    return chunk


async def _fake_stream(text: str = "Cloud answer"):
    yield _chunk(text)
    yield _chunk("", "stop")


async def _stream_that_never_starts():
    await asyncio.Event().wait()
    yield _chunk("never")


async def _stream_with_a_slow_gap():
    yield _chunk("first ")
    await asyncio.sleep(DEADLINE * 2)
    yield _chunk("second", "stop")


def _fake_completion(text: str = "Cloud answer") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 20
    return resp


async def _hang(**_kwargs):
    await asyncio.Event().wait()


async def _local_hangs(**kwargs):
    """acompletion double: the local tier never answers, the cloud does."""
    if kwargs["model"].startswith("ollama_chat/"):
        await _hang()
    return _fake_stream() if kwargs.get("stream") else _fake_completion()


def _service(settings: Settings) -> LLMService:
    return LLMService(settings)


async def _drain(service: LLMService, model: str = LOCAL) -> tuple[str, str]:
    stream = await service.stream_messages(lambda m: [{"role": "user", "content": "hi"}], model)
    text = "".join([piece.text async for piece in stream.deltas if piece.kind == "text"])
    return stream.model, text


# ── No blocking model-info lookup ────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [LOCAL, EXTRA_LOCAL])
async def test_local_completion_makes_no_blocking_model_info_call(settings: Settings, model: str) -> None:
    """LiteLLM asks Ollama's /api/show for any model it does not know, with a
    sync client on a worker thread and no deadline.  A served model must be
    known, so a dead GPU cannot pin a thread or delay the fallback."""
    _service(settings)
    with patch.object(litellm.module_level_client, "post") as sync_post:
        with pytest.raises(Exception):  # noqa: B017 - nothing listens on port 9
            async with asyncio.timeout(GUARD):
                await litellm.acompletion(
                    model=model,
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                    api_base="http://127.0.0.1:9",
                    timeout=GUARD,
                    num_retries=0,
                )
    assert not sync_post.called, [c.kwargs.get("url") for c in sync_post.call_args_list]


# ── Streams: a hard deadline to the first chunk ──────────────────────


@pytest.mark.asyncio
async def test_stream_open_that_hangs_falls_back_at_the_deadline(settings: Settings) -> None:
    """The open itself never returns (thread pool wait, connect, queue)."""
    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_local_hangs)):
        start = time.monotonic()
        async with asyncio.timeout(GUARD):
            model, text = await _drain(service)
    assert model == FALLBACK
    assert text == "Cloud answer"
    assert time.monotonic() - start < DEADLINE * 5


@pytest.mark.asyncio
async def test_stream_first_chunk_that_never_arrives_falls_back(settings: Settings) -> None:
    """The stream opens but no token ever comes: still before the first byte."""

    async def opens_then_stalls(**kwargs):
        if kwargs["model"].startswith("ollama_chat/"):
            return _stream_that_never_starts()
        return _fake_stream()

    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=opens_then_stalls)):
        async with asyncio.timeout(GUARD):
            model, text = await _drain(service)
    assert model == FALLBACK
    assert text == "Cloud answer"


@pytest.mark.asyncio
async def test_fallback_that_hangs_raises_at_the_deadline(settings: Settings) -> None:
    """Both tiers dead: a bounded error, not a hang."""
    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_hang)):
        start = time.monotonic()
        with pytest.raises(LLMServiceError) as excinfo:
            async with asyncio.timeout(GUARD):
                await _drain(service)
    assert excinfo.value.code == "connection_error"
    assert time.monotonic() - start < DEADLINE * 5


@pytest.mark.asyncio
async def test_deadline_does_not_cut_an_active_stream(settings: Settings) -> None:
    """Only the first chunk is on the clock; a long generation is not."""

    async def slow_but_alive(**_kwargs):
        return _stream_with_a_slow_gap()

    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=slow_but_alive)):
        async with asyncio.timeout(GUARD):
            model, text = await _drain(service)
    assert model == LOCAL
    assert text == "first second"


@pytest.mark.asyncio
async def test_empty_stream_is_not_a_failure(settings: Settings) -> None:
    async def empty():
        return
        yield

    async def opens_empty(**_kwargs):
        return empty()

    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=opens_empty)):
        async with asyncio.timeout(GUARD):
            model, text = await _drain(service)
    assert (model, text) == (LOCAL, "")


# ── Sync: a hard deadline on the whole call ──────────────────────────


@pytest.mark.asyncio
async def test_sync_call_that_hangs_falls_back_at_the_deadline(settings: Settings) -> None:
    service = _service(settings)
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_local_hangs)):
        start = time.monotonic()
        async with asyncio.timeout(GUARD):
            result = await service.enhance(EnhanceRequest(prompt="Write a poem", enhancement_type="refine"))
    assert result.model_used == FALLBACK
    assert time.monotonic() - start < DEADLINE * 5


# ── /v1/chat: same deadline and fallback as every other path ─────────


@pytest.mark.asyncio
async def test_chat_stream_falls_back_when_the_local_tier_hangs(client: AsyncClient) -> None:
    with (
        patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_local_hangs)) as mock,
        patch("koleslaw_api.routes.chat.log_usage", new_callable=AsyncMock) as usage,
    ):
        async with asyncio.timeout(GUARD):
            response = await client.post("/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 200
    assert "Cloud answer" in response.text
    assert response.text.strip().endswith("data: [DONE]")
    assert mock.call_args_list[-1].kwargs["model"] == FALLBACK
    # Usage is charged to the model that answered, not the one requested.
    assert usage.call_args.args[2] == FALLBACK


@pytest.mark.asyncio
async def test_chat_stream_reports_a_dead_backend_without_hanging(client: AsyncClient) -> None:
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_hang)):
        async with asyncio.timeout(GUARD):
            response = await client.post("/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 200
    assert "temporarily unavailable" in response.text
    assert response.text.strip().endswith("data: [DONE]")


@pytest.mark.asyncio
async def test_chat_upload_falls_back_when_the_local_tier_hangs(client: AsyncClient) -> None:
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_local_hangs)) as mock:
        async with asyncio.timeout(GUARD):
            response = await client.post(
                "/v1/chat/upload",
                data={"messages": '[{"role": "user", "content": "Hello"}]'},
                files=[("files", ("notes.txt", b"some notes", "text/plain"))],
            )
    assert response.status_code == 200
    assert "Cloud answer" in response.text
    assert mock.call_args_list[-1].kwargs["model"] == FALLBACK


@pytest.mark.asyncio
async def test_chat_sync_falls_back_when_the_local_tier_hangs(client: AsyncClient) -> None:
    with patch("koleslaw_api.services.llm.acompletion", new=AsyncMock(side_effect=_local_hangs)) as mock:
        async with asyncio.timeout(GUARD):
            response = await client.post("/v1/chat/sync", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 200
    assert response.json()["model_used"] == FALLBACK
    assert response.json()["message"]["content"] == "Cloud answer"
    assert mock.call_args_list[-1].kwargs["timeout"] == DEADLINE
