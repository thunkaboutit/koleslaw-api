import base64
import json
import logging
import time
import uuid

import filetype
import litellm
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from koleslaw_api.prompts.system import get_chat_system_prompt
from koleslaw_api.schemas.chat import ChatChunk, ChatMessage, ChatRequest, ChatResponse
from koleslaw_api.services.auth import get_llm_api_key
from koleslaw_api.services.llm import (
    SUPPORTED_IMAGE_MIMES,
    LLMService,
    resolve_allowed_model,
    resolve_attachment_model,
    user_facing_llm_error,
)
from koleslaw_api.services.reasoning import split_reasoning
from koleslaw_api.services.sse import sse_event
from koleslaw_api.services.usage import log_usage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["chat"])

# ── File upload constraints ──────────────────────────────────────────
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_FILE_COUNT = 5
# Caller-supplied text echoed back in an error is capped, same reason as
# _MAX_MODEL_ECHO in services/llm.py.
MAX_FILENAME_ECHO = 80

# MIME type prefixes that are blocked (archives / compressed formats)
BLOCKED_MIME_PREFIXES: tuple[str, ...] = (
    "application/zip",
    "application/gzip",
    "application/x-tar",
    "application/x-bzip2",
    "application/x-xz",
    "application/x-7z-compressed",
    "application/x-rar-compressed",
    "application/vnd.rar",
    "application/zstd",
    "application/x-lz4",
    "application/x-iso9660-image",
    "application/x-apple-diskimage",
    "application/java-archive",
)


def _build_messages(body: ChatRequest) -> list[dict[str, str]]:
    system_prompt = get_chat_system_prompt(body.context)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in body.messages:
        messages.append({"role": msg.role, "content": msg.content})
    return messages


# ── File helpers ─────────────────────────────────────────────────────


async def _read_and_validate(upload: UploadFile) -> tuple[bytes, str]:
    """Read file bytes, enforce size limit, detect MIME via magic bytes, and block archives.

    Returns (data, detected_mime).
    """
    data = await upload.read()

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File '{upload.filename}' exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB limit.",
        )

    # Detect real type from file content, not from the extension or Content-Type header
    kind = filetype.guess(data)
    detected_mime = kind.mime if kind else None

    if detected_mime and detected_mime in BLOCKED_MIME_PREFIXES:
        raise HTTPException(
            status_code=422,
            detail=f"Compressed/archive files are not supported (detected: {detected_mime}).",
        )

    # Use the detected MIME when available, fall back to the browser-supplied header
    mime = detected_mime or upload.content_type or "application/octet-stream"
    return data, mime


def _file_to_content_block(data: bytes, mime: str, filename: str) -> dict:
    """Convert file bytes to a litellm-compatible content block.

    If filetype couldn't identify the file (kind is None), it's almost certainly
    text-based (source code, markdown, config, etc.) since filetype only recognises
    binary formats.  We also check the MIME for an explicit text/* prefix.
    """
    is_text = mime.startswith("text/") or mime == "application/octet-stream"

    if is_text:
        text = data.decode("utf-8", errors="replace")
        return {"type": "text", "text": f"[Attached file: {filename}]\n\n{text}"}

    # Every other binary type used to be base64-encoded into an image_url block
    # too, which no model accepts — a PDF or a video failed deep inside the
    # provider after we had already encoded and sent the whole thing. Refuse it
    # here instead, before any of that cost is paid.
    if mime not in SUPPORTED_IMAGE_MIMES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"'{filename[:MAX_FILENAME_ECHO]}' ({mime}) can't be used as an attachment. "
                "Attach a JPEG, PNG, GIF or WebP image, or a text file."
            ),
        )

    # Images: base64-encode as an image_url block for a vision-capable model.
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _build_messages_with_files(
    body: ChatRequest,
    file_blocks: list[dict],
) -> list[dict]:
    """Build the LLM message list, attaching file content blocks to the last user message."""
    system_prompt = get_chat_system_prompt(body.context)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    for i, msg in enumerate(body.messages):
        is_last_user = i == len(body.messages) - 1 and msg.role == "user"
        if is_last_user and file_blocks:
            # Convert to multimodal content array
            content: list[dict] = [{"type": "text", "text": msg.content}] + file_blocks
            messages.append({"role": msg.role, "content": content})
        else:
            messages.append({"role": msg.role, "content": msg.content})

    return messages


# ── Streaming helper ─────────────────────────────────────────────────


class _Served:
    """The model that actually answered, for the usage log after the stream."""

    def __init__(self, model: str) -> None:
        self.model = model


async def _stream_chat(llm: LLMService, served: _Served, messages: list[dict], collected: list[str]):
    """Shared SSE generator used by both endpoints.

    The stream opens through LLMService, so chat gets the same first-chunk
    deadline and cloud fallback as enhance and sessions.  It used to call
    LiteLLM directly with no timeout and no fallback, and hung for minutes
    when the GPU tier was down.  The same messages go to either model: the
    chat system prompt is sent to the local model too.
    """
    try:
        stream = await llm.stream_messages(lambda _model: messages, served.model)
        served.model = stream.model
        async for piece in stream.deltas:
            if piece.kind == "text":
                collected.append(piece.text)
            chat_chunk = ChatChunk(delta=piece.text, finish_reason=piece.finish_reason, type=piece.kind)
            yield sse_event(chat_chunk.model_dump_json())
        yield sse_event("[DONE]")
    except Exception as exc:
        # The raw provider exception used to be streamed to the caller verbatim,
        # which disclosed backend identity, model tags and upstream JSON. It
        # still goes to the log in full; the client gets the sanitised line.
        logger.exception("Chat stream failed")
        error_chunk = ChatChunk(delta=f"\n\n[{user_facing_llm_error(exc)}]", finish_reason="stop")
        yield sse_event(error_chunk.model_dump_json())
        yield sse_event("[DONE]")


# ── Endpoints ────────────────────────────────────────────────────────


@router.post("/chat")
async def chat_stream(
    request: Request,
    body: ChatRequest,
    api_key_id: uuid.UUID | None = Depends(get_llm_api_key),  # noqa: B008
) -> StreamingResponse:
    served = _Served(resolve_allowed_model(body.model, request.app.state.settings))
    messages = _build_messages(body)
    collected: list[str] = []
    start = time.monotonic()

    async def after_stream():
        latency_ms = int((time.monotonic() - start) * 1000)
        full_response = "".join(collected)
        try:
            input_tokens = litellm.token_counter(model=served.model, messages=messages)
            output_tokens = litellm.token_counter(model=served.model, text=full_response)
        except Exception:
            input_tokens = 0
            output_tokens = 0
        await log_usage(
            request.app.state.db_session_factory,
            api_key_id,
            served.model,
            "chat",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=False,
            latency_ms=latency_ms,
        )

    response = StreamingResponse(
        _stream_chat(request.app.state.llm_service, served, messages, collected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    response.background = after_stream  # type: ignore[assignment]
    return response


@router.post("/chat/upload")
async def chat_stream_with_files(
    request: Request,
    messages: str = Form(...),
    files: list[UploadFile] = File(default=[]),  # noqa: B008
    model: str | None = Form(default=None),
    context: str | None = Form(default=None),
    api_key_id: uuid.UUID | None = Depends(get_llm_api_key),  # noqa: B008
) -> StreamingResponse:
    """Chat endpoint that accepts file attachments via multipart/form-data.

    The `messages` field is a JSON-encoded array of ChatMessage objects.
    Files are validated for type and size, then forwarded to the LLM as
    content blocks alongside the last user message.
    """
    # Parse the JSON-encoded messages field
    try:
        raw = json.loads(messages)
        parsed_messages = [ChatMessage(**m) for m in raw]
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid messages JSON: {exc}") from exc

    # Validate the caller-supplied model before doing any file work (T1-A).
    resolved_model = resolve_allowed_model(model, request.app.state.settings)

    if len(files) > MAX_FILE_COUNT:
        raise HTTPException(status_code=422, detail=f"Too many files. Maximum is {MAX_FILE_COUNT}.")

    # Read, validate (magic-byte type detection + size), and convert to content blocks
    file_blocks: list[dict] = []
    for f in files:
        data, mime = await _read_and_validate(f)
        block = _file_to_content_block(data, mime, f.filename or "attachment")
        file_blocks.append(block)

    # An image can only run on a vision-capable model, and the self-hosted
    # default is a text-only fine-tune that answers one with a 400. Route it to
    # the cloud tier, or refuse when the caller is on the anonymous playground
    # key. This happens before after_stream is defined so usage is logged
    # against the model that actually served the request.
    if any(block.get("type") == "image_url" for block in file_blocks):
        resolved_model = resolve_attachment_model(
            resolved_model,
            request.app.state.settings,
            getattr(request.state, "api_key_plan", None),
        )

    body = ChatRequest(messages=parsed_messages, model=model, context=context)
    llm_messages = _build_messages_with_files(body, file_blocks)
    served = _Served(resolved_model)
    collected: list[str] = []
    start = time.monotonic()

    async def after_stream():
        latency_ms = int((time.monotonic() - start) * 1000)
        full_response = "".join(collected)
        try:
            input_tokens = litellm.token_counter(model=served.model, messages=llm_messages)
            output_tokens = litellm.token_counter(model=served.model, text=full_response)
        except Exception:
            input_tokens = 0
            output_tokens = 0
        await log_usage(
            request.app.state.db_session_factory,
            api_key_id,
            served.model,
            "chat",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=False,
            latency_ms=latency_ms,
        )

    response = StreamingResponse(
        _stream_chat(request.app.state.llm_service, served, llm_messages, collected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    response.background = after_stream  # type: ignore[assignment]
    return response


@router.post("/chat/sync")
async def chat_sync(
    request: Request,
    body: ChatRequest,
    api_key_id: uuid.UUID | None = Depends(get_llm_api_key),  # noqa: B008
) -> ChatResponse:
    llm: LLMService = request.app.state.llm_service
    messages = _build_messages(body)

    start = time.monotonic()
    model, response = await llm.complete_messages(
        lambda _model: messages, resolve_allowed_model(body.model, request.app.state.settings)
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    content = split_reasoning(response.choices[0].message.content).text
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens

    await log_usage(
        request.app.state.db_session_factory,
        api_key_id,
        model,
        "chat",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached=False,
        latency_ms=latency_ms,
    )

    return ChatResponse(
        message=ChatMessage(role="assistant", content=content),
        model_used=model,
        usage={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    )
