"""LiteLLM: drop-in ``completion``/``acompletion`` for the SDK, and a guardrail for the Proxy.

SDK: use these in place of ``litellm.completion`` / ``litellm.acompletion``. They work for every
provider LiteLLM supports (OpenAI, Anthropic, Gemini, Bedrock, Ollama, OpenRouter...), with or
without streaming::

    from redactllm.integrations import litellm as rl

    resp = rl.completion(model="anthropic/claude-sonnet-5-5", messages=[...])

Proxy: add the guardrail to ``config.yaml``::

    guardrails:
      - guardrail_name: redactllm
        litellm_params:
          guardrail: redactllm.integrations.litellm.RedactLLMGuardrail
          mode: [pre_call, post_call]
          default_on: true

The guardrail masks ``/chat/completions`` requests before they reach the provider and restores
the response, streamed or not. Other endpoints pass through unchanged.

Needs ``litellm`` (``pip install "redactllm[litellm]"``).
"""

from __future__ import annotations

import collections
import logging
import threading
from typing import Any, AsyncIterator, Iterator, Optional, Tuple

try:
    import litellm as _litellm
except ImportError as exc:  # pragma: no cover - exercised only without litellm
    raise ImportError('redactllm.integrations.litellm needs LiteLLM: pip install "redactllm[litellm]"') from exc

from ..core.redactor import Redactor
from ..core.vault import Vault
from ..http.payloads import RedactionCounter, redact_openai_chat
from ._common import ChunkRestorer, guarded_redact

logger = logging.getLogger("redactllm")

__all__ = ["completion", "acompletion", "redact_messages", "restore_response", "RedactLLMGuardrail"]


# --------------------------------------------------------------------------- shared helpers


def _redact_chat(c: RedactionCounter, messages: Any) -> Any:
    body = {"messages": messages}
    redact_openai_chat(c, body)
    return body["messages"]


def redact_messages(
    messages: Any, *, redactor: Optional[Redactor] = None, integration: str = "litellm"
) -> Optional[Tuple[Any, Vault]]:
    """Redact OpenAI-format ``messages``. Returns ``(messages, vault)``, or ``None`` to send the
    originals (mode off/detect, nothing found, or a failure with ``on_error="passthrough"``)."""
    if not isinstance(messages, list):
        return None
    return guarded_redact(integration, redactor, lambda c: _redact_chat(c, messages))


def restore_response(response: Any, vault: Vault) -> Any:
    """Restore placeholders in a LiteLLM ``ModelResponse`` (content, reasoning, tool-call arguments)."""
    for choice in getattr(response, "choices", None) or []:
        msg = getattr(choice, "message", None)
        if msg is None:
            continue
        for field in ("content", "reasoning_content"):
            value = getattr(msg, field, None)
            if isinstance(value, str):
                setattr(msg, field, vault.restore(value))
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if fn is not None and isinstance(getattr(fn, "arguments", None), str):
                fn.arguments = vault.restore_json_text(fn.arguments)
        fc = getattr(msg, "function_call", None)
        if fc is not None and isinstance(getattr(fc, "arguments", None), str):
            fc.arguments = vault.restore_json_text(fc.arguments)
    return response


class _Stream:
    """Wraps LiteLLM's stream wrapper, restoring each chunk. Other attributes pass through."""

    def __init__(self, inner: Any, vault: Vault):
        self._inner = inner
        self._restorer = ChunkRestorer(vault)
        self._sync_gen: Optional[Iterator[Any]] = None
        self._async_gen: Optional[AsyncIterator[Any]] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __iter__(self) -> _Stream:
        return self

    def __next__(self) -> Any:
        if self._sync_gen is None:
            self._sync_gen = self._iter()
        return next(self._sync_gen)

    def _iter(self) -> Iterator[Any]:
        last = None
        for chunk in self._inner:
            last = self._restorer.process(chunk)
            yield last
        if last is not None and self._restorer.leftover():
            yield self._restorer.flush_chunk(last)

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> Any:
        if self._async_gen is None:
            self._async_gen = self._aiter()
        return await self._async_gen.__anext__()

    async def _aiter(self) -> AsyncIterator[Any]:
        last = None
        async for chunk in self._inner:
            last = self._restorer.process(chunk)
            yield last
        if last is not None and self._restorer.leftover():
            yield self._restorer.flush_chunk(last)


def _split_messages(args: tuple, kwargs: dict) -> Tuple[Any, bool]:
    if "messages" in kwargs:
        return kwargs["messages"], True
    if len(args) > 1:
        return args[1], False
    return None, True


def _prepare(args: tuple, kwargs: dict, redactor: Optional[Redactor]) -> Tuple[tuple, dict, Optional[Vault]]:
    messages, by_keyword = _split_messages(args, kwargs)
    prepared = redact_messages(messages, redactor=redactor)
    if prepared is None:
        return args, kwargs, None
    new_messages, vault = prepared
    if by_keyword:
        kwargs = dict(kwargs, messages=new_messages)
    else:
        args = (args[0], new_messages) + tuple(args[2:])
    return args, kwargs, vault


# --------------------------------------------------------------------------- SDK


def completion(*args: Any, redactor: Optional[Redactor] = None, **kwargs: Any) -> Any:
    """``litellm.completion`` with personal data masked in the request and restored in the reply."""
    args, kwargs, vault = _prepare(args, kwargs, redactor)
    response = _litellm.completion(*args, **kwargs)
    if vault is None:
        return response
    if kwargs.get("stream"):
        return _Stream(response, vault)
    return restore_response(response, vault)


async def acompletion(*args: Any, redactor: Optional[Redactor] = None, **kwargs: Any) -> Any:
    """``litellm.acompletion`` with personal data masked in the request and restored in the reply."""
    args, kwargs, vault = _prepare(args, kwargs, redactor)
    response = await _litellm.acompletion(*args, **kwargs)
    if vault is None:
        return response
    if kwargs.get("stream"):
        return _Stream(response, vault)
    return restore_response(response, vault)


# --------------------------------------------------------------------------- Proxy guardrail

from litellm.integrations.custom_guardrail import CustomGuardrail  # noqa: E402

_CHAT_CALL_TYPES = {"completion", "acompletion"}


class _Vaults:
    """Vaults for in-flight proxy requests, keyed by LiteLLM's call id. Kept out of the request
    dict so the original values can't end up in logs or be forwarded to the provider."""

    def __init__(self, max_entries: int = 10_000):
        self._items: collections.OrderedDict[str, Vault] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._max = max_entries

    def put(self, key: str, vault: Vault) -> None:
        with self._lock:
            self._items[key] = vault
            while len(self._items) > self._max:
                self._items.popitem(last=False)

    def get(self, key: Optional[str]) -> Optional[Vault]:
        with self._lock:
            return self._items.get(key) if key else None

    def pop(self, key: Optional[str]) -> Optional[Vault]:
        with self._lock:
            return self._items.pop(key, None) if key else None


def _call_id(data: dict) -> Optional[str]:
    cid = data.get("litellm_call_id")
    return str(cid) if cid else None


class RedactLLMGuardrail(CustomGuardrail):
    """LiteLLM Proxy guardrail: masks chat requests before the provider sees them and restores
    the response for the caller. Each request gets its own placeholder numbering, so one
    caller's values can never be restored into another caller's response."""

    def __init__(self, redactor: Optional[Redactor] = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.redactor = redactor
        self._vaults = _Vaults()

    async def async_pre_call_hook(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: Any) -> Any:
        if str(call_type) not in _CHAT_CALL_TYPES and getattr(call_type, "value", None) not in _CHAT_CALL_TYPES:
            return data
        if not isinstance(data.get("messages"), list):
            return data
        from ..core.redactor import session

        if not _call_id(data):
            import uuid

            data["litellm_call_id"] = str(uuid.uuid4())
        with session():  # a fresh vault per request
            prepared = guarded_redact("litellm_proxy", self.redactor, lambda c: _redact_chat(c, data["messages"]))
        if prepared is None:
            return data
        messages, vault = prepared
        data["messages"] = messages
        self._vaults.put(_call_id(data), vault)
        return data

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
        vault = self._vaults.pop(_call_id(data))
        if vault is not None:
            restore_response(response, vault)
        return response

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: Any, response: Any, request_data: dict
    ) -> AsyncIterator[Any]:
        vault = self._vaults.pop(_call_id(request_data))
        if vault is None:
            async for chunk in response:
                yield chunk
            return
        restorer = ChunkRestorer(vault)
        last = None
        async for chunk in response:
            last = restorer.process(chunk)
            yield last
        if last is not None and restorer.leftover():
            yield restorer.flush_chunk(last)

    async def async_post_call_failure_hook(self, request_data: dict, *args: Any, **kwargs: Any) -> Any:
        self._vaults.pop(_call_id(request_data))
        return None
