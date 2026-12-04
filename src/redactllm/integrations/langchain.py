"""LangChain agent middleware: mask personal data before every model call, restore it after.

::

    from langchain.agents import create_agent
    from redactllm.integrations.langchain import RedactionMiddleware

    agent = create_agent(model="google_genai:gemini-3-pro", tools=[...], middleware=[RedactionMiddleware()])

Works with every chat model LangChain supports, because it rewrites LangChain messages rather
than HTTP requests. The agent's state keeps the real values, and only the copy sent to the model
is masked. The model's reply, including tool-call arguments and structured output, is restored
before it reaches the state, so your tools receive real data.

Needs ``langchain>=1.0`` (``pip install "redactllm[langchain]"``).
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Optional

try:
    from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
    from langchain_core.messages import AIMessage, BaseMessage
except ImportError as exc:  # pragma: no cover - exercised only without langchain
    raise ImportError(
        'redactllm.integrations.langchain needs LangChain 1.0 or newer: pip install "redactllm[langchain]"'
    ) from exc

try:  # newer LangChain 1.x only
    from langchain.agents.middleware import ExtendedModelResponse
except ImportError:  # pragma: no cover
    ExtendedModelResponse = None  # type: ignore[assignment,misc]

from ..core.redactor import Redactor
from ..core.vault import Vault
from ..http.payloads import RedactionCounter, redact_content, restore_json
from ._common import guarded_redact

logger = logging.getLogger("redactllm")

__all__ = ["RedactionMiddleware"]


# --------------------------------------------------------------------------- requests


def _redact_blocks(c: RedactionCounter, content: Any) -> Any:
    """String content, or a list of content blocks (provider-native or LangChain standard)."""
    content = redact_content(c, content)  # text, Anthropic tool_use / tool_result
    if not isinstance(content, list):
        return content
    out = []
    for block in content:
        if isinstance(block, dict):
            block = dict(block)
            btype = block.get("type")
            if btype == "tool_call" and isinstance(block.get("args"), dict):  # LangChain standard block
                block["args"] = c.deep(block["args"])
            if btype == "reasoning" and isinstance(block.get("reasoning"), str):
                block["reasoning"] = c.text(block["reasoning"])
            if btype == "thinking" and isinstance(block.get("thinking"), str):
                block["thinking"] = c.text(block["thinking"])
        out.append(block)
    return out


def _redact_message(c: RedactionCounter, msg: BaseMessage) -> BaseMessage:
    update: dict = {"content": _redact_blocks(c, msg.content)}
    if isinstance(msg, AIMessage):
        if msg.tool_calls:
            update["tool_calls"] = [dict(tc, args=c.deep(tc.get("args") or {})) for tc in msg.tool_calls]
        if msg.invalid_tool_calls:
            update["invalid_tool_calls"] = [
                dict(tc, args=c.text(tc["args"])) if isinstance(tc.get("args"), str) else tc
                for tc in msg.invalid_tool_calls
            ]
        calls = msg.additional_kwargs.get("tool_calls")
        if isinstance(calls, list):  # OpenAI raw form some integrations still read
            kwargs = dict(msg.additional_kwargs)
            kwargs["tool_calls"] = [_redact_raw_call(c, tc) for tc in calls]
            update["additional_kwargs"] = kwargs
    return msg.model_copy(update=update)


def _redact_raw_call(c: RedactionCounter, tc: Any) -> Any:
    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
        fn = tc["function"]
        if isinstance(fn.get("arguments"), str):
            return dict(tc, function=dict(fn, arguments=c.text(fn["arguments"])))
    return tc


# --------------------------------------------------------------------------- responses


def _restore_message(msg: BaseMessage, vault: Vault) -> BaseMessage:
    update: dict = {"content": restore_json(msg.content, vault)}
    if isinstance(msg, AIMessage):
        if msg.tool_calls:
            update["tool_calls"] = [dict(tc, args=restore_json(tc.get("args") or {}, vault)) for tc in msg.tool_calls]
        if msg.invalid_tool_calls:
            update["invalid_tool_calls"] = [
                dict(tc, args=vault.restore_json_text(tc["args"])) if isinstance(tc.get("args"), str) else tc
                for tc in msg.invalid_tool_calls
            ]
        if msg.additional_kwargs:
            update["additional_kwargs"] = restore_json(msg.additional_kwargs, vault)
    elif msg.additional_kwargs:
        update["additional_kwargs"] = restore_json(msg.additional_kwargs, vault)
    return msg.model_copy(update=update)


def _restore_structured(value: Any, vault: Vault) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, str)):
        return restore_json(value, vault)
    dump = getattr(value, "model_dump", None)
    if callable(dump):  # pydantic model
        try:
            return type(value).model_validate(restore_json(dump(), vault))
        except Exception:  # noqa: BLE001 - a model that won't re-validate keeps its placeholders
            logger.warning(
                "redactllm: could not restore structured output of type %s; it keeps placeholders",
                type(value).__name__,
            )
            return value
    return value


def _restore_result(result: Any, vault: Vault) -> Any:
    if ExtendedModelResponse is not None and isinstance(result, ExtendedModelResponse):
        return ExtendedModelResponse(
            model_response=_restore_result(result.model_response, vault), command=result.command
        )
    if isinstance(result, ModelResponse):
        return ModelResponse(
            result=[_restore_message(m, vault) for m in result.result],
            structured_response=_restore_structured(result.structured_response, vault),
        )
    if isinstance(result, BaseMessage):
        return _restore_message(result, vault)
    return result


# --------------------------------------------------------------------------- middleware


class RedactionMiddleware(AgentMiddleware):
    """Mask personal data in what the model sees, and put it back in what it returns.

    Uses the global redactllm configuration (policies, custom patterns, ``mode``, ``on_error``,
    ``redactllm.context(known=...)`` and ``redactllm.session()``), or the ``redactor`` you pass.

    With ``on_error="block"`` (the default), a redaction failure raises
    :class:`redactllm.RedactionError` and the model is not called.
    """

    def __init__(self, redactor: Optional[Redactor] = None):
        super().__init__()
        self.redactor = redactor

    def _prepare(self, request: ModelRequest) -> tuple:
        def run(c: RedactionCounter) -> dict:
            overrides: dict = {"messages": [_redact_message(c, m) for m in request.messages]}
            if request.system_message is not None:
                overrides["system_message"] = _redact_message(c, request.system_message)
            return overrides

        prepared = guarded_redact("langchain", self.redactor, run)
        if prepared is None:
            return request, None
        overrides, vault = prepared
        return request.override(**overrides), vault

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Any]) -> Any:
        new_request, vault = self._prepare(request)
        result = handler(new_request)
        return result if vault is None else _restore_result(result, vault)

    async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[Any]]) -> Any:
        new_request, vault = self._prepare(request)
        result = await handler(new_request)
        return result if vault is None else _restore_result(result, vault)
