"""Shared plumbing for framework integrations: mode, failure policy, audit, streaming restore."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

from ..core.config import default_redactor, effective_mode, emit_audit, get_config
from ..core.redactor import Redactor
from ..core.vault import StreamRestorer, Vault
from ..exceptions import RedactionError
from ..http.payloads import RedactionCounter

logger = logging.getLogger("redactllm")

T = TypeVar("T")


def guarded_redact(
    integration: str,
    redactor: Optional[Redactor],
    fn: Callable[[RedactionCounter], T],
) -> Optional[Tuple[T, Vault]]:
    """Run ``fn`` (which redacts through the counter it's given) under redactllm's global rules.

    Returns ``(redacted, vault)`` when the redacted version should be sent, or ``None`` to send
    the original unchanged (mode ``off`` or ``detect``, nothing found, or ``on_error="passthrough"``
    after a failure). With ``on_error="block"`` a failure raises :class:`RedactionError`.
    """
    mode = effective_mode()
    if mode == "off":
        return None
    r = redactor or default_redactor()
    vault = r.request_vault()  # per call: one user's values can't reach another's response
    counter = RedactionCounter(r, vault)
    try:
        redacted = fn(counter)
    except Exception as exc:
        if get_config().on_error == "passthrough":
            logger.warning(
                "redactllm: redaction failed in %s; sending the original (on_error=passthrough)", integration
            )
            return None
        logger.exception("redactllm: redaction failed in %s", integration)
        raise RedactionError(
            f"redactllm blocked this request because redaction failed ({type(exc).__name__}). Nothing was sent. "
            "Set redactllm.configure(on_error='passthrough') to send unredacted requests instead."
        ) from exc
    emit_audit({"direction": "request", "mode": mode, "integration": integration, "counts": counter.counts})
    if mode == "detect" or (not counter.counts and len(vault) == 0):
        return None
    return redacted, vault


# --------------------------------------------------------------------------- OpenAI-style stream chunks


class ChunkRestorer:
    """Restores placeholders in OpenAI-style streamed chunks (LiteLLM's ``ModelResponseStream``):
    ``choices[i].delta.content`` and ``choices[i].delta.tool_calls[j].function.arguments``.

    A placeholder split across chunks is held back and released in the next chunk, or in the
    chunk that carries ``finish_reason``.
    """

    def __init__(self, vault: Vault):
        self.vault = vault
        self._text: Dict[Tuple[int, str], StreamRestorer] = {}
        self._args: Dict[Tuple[int, int], StreamRestorer] = {}

    def _restorer(self, store: dict, key: tuple, json_text: bool) -> StreamRestorer:
        if key not in store:
            store[key] = StreamRestorer(self.vault, json_text=json_text)
        return store[key]

    def process(self, chunk: Any) -> Any:
        for choice in getattr(chunk, "choices", None) or []:
            ci = getattr(choice, "index", 0) or 0
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            for field in ("content", "reasoning_content"):
                value = getattr(delta, field, None)
                if isinstance(value, str) and value:
                    setattr(delta, field, self._restorer(self._text, (ci, field), False).feed(value))
            for tc in getattr(delta, "tool_calls", None) or []:
                fn = getattr(tc, "function", None)
                args = getattr(fn, "arguments", None) if fn is not None else None
                if isinstance(args, str) and args:
                    ti = getattr(tc, "index", 0) or 0
                    fn.arguments = self._restorer(self._args, (ci, ti), True).feed(args)
            if getattr(choice, "finish_reason", None):
                self._flush_into(ci, delta)
        return chunk

    def _flush_into(self, ci: int, delta: Any) -> None:
        for (c, field), r in list(self._text.items()):
            if c == ci and r.pending:
                setattr(delta, field, (getattr(delta, field, None) or "") + r.flush())
        for (c, ti), r in list(self._args.items()):
            if c != ci or not r.pending:
                continue
            tail = r.flush()
            calls = getattr(delta, "tool_calls", None) or []
            match = next((tc for tc in calls if (getattr(tc, "index", 0) or 0) == ti), None)
            if match is not None and getattr(match, "function", None) is not None:
                match.function.arguments = (match.function.arguments or "") + tail
            else:
                calls = list(calls) + [_delta_tool_call(ti, tail)]
                delta.tool_calls = calls

    def leftover(self) -> bool:
        return any(r.pending for r in self._text.values()) or any(r.pending for r in self._args.values())

    def flush_chunk(self, last: Any) -> Any:
        """A copy of ``last`` carrying any text still held back (for streams with no finish_reason)."""
        import copy

        chunk = copy.deepcopy(last)
        for choice in getattr(chunk, "choices", None) or []:
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            delta.content = None
            if hasattr(delta, "reasoning_content"):
                delta.reasoning_content = None
            delta.tool_calls = None
            self._flush_into(getattr(choice, "index", 0) or 0, delta)
        return chunk


def _delta_tool_call(index: int, arguments: str) -> Any:
    try:
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        return ChatCompletionDeltaToolCall(index=index, function=Function(arguments=arguments, name=None))
    except Exception:  # noqa: BLE001  # pragma: no cover - only without litellm
        from types import SimpleNamespace

        return SimpleNamespace(index=index, id=None, type="function", function=SimpleNamespace(arguments=arguments))
