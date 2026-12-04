"""Google ADK (Agent Development Kit) plugin: mask personal data before every model call, restore it after.

::

    from google.adk.apps import App
    from google.adk.agents import Agent
    from redactllm.integrations.google_adk import RedactionPlugin

    agent = Agent(name="support", model="gemini-3-pro", tools=[send_sms])
    app = App(name="support", root_agent=agent, plugins=[RedactionPlugin()])

or ``Runner(agent=agent, app_name=..., session_service=..., plugins=[RedactionPlugin()])``.

One plugin covers every agent in the app and every model ADK can call (Gemini, and others through
``LiteLlm``), because it rewrites ADK's ``LlmRequest`` rather than HTTP requests. Session history
keeps the real values, and only the request sent to the model is masked. The model's reply,
including function-call arguments, is restored before ADK records it, so your tools receive
real data. Streamed (SSE) replies are restored chunk by chunk.

Each model call gets its own placeholder vault, so on a server shared by many users one user's
values can never be restored into another user's reply.

Needs ``google-adk`` (``pip install "redactllm[google-adk]"``).
"""

from __future__ import annotations

import collections
import threading
from typing import Any, Dict, Optional, Tuple

try:
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins.base_plugin import BasePlugin
    from google.genai import types
except ImportError as exc:  # pragma: no cover - exercised only without google-adk
    raise ImportError(
        'redactllm.integrations.google_adk needs Google ADK: pip install "redactllm[google-adk]"'
    ) from exc

from ..core.redactor import Redactor, session
from ..core.vault import StreamRestorer, Vault
from ..http.payloads import RedactionCounter, restore_json
from ._common import guarded_redact

__all__ = ["RedactionPlugin"]


# --------------------------------------------------------------------------- requests


def _redact_part(c: RedactionCounter, part: types.Part) -> types.Part:
    """A new Part with user text masked. Nested objects are shared with session history in ADK,
    so nothing is changed in place."""
    update: Dict[str, Any] = {}
    if isinstance(part.text, str) and part.text:
        update["text"] = c.text(part.text)
    fc = part.function_call
    if fc is not None and fc.args:
        update["function_call"] = fc.model_copy(update={"args": c.deep(fc.args)})
    fr = part.function_response
    if fr is not None and fr.response:
        update["function_response"] = fr.model_copy(update={"response": c.deep(fr.response)})
    ec = part.executable_code
    if ec is not None and ec.code:
        update["executable_code"] = ec.model_copy(update={"code": c.text(ec.code)})
    cr = part.code_execution_result
    if cr is not None and cr.output:
        update["code_execution_result"] = cr.model_copy(update={"output": c.text(cr.output)})
    return part.model_copy(update=update) if update else part


def _redact_content(c: RedactionCounter, content: Any) -> Any:
    if isinstance(content, str):
        return c.text(content)
    if isinstance(content, types.Part):
        return _redact_part(c, content)
    if isinstance(content, types.Content):
        return content.model_copy(update={"parts": [_redact_part(c, p) for p in content.parts or []]})
    if isinstance(content, list):
        return [_redact_content(c, x) for x in content]
    return content


def _redact_request(c: RedactionCounter, llm_request: LlmRequest) -> Tuple[list, Any]:
    # New part lists for the existing Content objects: ADK tracks some contents by identity.
    parts = [[_redact_part(c, p) for p in content.parts or []] for content in llm_request.contents]
    system = None
    config = llm_request.config
    if config is not None and config.system_instruction is not None:
        system = _redact_content(c, config.system_instruction)
    return parts, system


# --------------------------------------------------------------------------- responses


def _restore_part(part: types.Part, vault: Vault, text: Optional[str] = None) -> types.Part:
    update: Dict[str, Any] = {}
    if text is not None:
        update["text"] = text
    elif isinstance(part.text, str) and part.text:
        update["text"] = vault.restore(part.text)
    fc = part.function_call
    if fc is not None and fc.args:
        update["function_call"] = fc.model_copy(update={"args": restore_json(fc.args, vault)})
    ec = part.executable_code
    if ec is not None and ec.code:
        update["executable_code"] = ec.model_copy(update={"code": vault.restore(ec.code)})
    return part.model_copy(update=update) if update else part


class _Call:
    """What one model call needs to restore its reply: the vault, and stream state for partial text."""

    def __init__(self, vault: Vault, invocation_id: Optional[str], actions: Any):
        self.vault = vault
        self.invocation_id = invocation_id
        self.actions = actions
        self.streams: Dict[bool, StreamRestorer] = {}

    def restore_partial_text(self, text: str, thought: bool) -> str:
        if thought not in self.streams:
            self.streams[thought] = StreamRestorer(self.vault)
        return self.streams[thought].feed(text)


def _keys(callback_context: CallbackContext) -> Tuple[tuple, tuple]:
    """Two ways to find a model call's state from its callbacks.

    Exact: newer ADK passes the before- and after-model callbacks of one call the same
    ``actions`` object, and no other call shares it. Fallback (ADK 1.x gives the after-model
    callback a fresh context): the agent, branch and invocation. One agent on one branch makes
    its model calls one after another, so the latest call is the one replying.
    """
    actions = getattr(callback_context, "actions", None)
    inv = getattr(callback_context, "_invocation_context", None)
    agent = getattr(callback_context, "agent_name", None)
    return ("actions", id(actions)), ("agent", callback_context.invocation_id, getattr(inv, "branch", None), agent)


class _Calls:
    """In-flight model calls. Kept out of session state so the original values are never
    persisted or sent anywhere."""

    def __init__(self, max_entries: int = 10_000):
        self._items: collections.OrderedDict[tuple, _Call] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._max = max_entries

    def put(self, callback_context: CallbackContext, call: _Call) -> None:
        with self._lock:
            for key in _keys(callback_context):
                self._items[key] = call
                self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)

    def _find(self, callback_context: CallbackContext) -> Tuple[Optional[tuple], Optional[_Call]]:
        exact, fallback = _keys(callback_context)
        call = self._items.get(exact)
        if call is not None and call.actions is getattr(callback_context, "actions", None):
            return exact, call
        return fallback, self._items.get(fallback)

    def get(self, callback_context: CallbackContext) -> Optional[_Call]:
        with self._lock:
            return self._find(callback_context)[1]

    def pop(self, callback_context: CallbackContext) -> None:
        with self._lock:
            _, call = self._find(callback_context)
            if call is not None:
                for k in [k for k, c in self._items.items() if c is call]:
                    del self._items[k]

    def drop_invocation(self, invocation_id: Optional[str]) -> None:
        with self._lock:
            for k in [k for k, call in self._items.items() if call.invocation_id == invocation_id]:
                del self._items[k]

    def __len__(self) -> int:
        return len({id(c) for c in self._items.values()})


# --------------------------------------------------------------------------- plugin


class RedactionPlugin(BasePlugin):
    """Mask personal data in what the model sees, and put it back in what it returns.

    Uses the global redactllm configuration (policies, custom patterns, ``mode``, ``on_error``,
    ``redactllm.context(known=...)``), or the ``redactor`` you pass.

    With ``on_error="block"`` (the default), a redaction failure raises
    :class:`redactllm.RedactionError` and the model is not called.
    """

    def __init__(self, redactor: Optional[Redactor] = None, name: str = "redactllm"):
        super().__init__(name=name)
        self.redactor = redactor
        self._calls = _Calls()

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        self._calls.pop(callback_context)  # a retried call starts over
        with session():  # a fresh vault per model call
            prepared = guarded_redact("google_adk", self.redactor, lambda c: _redact_request(c, llm_request))
        if prepared is None:
            return None
        (parts, system), vault = prepared
        for content, new_parts in zip(llm_request.contents, parts, strict=True):
            content.parts = new_parts
        if system is not None:
            llm_request.config.system_instruction = system
        actions = getattr(callback_context, "actions", None)
        self._calls.put(callback_context, _Call(vault, callback_context.invocation_id, actions))
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        call = self._calls.get(callback_context)
        content = llm_response.content
        if call is None or content is None or not content.parts:
            return None
        if llm_response.partial:
            parts = [
                _restore_part(p, call.vault, call.restore_partial_text(p.text, bool(p.thought)))
                if isinstance(p.text, str) and p.text
                else _restore_part(p, call.vault)
                for p in content.parts
            ]
        else:  # a complete response carries the whole text, held-back pieces included
            parts = [_restore_part(p, call.vault) for p in content.parts]
        # Replace the content rather than return a new response, so the agent's own
        # after_model_callback still runs, and sees real values.
        llm_response.content = content.model_copy(update={"parts": parts})
        return None

    async def on_model_error_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest, error: Exception
    ) -> Optional[LlmResponse]:
        self._calls.pop(callback_context)
        return None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        self._calls.drop_invocation(getattr(invocation_context, "invocation_id", None))
        return None
