"""LangChain agent middleware, with a real create_agent graph and a fake chat model (no network)."""

from typing import Any, List

import pytest

import redactllm

pytest.importorskip("langchain.agents.middleware")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from redactllm.integrations.langchain import RedactionMiddleware  # noqa: E402

PHONE = "98450 12345"
MSG = f"I'm Ravi, call me on {PHONE} or mail ravi@example.com"


class ScriptedModel(BaseChatModel):
    """Records every prompt it receives and answers from a script (functions of the prompt)."""

    script: List[Any]
    seen: List[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        step = self.script[len(self.seen) - 1]
        return ChatResult(generations=[ChatGeneration(message=step(messages))])


def last_text(messages) -> str:
    return messages[-1].content


def test_masks_prompt_and_restores_reply():
    model = ScriptedModel(script=[lambda ms: AIMessage(content="Sure, I'll call " + last_text(ms).split("on ")[1])])
    agent = create_agent(model=model, system_prompt="Help the user.", middleware=[RedactionMiddleware()])
    out = agent.invoke({"messages": [HumanMessage(MSG)]})

    sent = model.seen[0]
    assert PHONE not in sent[-1].content and "ravi@example.com" not in sent[-1].content
    assert "<PHONE_1>" in sent[-1].content and "<EMAIL_1>" in sent[-1].content
    # the state keeps real values, and the reply is restored
    assert out["messages"][0].content == MSG
    assert PHONE in out["messages"][-1].content and "<PHONE_1>" not in out["messages"][-1].content


def test_tools_receive_real_values_and_tool_results_are_masked():
    calls = []

    @tool
    def send_sms(phone: str, text: str) -> str:
        """Send an SMS."""
        calls.append(phone)
        return f"sent to {phone}"

    def first(ms):
        return AIMessage(
            content="",
            tool_calls=[{"name": "send_sms", "args": {"phone": "<PHONE_1>", "text": "hi"}, "id": "t1"}],
        )

    model = ScriptedModel(script=[first, lambda ms: AIMessage(content="Done: " + ms[-1].content)])
    agent = create_agent(model=model, tools=[send_sms], middleware=[RedactionMiddleware()])
    out = agent.invoke({"messages": [HumanMessage(MSG)]})

    assert calls == [PHONE]  # the tool got the real number
    second_prompt = model.seen[1]
    # on the second call, the model sees its own tool call and the tool result masked again
    assert second_prompt[-2].tool_calls[0]["args"]["phone"] == "<PHONE_1>"
    assert PHONE not in second_prompt[-1].content and "<PHONE_1>" in second_prompt[-1].content
    assert out["messages"][-1].content == f"Done: sent to {PHONE}"


def test_content_blocks_and_system_prompt():
    model = ScriptedModel(script=[lambda ms: AIMessage(content=[{"type": "text", "text": "Mail <EMAIL_1> sent"}])])
    agent = create_agent(
        model=model, system_prompt="The user's email is ravi@example.com", middleware=[RedactionMiddleware()]
    )
    out = agent.invoke({"messages": [HumanMessage([{"type": "text", "text": MSG}])]})

    sent = model.seen[0]
    assert "ravi@example.com" not in sent[0].content and "<EMAIL_1>" in sent[0].content
    assert "<PHONE_1>" in sent[-1].content[0]["text"]
    assert out["messages"][-1].content[0]["text"] == "Mail ravi@example.com sent"


def test_detect_mode_sends_original_and_reports(caplog):
    events = []
    redactllm.on_redact(events.append)
    redactllm.configure(mode="detect")
    model = ScriptedModel(script=[lambda ms: AIMessage(content="ok")])
    create_agent(model=model, middleware=[RedactionMiddleware()]).invoke({"messages": [HumanMessage(MSG)]})
    assert model.seen[0][-1].content == MSG
    assert events and events[0]["integration"] == "langchain"
    assert events[0]["counts"] == {"PERSON": 1, "PHONE": 1, "EMAIL": 1}


def test_off_switch(monkeypatch):
    monkeypatch.setenv("REDACTLLM_MODE", "off")
    model = ScriptedModel(script=[lambda ms: AIMessage(content="ok")])
    create_agent(model=model, middleware=[RedactionMiddleware()]).invoke({"messages": [HumanMessage(MSG)]})
    assert model.seen[0][-1].content == MSG


def test_failure_blocks_by_default(monkeypatch):
    model = ScriptedModel(script=[lambda ms: AIMessage(content="ok")])
    mw = RedactionMiddleware()
    monkeypatch.setattr(redactllm.engine.Redactor, "redact", lambda *a, **k: 1 / 0)
    with pytest.raises(redactllm.RedactionError):
        create_agent(model=model, middleware=[mw]).invoke({"messages": [HumanMessage(MSG)]})
    assert model.seen == []  # nothing reached the model


def test_failure_passthrough(monkeypatch):
    redactllm.configure(on_error="passthrough")
    model = ScriptedModel(script=[lambda ms: AIMessage(content="ok")])
    monkeypatch.setattr(redactllm.engine.Redactor, "redact", lambda *a, **k: 1 / 0)
    create_agent(model=model, middleware=[RedactionMiddleware()]).invoke({"messages": [HumanMessage(MSG)]})
    assert model.seen[0][-1].content == MSG


def test_structured_output_is_restored():
    from langchain_core.messages import AIMessage as AI
    from pydantic import BaseModel

    class Contact(BaseModel):
        phone: str

    from langchain.agents.middleware import ModelResponse

    mw = RedactionMiddleware()
    req_vault = redactllm.redact(MSG)  # registers <PHONE_1> in the shared vault
    assert "<PHONE_1>" in req_vault.text
    restored = mw.wrap_model_call(
        _request(MSG),
        lambda r: ModelResponse(result=[AI(content="x")], structured_response=Contact(phone="<PHONE_1>")),
    )
    assert restored.structured_response == Contact(phone=PHONE)


async def test_async_agent():
    model = ScriptedModel(script=[lambda ms: AIMessage(content="Calling " + last_text(ms).split("on ")[1])])
    out = await create_agent(model=model, middleware=[RedactionMiddleware()]).ainvoke({"messages": [HumanMessage(MSG)]})
    assert "<PHONE_1>" in model.seen[0][-1].content
    assert PHONE in out["messages"][-1].content


def _request(text):
    from langchain.agents.middleware import ModelRequest

    return ModelRequest(model=ScriptedModel(script=[]), messages=[HumanMessage(text)])
