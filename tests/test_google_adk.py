"""Google ADK plugin, with a real Runner and a scripted model (no network)."""

from typing import Any, AsyncGenerator, Callable, List

import pytest

import redactllm

pytest.importorskip("google.adk")

from google.adk.agents import Agent  # noqa: E402
from google.adk.agents.run_config import RunConfig, StreamingMode  # noqa: E402
from google.adk.apps import App  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from redactllm.integrations.google_adk import RedactionPlugin  # noqa: E402

PHONE = "98450 12345"
MSG = f"I'm Ravi, call me on {PHONE} or mail ravi@example.com"

Step = Callable[[LlmRequest], List[LlmResponse]]


class ScriptedLlm(BaseLlm):
    """Records every request it receives (as sent) and answers from a script."""

    script: List[Any] = []
    seen: List[LlmRequest] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator:
        self.seen.append(llm_request.model_copy(deep=True))
        for response in self.script[len(self.seen) - 1](llm_request):
            yield response


def text_reply(text: str, **kw) -> LlmResponse:
    return LlmResponse(content=types.ModelContent(parts=[types.Part.from_text(text=text)]), **kw)


def last_text(req: LlmRequest) -> str:
    return req.contents[-1].parts[0].text


def run(agent, message=MSG, plugin=None, streaming=False):
    import asyncio

    return asyncio.run(arun(agent, message, plugin, streaming))


async def arun(agent, message=MSG, plugin=None, streaming=False):
    service = InMemorySessionService()
    runner = Runner(app=App(name="t", root_agent=agent, plugins=[plugin or RedactionPlugin()]), session_service=service)
    s = await service.create_session(app_name="t", user_id="u")
    config = RunConfig(streaming_mode=StreamingMode.SSE if streaming else StreamingMode.NONE)
    events = []
    async for e in runner.run_async(
        user_id="u", session_id=s.id, new_message=types.UserContent(parts=[types.Part(text=message)]), run_config=config
    ):
        events.append(e)
    stored = await service.get_session(app_name="t", user_id="u", session_id=s.id)
    return events, stored


def final_text(events) -> str:
    finals = [e for e in events if not e.partial and e.content and e.content.parts and e.content.parts[0].text]
    return finals[-1].content.parts[0].text


def test_masks_prompt_and_restores_reply():
    llm = ScriptedLlm(
        model="scripted", script=[lambda r: [text_reply("Sure, I'll call " + last_text(r).split("on ")[1])]]
    )
    agent = Agent(name="a", model=llm, instruction="The user's email is ravi@example.com")
    events, stored = run(agent)

    sent = llm.seen[0]
    assert last_text(sent) == "I'm <PERSON_1>, call me on <PHONE_1> or mail <EMAIL_1>"
    assert "ravi@example.com" not in str(sent.config.system_instruction)
    assert "<EMAIL_1>" in str(sent.config.system_instruction)
    assert final_text(events) == f"Sure, I'll call {PHONE} or mail ravi@example.com"
    # session history keeps the real values
    assert stored.events[0].content.parts[0].text == MSG
    assert PHONE in stored.events[-1].content.parts[0].text


def test_tools_receive_real_values_and_tool_results_are_masked():
    calls = []

    def send_sms(phone: str, text: str) -> dict:
        """Send an SMS."""
        calls.append(phone)
        return {"status": f"sent to {phone}"}

    def first(r):
        call = types.FunctionCall(name="send_sms", args={"phone": "<PHONE_1>", "text": "hi"})
        return [LlmResponse(content=types.ModelContent(parts=[types.Part(function_call=call)]))]

    def second(r):
        return [text_reply("Done: " + r.contents[-1].parts[0].function_response.response["status"])]

    llm = ScriptedLlm(model="scripted", script=[first, second])
    events, stored = run(Agent(name="a", model=llm, tools=[send_sms]))

    assert calls == [PHONE]  # the tool got the real number
    req = llm.seen[1]
    # on the second call, the model sees its own function call and the tool result masked again
    assert req.contents[-2].parts[0].function_call.args["phone"] == "<PHONE_1>"
    assert req.contents[-1].parts[0].function_response.response == {"status": "sent to <PHONE_1>"}
    assert final_text(events) == f"Done: sent to {PHONE}"
    # history keeps real values
    fc_events = [e for e in stored.events if e.get_function_calls()]
    assert fc_events[0].get_function_calls()[0].args["phone"] == PHONE
    fr_events = [e for e in stored.events if e.get_function_responses()]
    assert fr_events[0].get_function_responses()[0].response == {"status": f"sent to {PHONE}"}


def test_streaming_restores_placeholders_split_across_chunks():
    pieces = ["We'll call <PHO", "NE_1> to", "day, ok?"]

    def stream(r):
        out = [text_reply(p, partial=True) for p in pieces]
        out.append(text_reply("".join(pieces)))
        return out

    llm = ScriptedLlm(model="scripted", script=[stream])
    events, stored = run(Agent(name="a", model=llm), streaming=True)

    partial = [e.content.parts[0].text for e in events if e.partial and e.content]
    assert all("<PHO" not in p and "NE_1>" not in p for p in partial)
    assert "".join(partial) == f"We'll call {PHONE} today, ok?"
    assert final_text(events) == f"We'll call {PHONE} today, ok?"
    assert PHONE in stored.events[-1].content.parts[0].text


def test_history_is_masked_on_every_turn():
    import asyncio

    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("Noted <PHONE_1>")]] * 2)
    agent = Agent(name="a", model=llm)

    async def two_turns():
        service = InMemorySessionService()
        runner = Runner(app=App(name="t", root_agent=agent, plugins=[RedactionPlugin()]), session_service=service)
        s = await service.create_session(app_name="t", user_id="u")
        for text in (MSG, "and my other number is 99887 76655"):
            async for _ in runner.run_async(
                user_id="u", session_id=s.id, new_message=types.UserContent(parts=[types.Part(text=text)])
            ):
                pass

    asyncio.run(two_turns())
    second = llm.seen[1]
    flat = " ".join(p.text or "" for c in second.contents for p in c.parts)
    assert PHONE not in flat and "99887 76655" not in flat
    assert "Noted <PHONE_1>" in flat and "<PHONE_2>" in flat


def test_agent_after_model_callback_still_runs_and_sees_real_values():
    seen = []

    def after(callback_context, llm_response):
        seen.append(llm_response.content.parts[0].text)

    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("Calling <PHONE_1>")]])
    run(Agent(name="a", model=llm, after_model_callback=after))
    assert seen == [f"Calling {PHONE}"]


def test_requests_are_isolated():
    """Each model call gets its own vault: a placeholder the model invents can't pull in another
    call's value."""
    llm = ScriptedLlm(
        model="scripted",
        script=[lambda r: [text_reply("ok")], lambda r: [text_reply("Calling <PHONE_1> and <EMAIL_1>")]],
    )
    plugin = RedactionPlugin()
    run(Agent(name="a", model=llm), MSG, plugin)
    events, _ = run(Agent(name="b", model=llm), "nothing personal here", plugin)
    assert final_text(events) == "Calling <PHONE_1> and <EMAIL_1>"
    assert len(plugin._calls) == 0  # cleaned up after each run


def test_detect_mode_sends_original_and_reports():
    events = []
    redactllm.on_redact(events.append)
    redactllm.configure(mode="detect")
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("ok")]])
    run(Agent(name="a", model=llm))
    assert last_text(llm.seen[0]) == MSG
    assert events and events[0]["integration"] == "google_adk"
    assert events[0]["counts"] == {"PERSON": 1, "PHONE": 1, "EMAIL": 1}


def test_off_switches(monkeypatch):
    monkeypatch.setenv("REDACTLLM_MODE", "off")
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("ok")]])
    run(Agent(name="a", model=llm))
    assert last_text(llm.seen[0]) == MSG
    monkeypatch.delenv("REDACTLLM_MODE")
    monkeypatch.setenv("REDACTLLM_ENABLED", "false")
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("ok")]])
    run(Agent(name="a", model=llm))
    assert last_text(llm.seen[0]) == MSG


def test_failure_blocks_by_default(monkeypatch):
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("ok")]])
    monkeypatch.setattr(redactllm.engine.Redactor, "redact", lambda *a, **k: 1 / 0)
    with pytest.raises(Exception) as info:  # ADK wraps plugin errors in a RuntimeError
        run(Agent(name="a", model=llm))
    assert isinstance(info.value, redactllm.RedactionError) or isinstance(
        info.value.__cause__, redactllm.RedactionError
    )
    assert llm.seen == []  # nothing reached the model


def test_failure_passthrough(monkeypatch):
    redactllm.configure(on_error="passthrough")
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("ok")]])
    monkeypatch.setattr(redactllm.engine.Redactor, "redact", lambda *a, **k: 1 / 0)
    run(Agent(name="a", model=llm))
    assert last_text(llm.seen[0]) == MSG


async def test_async_runner():
    llm = ScriptedLlm(model="scripted", script=[lambda r: [text_reply("Calling <PHONE_1>")]])
    events, _ = await arun(Agent(name="a", model=llm))
    assert "<PHONE_1>" in last_text(llm.seen[0])
    assert final_text(events) == f"Calling {PHONE}"
