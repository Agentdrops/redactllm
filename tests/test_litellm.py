"""LiteLLM SDK wrappers and Proxy guardrail (no network: LiteLLM's own mock_response)."""

import json

import pytest

import redactllm

litellm = pytest.importorskip("litellm")

from litellm.types.utils import ModelResponse  # noqa: E402

from redactllm.integrations import litellm as rl  # noqa: E402

PHONE = "98450 12345"
MSG = f"I'm Ravi, call me on {PHONE} or mail ravi@example.com"
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": MSG}]


@pytest.fixture
def seen(monkeypatch):
    """Record what LiteLLM is asked to send; the mock reply echoes the (redacted) phone back."""
    sent = []
    real, areal = litellm.completion, litellm.acompletion

    def reply_for(kwargs):
        user = kwargs["messages"][-1]["content"]
        return "We'll call " + user.split("on ")[1].split(" or")[0] + " today, ok?"

    def fake(*args, **kwargs):
        sent.append(kwargs["messages"] if "messages" in kwargs else args[1])
        kwargs.setdefault("mock_response", reply_for(kwargs if "messages" in kwargs else {"messages": args[1]}))
        return real(*args, **kwargs)

    async def afake(*args, **kwargs):
        sent.append(kwargs["messages"])
        kwargs.setdefault("mock_response", reply_for(kwargs))
        return await areal(*args, **kwargs)

    monkeypatch.setattr(litellm, "completion", fake)
    monkeypatch.setattr(litellm, "acompletion", afake)
    return sent


def test_completion_masks_and_restores(seen):
    resp = rl.completion(model="anthropic/claude-sonnet-5-5", messages=MESSAGES)
    assert seen[0][-1]["content"] == "I'm <PERSON_1>, call me on <PHONE_1> or mail <EMAIL_1>"
    assert seen[0][0]["content"] == "Be brief."
    assert resp.choices[0].message.content == f"We'll call {PHONE} today, ok?"
    assert MESSAGES[-1]["content"] == MSG  # the caller's list isn't modified


def test_positional_messages(seen):
    resp = rl.completion("gemini/gemini-3-pro", MESSAGES)
    assert "<PHONE_1>" in seen[0][-1]["content"]
    assert PHONE in resp.choices[0].message.content


def test_streaming_restores_placeholders_split_across_chunks(seen):
    stream = rl.completion(model="openai/gpt-6", messages=MESSAGES, stream=True)
    chunks = list(stream)
    text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert text == f"We'll call {PHONE} today, ok?"
    assert all("<PHO" not in (c.choices[0].delta.content or "") for c in chunks)


def test_stream_supports_next(seen):
    stream = rl.completion(model="openai/gpt-6", messages=MESSAGES, stream=True)
    first = next(stream)
    rest = list(stream)
    assert PHONE in "".join(c.choices[0].delta.content or "" for c in [first, *rest])


async def test_acompletion_and_async_stream(seen):
    resp = await rl.acompletion(model="openai/gpt-6", messages=MESSAGES)
    assert PHONE in resp.choices[0].message.content
    stream = await rl.acompletion(model="openai/gpt-6", messages=MESSAGES, stream=True)
    text = "".join([c.choices[0].delta.content or "" async for c in stream])
    assert text == f"We'll call {PHONE} today, ok?"


def test_tool_call_arguments_are_restored(seen):
    resp = rl.completion(
        model="openai/gpt-6",
        messages=MESSAGES,
        mock_response=None,
        mock_tool_calls=[
            {"id": "t1", "type": "function", "function": {"name": "sms", "arguments": '{"phone": "<PHONE_1>"}'}}
        ],
    )
    args = json.loads(resp.choices[0].message.tool_calls[0].function.arguments)
    assert args == {"phone": PHONE}


def test_tool_messages_in_history_are_masked(seen):
    history = MESSAGES + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "Customer email: ravi@example.com"},
        {"role": "user", "content": f"call on {PHONE} or later"},
    ]
    rl.completion(model="openai/gpt-6", messages=history)
    assert seen[0][-2]["content"] == "Customer email: <EMAIL_1>"


def test_mode_off_and_detect(seen, monkeypatch):
    redactllm.configure(mode="detect")
    rl.completion(model="openai/gpt-6", messages=MESSAGES)
    assert seen[-1][-1]["content"] == MSG
    monkeypatch.setenv("REDACTLLM_MODE", "off")
    rl.completion(model="openai/gpt-6", messages=MESSAGES)
    assert seen[-1][-1]["content"] == MSG


def test_failure_blocks(seen, monkeypatch):
    monkeypatch.setattr(redactllm.engine.Redactor, "redact", lambda *a, **k: 1 / 0)
    with pytest.raises(redactllm.RedactionError):
        rl.completion(model="openai/gpt-6", messages=MESSAGES)
    assert seen == []


def test_audit_event(seen):
    events = []
    redactllm.on_redact(events.append)
    rl.completion(model="openai/gpt-6", messages=MESSAGES)
    assert events[0]["integration"] == "litellm" and events[0]["counts"] == {"PERSON": 1, "PHONE": 1, "EMAIL": 1}


# --------------------------------------------------------------------------- proxy guardrail


def _response(text: str) -> ModelResponse:
    return litellm.completion(model="openai/gpt-6", messages=[{"role": "user", "content": "x"}], mock_response=text)


async def test_guardrail_masks_and_restores():
    g = rl.RedactLLMGuardrail(guardrail_name="redactllm")
    data = {"model": "gpt-6", "messages": [dict(m) for m in MESSAGES], "litellm_call_id": "abc"}
    out = await g.async_pre_call_hook(None, None, data, "acompletion")
    assert out["messages"][-1]["content"] == "I'm <PERSON_1>, call me on <PHONE_1> or mail <EMAIL_1>"
    assert all(PHONE not in json.dumps(v) for k, v in out.items() if k != "messages")  # nothing stashed in data
    resp = await g.async_post_call_success_hook(out, None, _response("Calling <PHONE_1>"))
    assert resp.choices[0].message.content == f"Calling {PHONE}"


async def test_guardrail_requests_are_isolated():
    g = rl.RedactLLMGuardrail(guardrail_name="redactllm")
    a = await g.async_pre_call_hook(None, None, {"messages": [{"role": "user", "content": MSG}]}, "acompletion")
    other = "call 99887 76655"
    b = await g.async_pre_call_hook(None, None, {"messages": [{"role": "user", "content": other}]}, "acompletion")
    assert "<PHONE_1>" in b["messages"][0]["content"]  # numbering starts fresh per request
    ra = await g.async_post_call_success_hook(a, None, _response("<PHONE_1>"))
    rb = await g.async_post_call_success_hook(b, None, _response("<PHONE_1>"))
    assert ra.choices[0].message.content == PHONE
    assert rb.choices[0].message.content == "99887 76655"


async def test_guardrail_streaming():
    g = rl.RedactLLMGuardrail(guardrail_name="redactllm")
    data = await g.async_pre_call_hook(None, None, {"messages": [{"role": "user", "content": MSG}]}, "acompletion")
    upstream = litellm.completion(
        model="openai/gpt-6", messages=[{"role": "user", "content": "x"}], mock_response="Ok <PHONE_1>.", stream=True
    )

    async def agen():
        for c in upstream:
            yield c

    chunks = [c async for c in g.async_post_call_streaming_iterator_hook(None, agen(), data)]
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == f"Ok {PHONE}."


async def test_guardrail_ignores_other_endpoints():
    g = rl.RedactLLMGuardrail(guardrail_name="redactllm")
    data = {"input": MSG}
    assert await g.async_pre_call_hook(None, None, data, "aembedding") == {"input": MSG}
