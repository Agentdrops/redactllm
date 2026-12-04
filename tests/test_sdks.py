"""End-to-end with the real OpenAI and Anthropic SDKs (no network: mock transports)."""

import importlib
import json

import pytest

import redactllm

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")

from redactllm.http.transport import _http_module_of  # noqa: E402

# Newer SDKs use httpx2, older ones httpx: test with whichever each SDK really uses.
OHTTP = importlib.import_module(_http_module_of(openai.OpenAI(api_key="x")._client))
AHTTP = importlib.import_module(_http_module_of(anthropic.Anthropic(api_key="x")._client))
httpx2 = OHTTP  # responses built by the fake server

MSG = "I'm Ravi, call 98450 12345, mail ravi@example.com"


class Fake:
    def __init__(self):
        self.seen = []

    def __call__(self, request):
        httpx2 = importlib.import_module(type(request).__module__.split(".")[0])  # noqa: F841 - match the caller
        body = json.loads(request.content)
        self.seen.append(body)
        path = request.url.path
        if path.endswith("/chat/completions"):
            user = body["messages"][-1]["content"]
            if body.get("stream"):
                text = "Echo: " + user
                sse = "".join(
                    "data: "
                    + json.dumps(
                        {
                            "id": "c",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": body["model"],
                            "choices": [{"index": 0, "delta": {"content": text[i : i + 3]}, "finish_reason": None}],
                        }
                    )
                    + "\n\n"
                    for i in range(0, len(text), 3)
                )
                sse += "data: " + json.dumps(
                    {
                        "id": "c",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": body["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                )
                sse += "\n\ndata: [DONE]\n\n"
                return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())
            if body.get("tools"):
                return httpx2.Response(
                    200,
                    json={
                        "id": "c",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "t1",
                                            "type": "function",
                                            "function": {
                                                "name": "call_user",
                                                "arguments": json.dumps({"phone": "<PHONE_1>"}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "id": "c",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Echo: " + user},
                        }
                    ],
                },
            )
        if path.endswith("/responses"):
            text = "Echo: " + body["input"]
            return httpx2.Response(
                200,
                json={
                    "id": "r",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": body["model"],
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "type": "message",
                            "id": "m",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text, "annotations": []}],
                        }
                    ],
                },
            )
        if path.endswith("/messages"):
            user = body["messages"][-1]["content"]
            return httpx2.Response(
                200,
                json={
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [
                        {"type": "text", "text": "Noted " + user},
                        {"type": "tool_use", "id": "tu", "name": "f", "input": {"email": "<EMAIL_1>"}},
                    ],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
        return httpx2.Response(404)


def oa(fake, cls=None, **kw):
    cls = cls or openai.OpenAI
    return cls(api_key="sk-test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(fake)), **kw)


def test_openai_wrap_chat_and_tool_calls():
    fake = Fake()
    client = redactllm.wrap(oa(fake))
    r = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": MSG}])
    assert fake.seen[-1]["messages"][0]["content"] == "I'm <PERSON_1>, call <PHONE_1>, mail <EMAIL_1>"
    assert r.choices[0].message.content == "Echo: " + MSG
    r = client.chat.completions.create(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": MSG}],
        tools=[{"type": "function", "function": {"name": "call_user", "parameters": {}}}],
    )
    assert json.loads(r.choices[0].message.tool_calls[0].function.arguments) == {"phone": "98450 12345"}


def test_openai_streaming_and_responses_api():
    fake = Fake()
    client = redactllm.wrap(oa(fake))
    stream = client.chat.completions.create(
        model="gpt-6-luna", stream=True, messages=[{"role": "user", "content": MSG}]
    )
    assert "".join(ch.choices[0].delta.content or "" for ch in stream if ch.choices) == "Echo: " + MSG
    r = client.responses.create(model="gpt-6-luna", input=MSG)
    assert fake.seen[-1]["input"] == "I'm <PERSON_1>, call <PHONE_1>, mail <EMAIL_1>"
    assert r.output_text == "Echo: " + MSG


def test_install_protects_new_clients_and_uninstall():
    assert redactllm.install() == ["openai", "anthropic"]
    fake = Fake()
    oa(fake).chat.completions.create(model="m", messages=[{"role": "user", "content": MSG}])
    assert "<PHONE_1>" in fake.seen[-1]["messages"][0]["content"]
    azure = oa(fake, cls=openai.AzureOpenAI, api_version="2026-01-01", azure_endpoint="https://x.openai.azure.com")
    azure.chat.completions.create(model="m", messages=[{"role": "user", "content": MSG}])
    assert "<PHONE_1>" in fake.seen[-1]["messages"][0]["content"]
    redactllm.uninstall()
    oa(fake).chat.completions.create(model="m", messages=[{"role": "user", "content": MSG}])
    assert fake.seen[-1]["messages"][0]["content"] == MSG


def test_blocked_request_surfaces_as_bad_request(monkeypatch):
    import redactllm.http.transport as t

    monkeypatch.setattr(t, "redact_payload", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    fake = Fake()
    client = redactllm.wrap(oa(fake))
    with pytest.raises(openai.BadRequestError, match="redactllm blocked"):
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": MSG}])
    assert fake.seen == []


async def test_async_openai_stream():
    fake = Fake()
    client = redactllm.wrap(
        openai.AsyncOpenAI(
            api_key="sk-test", max_retries=0, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fake))
        )
    )
    stream = await client.chat.completions.create(model="m", stream=True, messages=[{"role": "user", "content": MSG}])
    out = ""
    async for ch in stream:
        if ch.choices:
            out += ch.choices[0].delta.content or ""
    assert out == "Echo: " + MSG and "<EMAIL_1>" in fake.seen[-1]["messages"][0]["content"]


def test_anthropic_wrap_text_and_tool_use():
    fake = Fake()
    client = redactllm.wrap(
        anthropic.Anthropic(
            api_key="sk-test", max_retries=0, http_client=AHTTP.Client(transport=AHTTP.MockTransport(fake))
        )
    )
    r = client.messages.create(model="claude-opus-5-5", max_tokens=50, messages=[{"role": "user", "content": MSG}])
    assert fake.seen[-1]["messages"][0]["content"] == "I'm <PERSON_1>, call <PHONE_1>, mail <EMAIL_1>"
    assert r.content[0].text == "Noted " + MSG
    assert r.content[1].input == {"email": "ravi@example.com"}


def test_http_client_helper_works_with_both_sdks():
    fake = Fake()
    oc = openai.OpenAI(
        api_key="sk-test",
        max_retries=0,
        http_client=redactllm.http_client(flavor=OHTTP.__name__, transport=OHTTP.MockTransport(fake)),
    )
    oc.chat.completions.create(model="m", messages=[{"role": "user", "content": MSG}])
    ac = anthropic.Anthropic(
        api_key="sk-test",
        max_retries=0,
        http_client=redactllm.http_client(flavor=AHTTP.__name__, transport=AHTTP.MockTransport(fake)),
    )
    ac.messages.create(model="c", max_tokens=5, messages=[{"role": "user", "content": MSG}])
    assert all("<PHONE_1>" in s["messages"][0]["content"] for s in fake.seen)
