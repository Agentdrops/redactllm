import gzip
import importlib
import json

import pytest

import redactllm

FLAVORS = [f for f in ("httpx", "httpx2") if importlib.util.find_spec(f)]
MSG = "I'm Ravi, call 98450 12345, mail ravi@example.com"
URL = "https://api.openai.com/v1/chat/completions"


class Server:
    """Fake OpenAI-compatible endpoint that echoes the user text back."""

    def __init__(self, mod, stream_piece=3, gzip_json=False):
        self.mod, self.seen, self.piece, self.gzip_json = mod, [], stream_piece, gzip_json

    def __call__(self, request):
        body = json.loads(request.content) if request.content else {}
        self.seen.append((request.method, request.url.path, body))
        if request.url.path.endswith("/chat/completions"):
            user = body["messages"][-1]["content"]
            if body.get("stream"):
                text = "Echo: " + user
                chunks = [text[i : i + self.piece] for i in range(0, len(text), self.piece)]
                sse = "".join(
                    "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": c}}]}) + "\n\n" for c in chunks
                )
                sse += "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n"
                sse += "data: [DONE]\n\n"
                return self.mod.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())
            payload = json.dumps({"choices": [{"message": {"content": "Echo: " + user}}]}).encode()
            if self.gzip_json:
                return self.mod.Response(
                    200,
                    headers={"content-type": "application/json", "content-encoding": "gzip"},
                    content=gzip.compress(payload),
                )
            return self.mod.Response(200, headers={"content-type": "application/json"}, content=payload)
        return self.mod.Response(200, headers={"content-type": "text/plain"}, content=b"plain " + MSG.encode())


def client_for(flavor, **server_kw):
    mod = importlib.import_module(flavor)
    server = Server(mod, **server_kw)
    return redactllm.http_client(flavor=flavor, transport=mod.MockTransport(server)), server


def chat(client, stream=False):
    body = {"model": "m", "messages": [{"role": "user", "content": MSG}], "stream": stream}
    return client.post(URL, json=body)


def stream_text(resp):
    out = ""
    for block in resp.text.split("\n\n"):
        if block.startswith("data: {"):
            for ch in json.loads(block[6:])["choices"]:
                out += ch["delta"].get("content") or ""
    return out


@pytest.mark.parametrize("flavor", FLAVORS)
def test_request_redacted_response_restored(flavor):
    client, server = client_for(flavor)
    resp = chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == "I'm Ravi, call <PHONE_1>, mail <EMAIL_1>"
    assert resp.json()["choices"][0]["message"]["content"] == "Echo: " + MSG


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("piece", [1, 3, 10])
def test_streaming_restored(flavor, piece):
    client, _server = client_for(flavor, stream_piece=piece)
    assert stream_text(chat(client, stream=True)) == "Echo: " + MSG


@pytest.mark.parametrize("flavor", FLAVORS)
def test_streaming_is_incremental(flavor):
    """Events are forwarded as they arrive, not buffered until the end."""
    mod = importlib.import_module(flavor)
    events = [
        b'data: {"choices":[{"index":0,"delta":{"content":"hi <PHO"}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{"content":"NE_1> ok"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    def handler(request):
        return mod.Response(200, headers={"content-type": "text/event-stream"}, content=iter(events))

    client = redactllm.http_client(flavor=flavor, transport=mod.MockTransport(handler))
    with client.stream(
        "POST", URL, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "call 98450 12345"}]}
    ) as resp:
        chunks = list(resp.iter_bytes())
    assert len(chunks) == 3
    assert b'"hi "' in chunks[0] and b"98450 12345 ok" in chunks[1]


@pytest.mark.parametrize("flavor", FLAVORS)
def test_gzip_json_response(flavor):
    client, _ = client_for(flavor, gzip_json=True)
    assert chat(client).json()["choices"][0]["message"]["content"] == "Echo: " + MSG


@pytest.mark.parametrize("flavor", FLAVORS)
def test_detect_mode_sends_original_and_audits(flavor):
    events = []
    redactllm.on_redact(events.append)
    redactllm.configure(mode="detect")
    client, server = client_for(flavor)
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == MSG
    assert events[-1]["counts"] == {"PHONE": 1, "EMAIL": 1} and events[-1]["mode"] == "detect"
    assert "98450" not in json.dumps(events)  # audit never contains values


@pytest.mark.parametrize("flavor", FLAVORS)
def test_off_switch_env(flavor, monkeypatch):
    monkeypatch.setenv("REDACTLLM_MODE", "off")
    client, server = client_for(flavor)
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == MSG


@pytest.mark.parametrize("flavor", FLAVORS)
def test_on_error_block_and_passthrough(flavor, monkeypatch):
    import redactllm.http.transport as t

    def boom(*a, **k):
        raise RuntimeError("detector crashed")

    monkeypatch.setattr(t, "redact_payload", boom)
    client, server = client_for(flavor)
    resp = chat(client)
    assert resp.status_code == 400 and resp.headers["x-redactllm-blocked"] == "1"
    assert "redactllm blocked" in resp.json()["error"]["message"] and server.seen == []

    redactllm.configure(on_error="passthrough")
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == MSG


@pytest.mark.parametrize("flavor", FLAVORS)
def test_unknown_endpoints_untouched(flavor):
    client, server = client_for(flavor)
    resp = client.post("https://api.openai.com/v1/files", json={"note": MSG})
    assert server.seen[-1][2] == {"note": MSG} and MSG in resp.text
    client.get("https://api.openai.com/v1/models")
    assert server.seen[-1][0] == "GET"


@pytest.mark.parametrize("flavor", FLAVORS)
def test_wrap_idempotent_mounts_and_unwrap(flavor):
    mod = importlib.import_module(flavor)
    server = Server(mod)
    client = mod.Client(trust_env=False, mounts={"all://": mod.MockTransport(server)})
    redactllm.wrap(redactllm.wrap(client))
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] != MSG
    assert sum(type(t).__name__.endswith("RedactingTransport") for t in client._mounts.values()) == 1
    redactllm.unwrap(client)
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == MSG


@pytest.mark.parametrize("flavor", FLAVORS)
def test_per_client_redactor_and_known_values(flavor):
    mod = importlib.import_module(flavor)
    server = Server(mod)
    client = redactllm.wrap(
        mod.Client(transport=mod.MockTransport(server)), redactor=redactllm.Redactor(policy={"EMAIL": "allow"})
    )
    with redactllm.context(known={"PERSON": ["Ravi"]}):
        chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == "I'm <PERSON_1>, call <PHONE_1>, mail ravi@example.com"


@pytest.mark.parametrize("flavor", FLAVORS)
async def test_async_stream(flavor):
    mod = importlib.import_module(flavor)
    server = Server(mod, stream_piece=2)
    client = redactllm.async_http_client(flavor=flavor, transport=mod.MockTransport(server))
    resp = await client.post(URL, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": MSG}]})
    assert stream_text(resp) == "Echo: " + MSG
    resp = await client.post(URL, json={"model": "m", "messages": [{"role": "user", "content": MSG}]})
    assert resp.json()["choices"][0]["message"]["content"] == "Echo: " + MSG
    await client.aclose()


def test_wrap_rejects_unknown_objects():
    with pytest.raises(TypeError):
        redactllm.wrap(object())


@pytest.mark.parametrize("flavor", FLAVORS)
def test_proxy_transports_are_wrapped(flavor, monkeypatch):
    """Proxy settings create extra transports that take priority; all of them must be covered."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    mod = importlib.import_module(flavor)
    client = redactllm.wrap(mod.Client())
    active = [t for t in client._mounts.values() if t is not None]
    assert active and all(type(t).__name__.endswith("RedactingTransport") for t in active)
    assert type(client._transport).__name__.endswith("RedactingTransport")
