import json

import pytest

from redactllm.core.config import default_redactor
from redactllm.http.payloads import family, redact_payload, restore_json
from redactllm.http.sse import SSEProcessor

PII = "call 98450 12345 or mail ravi@example.com"
RED = "call <PHONE_1> or mail <EMAIL_1>"


def run(body, fam):
    r = default_redactor()
    return redact_payload(body, fam, r, r.vault)


def test_family_routing():
    assert family("/v1/chat/completions") == "openai_chat"
    assert family("/v1/responses") == "openai_responses"
    assert family("/v1/messages") == "anthropic"
    assert family("/v1beta/models/gemini-3.8-flash:streamGenerateContent") == "gemini"
    assert family("/v1/embeddings") == "openai_embeddings"
    assert family("/v1/files") is None and family("/v1/models") is None


def test_openai_chat_request_only_touches_text():
    body = {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "system", "content": "be nice"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PII},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"phone": "98450 12345"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "found ravi@example.com"},
        ],
        "tools": [{"type": "function", "function": {"name": "lookup", "description": "phone 98450 12345"}}],
    }
    out, counts = run(body, "openai_chat")
    m = out["messages"]
    assert m[1]["content"][0]["text"] == RED
    assert m[1]["content"][1] == body["messages"][1]["content"][1]  # image untouched
    assert json.loads(m[2]["tool_calls"][0]["function"]["arguments"]) == {"phone": "<PHONE_1>"}
    assert m[3]["content"] == "found <EMAIL_1>"
    assert out["tools"] == body["tools"] and out["model"] == "gpt-6-luna"  # schemas never touched
    assert counts == {"PHONE": 2, "EMAIL": 2}
    assert body["messages"][1]["content"][0]["text"] == PII  # original not mutated


def test_openai_responses_request():
    body = {
        "model": "gpt-6-luna",
        "instructions": "user ravi@example.com",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": PII}]},
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": '{"p":"98450 12345"}'},
            {"type": "function_call_output", "call_id": "c", "output": "ok 98450 12345"},
        ],
    }
    out, _ = run(body, "openai_responses")
    assert out["instructions"] == "user <EMAIL_1>"
    assert out["input"][0]["content"][0]["text"] == RED
    assert out["input"][1]["arguments"] == '{"p":"<PHONE_1>"}'
    assert out["input"][2]["output"] == "ok <PHONE_1>"
    assert run({"input": PII}, "openai_responses")[0]["input"] == RED


def test_anthropic_request():
    body = {
        "model": "claude-opus-5-5",
        "system": [{"type": "text", "text": "agent for ravi@example.com"}],
        "messages": [
            {"role": "user", "content": PII},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {"q": "98450 12345", "n": 3}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        "content": [{"type": "text", "text": "ravi@example.com"}],
                    }
                ],
            },
        ],
    }
    out, _ = run(body, "anthropic")
    assert out["system"][0]["text"] == "agent for <EMAIL_1>"
    assert out["messages"][0]["content"] == RED
    assert out["messages"][1]["content"][0]["input"] == {"q": "<PHONE_1>", "n": 3}
    assert out["messages"][2]["content"][0]["content"][0]["text"] == "<EMAIL_1>"


def test_gemini_request():
    body = {
        "contents": [
            {"role": "user", "parts": [{"text": PII}, {"inlineData": {"data": "AAAA"}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {"e": "ravi@example.com"}}}]},
        ],
        "systemInstruction": {"parts": [{"text": "call 98450 12345"}]},
    }
    out, _ = run(body, "gemini")
    assert out["contents"][0]["parts"][0]["text"] == RED
    assert out["contents"][0]["parts"][1] == {"inlineData": {"data": "AAAA"}}
    assert out["contents"][1]["parts"][0]["functionCall"]["args"] == {"e": "<EMAIL_1>"}
    assert out["systemInstruction"]["parts"][0]["text"] == "call <PHONE_1>"


def test_embeddings_and_completions():
    assert run({"input": [PII, [1, 2, 3]]}, "openai_embeddings")[0]["input"] == [RED, [1, 2, 3]]
    assert run({"prompt": PII}, "openai_completions")[0]["prompt"] == RED


def test_restore_json_escapes_arguments():
    vault = default_redactor().vault
    vault.placeholder("PERSON", 'Ravi "RK"')
    obj = {
        "choices": [
            {
                "message": {
                    "content": "hi <PERSON_1>",
                    "tool_calls": [{"function": {"name": "f", "arguments": '{"n": "<PERSON_1>"}'}}],
                }
            }
        ]
    }
    out = restore_json(obj, vault)
    assert out["choices"][0]["message"]["content"] == 'hi Ravi "RK"'
    assert json.loads(out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"n": 'Ravi "RK"'}


# ------------------------------------------------------------------ streaming


def sse(events):
    out = ""
    for ev in events:
        if isinstance(ev, tuple):
            out += f"event: {ev[0]}\ndata: {json.dumps(ev[1])}\n\n"
        elif ev == "[DONE]":
            out += "data: [DONE]\n\n"
        else:
            out += f"data: {json.dumps(ev)}\n\n"
    return out.encode()


def parse(raw: bytes):
    events = []
    for block in raw.decode().split("\n\n"):
        data = [line[6:] for line in block.split("\n") if line.startswith("data: ")]
        if data and data[0] != "[DONE]":
            events.append(json.loads("\n".join(data)))
    return events


def feed_bytes(proc, raw, size):
    out = b""
    for i in range(0, len(raw), size):
        out += proc.feed(raw[i : i + size])
    return out + proc.finish()


def vault_with_phone():
    v = default_redactor().vault
    v.placeholder("PHONE", "98450 12345")
    return v


TEXT = "I'll call <PHONE_1> right now."
WANT = "I'll call 98450 12345 right now."


@pytest.mark.parametrize("piece", [1, 2, 3, 5, 9])
@pytest.mark.parametrize("bytes_size", [1, 7, 4096])
def test_openai_chat_stream(piece, bytes_size):
    vault = vault_with_phone()
    chunks = [TEXT[i : i + piece] for i in range(0, len(TEXT), piece)]
    raw = sse(
        [{"id": "c", "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]} for c in chunks]
        + [{"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, "[DONE]"]
    )
    out = feed_bytes(SSEProcessor("openai_chat", vault), raw, bytes_size)
    text = "".join(ch["delta"].get("content") or "" for e in parse(out) for ch in e["choices"])
    assert text == WANT
    assert out.endswith(b"data: [DONE]\n\n")


def test_openai_chat_stream_flushes_at_done_without_finish():
    vault = vault_with_phone()
    raw = sse([{"choices": [{"index": 0, "delta": {"content": "call <PHO"}}]}, "[DONE]"])
    out = feed_bytes(SSEProcessor("openai_chat", vault), raw, 4096)
    assert "".join(ch["delta"].get("content", "") for e in parse(out) for ch in e["choices"]) == "call <PHO"


def test_openai_chat_tool_call_stream():
    vault = vault_with_phone()
    args = '{"phone": "<PHONE_1>"}'
    raw = sse(
        [
            {
                "choices": [
                    {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[i : i + 4]}}]}}
                ]
            }
            for i in range(0, len(args), 4)
        ]
        + [{"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}]
    )
    out = feed_bytes(SSEProcessor("openai_chat", vault), raw, 4096)
    got = "".join(
        tc["function"].get("arguments", "")
        for e in parse(out)
        for ch in e["choices"]
        for tc in ch["delta"].get("tool_calls", [])
    )
    assert json.loads(got) == {"phone": "98450 12345"}


@pytest.mark.parametrize("piece", [1, 4, 11])
def test_anthropic_stream(piece):
    vault = vault_with_phone()
    events = [
        ("message_start", {"type": "message_start", "message": {"content": []}}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
    ]
    events += [
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": TEXT[i : i + piece]}},
        )
        for i in range(0, len(TEXT), piece)
    ]
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_stop", {"type": "message_stop"}),
    ]
    out = feed_bytes(SSEProcessor("anthropic", vault), sse(events), 64)
    evs = parse(out)
    text = "".join(e["delta"]["text"] for e in evs if e["type"] == "content_block_delta")
    assert text == WANT
    types = [e["type"] for e in evs]
    assert types.index("content_block_stop") > max(i for i, t in enumerate(types) if t == "content_block_delta")
    assert b"event: content_block_delta" in out


def test_anthropic_held_back_text_is_flushed_before_stop():
    vault = vault_with_phone()
    events = [
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "a <PH"}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ]
    evs = parse(feed_bytes(SSEProcessor("anthropic", vault), sse(events), 4096))
    assert [e["type"] for e in evs] == ["content_block_delta", "content_block_delta", "content_block_stop"]
    assert "".join(e["delta"]["text"] for e in evs if e["type"] == "content_block_delta") == "a <PH"


@pytest.mark.parametrize("piece", [1, 3, 8])
def test_responses_stream(piece):
    vault = vault_with_phone()
    events = [
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "m1",
                "output_index": 0,
                "content_index": 0,
                "delta": TEXT[i : i + piece],
            },
        )
        for i in range(0, len(TEXT), piece)
    ]
    events += [
        (
            "response.output_text.done",
            {"type": "response.output_text.done", "item_id": "m1", "output_index": 0, "content_index": 0, "text": TEXT},
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"output": [{"content": [{"type": "output_text", "text": TEXT}]}]},
            },
        ),
    ]
    evs = parse(feed_bytes(SSEProcessor("openai_responses", vault), sse(events), 50))
    assert "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta") == WANT
    assert next(e for e in evs if e["type"] == "response.output_text.done")["text"] == WANT
    assert evs[-1]["response"]["output"][0]["content"][0]["text"] == WANT


@pytest.mark.parametrize("piece", [1, 6])
def test_gemini_stream(piece):
    vault = vault_with_phone()
    chunks = [TEXT[i : i + piece] for i in range(0, len(TEXT), piece)]
    events = [{"candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": c}]}}]} for c in chunks[:-1]]
    events.append(
        {
            "candidates": [
                {"index": 0, "content": {"role": "model", "parts": [{"text": chunks[-1]}]}, "finishReason": "STOP"}
            ],
            "modelVersion": "gemini-3.8-flash",
        }
    )
    evs = parse(feed_bytes(SSEProcessor("gemini", vault), sse(events), 33))
    assert "".join(p["text"] for e in evs for c in e["candidates"] for p in c["content"]["parts"]) == WANT


def test_non_json_and_comment_events_pass_through():
    vault = vault_with_phone()
    raw = b": keep-alive\n\nevent: ping\ndata: not json\n\n"
    assert feed_bytes(SSEProcessor("openai_chat", vault), raw, 5) == raw
