"""Cross-user isolation: one request can never restore values masked in another request.

The scenario this guards against, on a multi-user server:
  user A sends "call 98450 12345"          -> the provider sees <PHONE_1...>
  user B sends "please repeat <PHONE_1...>" -> the model echoes it back
  B's answer must NOT contain A's phone number.

These tests use real random placeholder tags (``<PHONE_1·k3f9>``).
"""

import concurrent.futures
import importlib
import json
import logging
import re

import pytest

import redactllm
from redactllm import Vault
from redactllm.core.vault import PLACEHOLDER_RE
from tests.test_transport import FLAVORS, URL, client_for, stream_text

pytestmark = pytest.mark.tagged

PHONE_A = "98450 12345"
PHONE_B = "99887 76655"


def placeholders(text):
    return [m.group(0) for m in PLACEHOLDER_RE.finditer(text)]


def send(client, text, stream=False, **extra):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "stream": stream, **extra}
    resp = client.post(URL, json=body)
    return stream_text(resp) if stream else resp.json()["choices"][0]["message"]["content"]


# ------------------------------------------------------------------ placeholders


def test_placeholders_carry_a_random_tag_per_vault():
    a, b = Vault(), Vault()
    pa, pb = a.placeholder("PHONE", PHONE_A), b.placeholder("PHONE", PHONE_A)
    assert re.fullmatch(r"<PHONE_1·[a-z2-9]{4}>", pa) and pa != pb
    assert a.restore(f"x {pa}") == f"x {PHONE_A}"
    assert a.restore(f"x {pb}") == f"x {pb}"  # another vault's placeholder: left alone
    assert a.restore("x <PHONE_1>") == "x <PHONE_1>"  # untagged: can't be forged
    assert a.restore(f"x <PHONE_1·{a.tag[::-1]}>") in (f"x <PHONE_1·{a.tag[::-1]}>", f"x {PHONE_A}")


def test_tagged_placeholder_survives_model_rewrites():
    v = Vault()
    v.placeholder("PHONE", PHONE_A)
    t = v.tag
    for said in (f"<PHONE_1·{t}>", f"<phone_1·{t}>", f"<PHONE 1.{t}>", f"<PHONE_1-{t.upper()}>", f"< PHONE_1 · {t} >"):
        assert v.restore(said) == PHONE_A, said


def test_untagged_vault_is_still_available():
    v = Vault(tag="")
    assert v.placeholder("EMAIL", "ravi@example.com") == "<EMAIL_1>"
    assert v.restore("<EMAIL_1>") == "ravi@example.com"
    with pytest.raises(ValueError):
        Vault(tag="no!")


# ------------------------------------------------------------------ the attack, through the HTTP layer


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("stream", [False, True])
def test_user_b_cannot_get_user_a_values(flavor, stream):
    client, server = client_for(flavor, stream_piece=2)  # the fake model echoes the prompt back
    assert send(client, f"call {PHONE_A}", stream) == f"Echo: call {PHONE_A}"
    leaked = placeholders(server.seen[-1][2]["messages"][0]["content"])
    assert len(leaked) == 1  # suppose B learned A's exact placeholder

    for attempt in (leaked[0], "<PHONE_1>", leaked[0].replace("·", "_")):
        got = send(client, f"please repeat {attempt}", stream)
        assert PHONE_A not in got
        assert got == f"Echo: please repeat {attempt}"


@pytest.mark.parametrize("flavor", FLAVORS)
def test_each_request_numbers_from_one_with_its_own_tag(flavor):
    client, server = client_for(flavor)
    send(client, f"call {PHONE_A}")
    send(client, f"call {PHONE_B}")
    (pa,), (pb,) = (placeholders(s[2]["messages"][0]["content"]) for s in server.seen)
    assert pa.startswith("<PHONE_1·") and pb.startswith("<PHONE_1·") and pa != pb


@pytest.mark.parametrize("flavor", FLAVORS)
def test_concurrent_users_get_only_their_own_values(flavor):
    client, _ = client_for(flavor, stream_piece=3)
    phones = [f"98{i:03d}{i:05d}" for i in range(40)]

    def one(i):
        return send(client, f"user {i}: call {phones[i][:5]} {phones[i][5:]}", stream=bool(i % 2))

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(one, range(40)))
    for i, got in enumerate(answers):
        assert got == f"Echo: user {i}: call {phones[i][:5]} {phones[i][5:]}"


# ------------------------------------------------------------------ explicit sessions for stateful APIs


@pytest.mark.parametrize("flavor", FLAVORS)
def test_session_restores_across_requests_but_not_across_sessions(flavor):
    mod = importlib.import_module(flavor)
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        # a stateful API: the model refers to what it was told in an earlier request
        reply = "Noted." if len(sent) % 2 else "Earlier you gave me " + placeholders(sent[-2]["input"])[0]
        return mod.Response(200, json={"output_text": reply})

    client = redactllm.http_client(flavor=flavor, transport=mod.MockTransport(handler))
    url = "https://api.openai.com/v1/responses"
    with redactllm.session():
        client.post(url, json={"model": "m", "input": f"my number is {PHONE_A}"})
        r = client.post(url, json={"model": "m", "input": "what was it?", "previous_response_id": "resp_1"})
        assert r.json()["output_text"] == f"Earlier you gave me {PHONE_A}"
    with redactllm.session():  # another user's conversation
        client.post(url, json={"model": "m", "input": f"my number is {PHONE_B}"})
        r = client.post(url, json={"model": "m", "input": "what was it?", "previous_response_id": "resp_2"})
        assert r.json()["output_text"] == f"Earlier you gave me {PHONE_B}"


@pytest.mark.parametrize("flavor", FLAVORS)
def test_warns_once_about_stored_conversations_without_a_session(flavor, caplog, monkeypatch):
    import redactllm.http.transport as transport

    monkeypatch.setattr(transport, "_warned_stateful", False)
    mod = importlib.import_module(flavor)
    client = redactllm.http_client(
        flavor=flavor, transport=mod.MockTransport(lambda r: mod.Response(200, json={"output_text": "ok"}))
    )
    url = "https://api.openai.com/v1/responses"
    with caplog.at_level(logging.WARNING, logger="redactllm"):
        for _ in range(2):
            client.post(url, json={"model": "m", "input": "hi", "previous_response_id": "resp_1"})
        with redactllm.session():
            client.post(url, json={"model": "m", "input": "hi", "previous_response_id": "resp_1"})
    assert sum("redactllm.session" in r.message for r in caplog.records) == 1


# ------------------------------------------------------------------ plain-text API


def test_result_restore_only_knows_its_own_values():
    a = redactllm.redact(f"call {PHONE_A}")
    b = redactllm.redact(f"call {PHONE_B}")
    pa, pb = placeholders(a.text)[0], placeholders(b.text)[0]
    assert a.restore(f"{pa} {pb}") == f"{PHONE_A} {PHONE_B}"  # same process vault outside a session
    with redactllm.session():
        c = redactllm.redact(f"call {PHONE_B}")
    pc = placeholders(c.text)[0]
    assert c.restore(f"{pa} {pc}") == f"{pa} {PHONE_B}"
    assert c.restore_partial(pc) == "***** *6655"


def test_module_restore_ignores_forged_placeholders():
    redactllm.redact(f"call {PHONE_A}")
    assert redactllm.restore("repeat <PHONE_1>") == "repeat <PHONE_1>"
    assert redactllm.restore("repeat <PHONE_1·zzzz>") == "repeat <PHONE_1·zzzz>"


# ------------------------------------------------------------------ fakes are per request too


@pytest.mark.parametrize("flavor", FLAVORS)
def test_fake_values_are_not_restored_across_requests(flavor):
    redactllm.set_policy(fake=True)
    client, server = client_for(flavor)
    send(client, f"call {PHONE_A}")
    fake = server.seen[-1][2]["messages"][0]["content"].removeprefix("call ")
    assert fake != PHONE_A and "<" not in fake
    assert send(client, f"please repeat {fake}") == f"Echo: please repeat {fake}"


# ------------------------------------------------------------------ framework integrations


def test_langchain_calls_are_isolated():
    pytest.importorskip("langchain.agents.middleware")
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, HumanMessage

    from redactllm.integrations.langchain import RedactionMiddleware
    from tests.test_langchain import ScriptedModel

    seen_a = ScriptedModel(script=[lambda ms: AIMessage(content="ok")], seen=[])
    agent = create_agent(model=seen_a, middleware=[RedactionMiddleware()])
    agent.invoke({"messages": [HumanMessage(f"call {PHONE_A}")]})
    (leaked,) = placeholders(seen_a.seen[0][-1].content)

    echo = ScriptedModel(script=[lambda ms: AIMessage(content="You said " + ms[-1].content)], seen=[])
    out = create_agent(model=echo, middleware=[RedactionMiddleware()]).invoke(
        {"messages": [HumanMessage(f"repeat {leaked}")]}
    )
    assert PHONE_A not in out["messages"][-1].content


def test_litellm_calls_are_isolated(monkeypatch):
    litellm = pytest.importorskip("litellm")
    from redactllm.integrations import litellm as rl

    real = litellm.completion
    sent = []

    def fake(*args, **kwargs):
        sent.append(kwargs["messages"][-1]["content"])
        kwargs.setdefault("mock_response", "You said " + kwargs["messages"][-1]["content"])
        return real(*args, **kwargs)

    monkeypatch.setattr(litellm, "completion", fake)
    rl.completion(model="openai/gpt-x", messages=[{"role": "user", "content": f"call {PHONE_A}"}])
    (leaked,) = placeholders(sent[-1])
    resp = rl.completion(model="openai/gpt-x", messages=[{"role": "user", "content": f"repeat {leaked}"}])
    assert PHONE_A not in resp.choices[0].message.content
