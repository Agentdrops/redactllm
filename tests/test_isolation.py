"""One user's personal data must never be restored into another user's response.

The attack: user B types a placeholder such as ``<PHONE_1>`` (or the model produces one), and the
response is restored with values from someone else's request.
"""

import concurrent.futures
import contextlib
import importlib
import json
import threading

import pytest

import redactllm
from redactllm.integrations._common import guarded_redact

FLAVORS = [f for f in ("httpx", "httpx2") if importlib.util.find_spec(f)]
URL = "https://api.openai.com/v1/chat/completions"
PHONE_A = "98450 12345"
PHONE_B = "91234 56789"


def echo_client(flavor):
    """A client whose fake model echoes the last user message (placeholders included)."""
    mod = importlib.import_module(flavor)

    def handler(request):
        user = json.loads(request.content)["messages"][-1]["content"]
        body = json.dumps({"choices": [{"message": {"content": f"Echo: {user}"}}]})
        return mod.Response(200, headers={"content-type": "application/json"}, content=body.encode())

    return redactllm.http_client(flavor=flavor, transport=mod.MockTransport(handler))


def ask(client, text):
    resp = client.post(URL, json={"model": "m", "messages": [{"role": "user", "content": text}]})
    return resp.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("flavor", FLAVORS)
def test_placeholder_from_another_request_is_not_restored(flavor):
    client = echo_client(flavor)
    assert ask(client, f"call {PHONE_A}") == f"Echo: call {PHONE_A}"  # user A
    # User B types A's placeholder. B's response must not contain A's number.
    reply = ask(client, "what is <PHONE_1>?")
    assert PHONE_A not in reply
    assert reply == "Echo: what is <PHONE_1>?"


@pytest.mark.parametrize("flavor", FLAVORS)
def test_same_placeholder_number_means_each_users_own_value(flavor):
    client = echo_client(flavor)
    assert ask(client, f"call {PHONE_A}") == f"Echo: call {PHONE_A}"
    assert ask(client, f"call {PHONE_B}") == f"Echo: call {PHONE_B}"  # both were <PHONE_1> upstream


@pytest.mark.parametrize("flavor", FLAVORS)
def test_concurrent_users_each_get_their_own_values(flavor):
    client = echo_client(flavor)
    phones = [f"9{i:04d} {i + 10000:05d}" for i in range(40)]
    barrier = threading.Barrier(8)

    def user(phone):
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=5)
        return phone, ask(client, f"call {phone}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for phone, reply in pool.map(user, phones):
            assert reply == f"Echo: call {phone}"


@pytest.mark.parametrize("flavor", FLAVORS)
def test_nothing_is_kept_in_the_process_vault(flavor):
    ask(echo_client(flavor), f"call {PHONE_A}")
    assert len(redactllm.default_redactor().vault) == 0


@pytest.mark.parametrize("flavor", FLAVORS)
def test_session_keeps_numbering_across_requests(flavor):
    """Opt-in: one conversation's vault, for APIs that keep earlier turns server-side."""
    client = echo_client(flavor)
    with redactllm.session() as vault:
        ask(client, f"call {PHONE_A}")
        assert ask(client, "remind me of <PHONE_1>") == f"Echo: remind me of {PHONE_A}"
    assert len(vault) == 1
    assert ask(client, "remind me of <PHONE_1>") == "Echo: remind me of <PHONE_1>"  # outside: isolated


def test_integrations_get_a_fresh_vault_per_call():
    r = redactllm.default_redactor()
    first = guarded_redact("test", None, lambda c: c.text(f"call {PHONE_A}"))
    second = guarded_redact("test", None, lambda c: c.text(f"call {PHONE_B}"))
    (_, vault_a), (_, vault_b) = first, second
    assert vault_a is not vault_b
    assert vault_b.restore("<PHONE_1>") == PHONE_B
    assert len(r.vault) == 0


def test_redact_result_restores_only_its_own_values():
    a = redactllm.redact(f"call {PHONE_A}", vault=redactllm.Vault())
    b = redactllm.redact(f"call {PHONE_B}", vault=redactllm.Vault())
    assert a.text == b.text == "call <PHONE_1>"
    assert a.restore("ok <PHONE_1>") == f"ok {PHONE_A}"
    assert b.restore("ok <PHONE_1>") == f"ok {PHONE_B}"
    assert a.restore_partial("<PHONE_1>").endswith("2345")
