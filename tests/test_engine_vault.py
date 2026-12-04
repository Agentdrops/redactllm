import pytest

import redactllm
from redactllm import StreamRestorer, Vault


def test_redact_restore_roundtrip():
    text = "Ravi: call 98450 12345, mail ravi@example.com"
    r = redactllm.redact(text)
    assert r.text == "Ravi: call <PHONE_1>, mail <EMAIL_1>"
    assert r.counts == {"PHONE": 1, "EMAIL": 1} and r.changed
    assert redactllm.restore(r.text) == text


def test_same_value_same_placeholder_across_calls():
    a = redactllm.redact("call 98450 12345").text
    b = redactllm.redact("again: +91 98450-12345 and 9988776655").text
    assert a == "call <PHONE_1>"
    assert b == "again: <PHONE_1> and <PHONE_2>"


def test_restore_tolerates_model_variations():
    redactllm.redact("call 98450 12345")
    for variant in ("<PHONE_1>", "<phone_1>", "<PHONE 1>", "< PHONE_1 >"):
        assert redactllm.restore(f"ok {variant}") == "ok 98450 12345"
    assert redactllm.restore("unknown <PHONE_9> stays") == "unknown <PHONE_9> stays"
    assert redactllm.restore("math: 3 < 4 and <b>html</b>") == "math: 3 < 4 and <b>html</b>"


def test_policies():
    redactllm.set_policy({"EMAIL": "hash", "PHONE": "drop", "IP_ADDRESS": "allow"})
    r = redactllm.redact("ravi@example.com 98450 12345 203.0.113.9")
    email_h, phone_d, ip = r.text.split()
    assert email_h.startswith("<EMAIL#") and len(email_h) == len("<EMAIL#12345678>")
    assert phone_d == "<PHONE>" and ip == "203.0.113.9"
    assert redactllm.restore(r.text) == r.text  # hash/drop are not reversible
    assert redactllm.redact("ravi@example.com").text == email_h  # hash is stable


def test_session_isolates_numbering():
    redactllm.redact("98450 12345")
    with redactllm.session() as vault:
        assert redactllm.redact("9988776655").text == "<PHONE_1>"
        assert len(vault) == 1
    assert redactllm.redact("9988776655").text == "<PHONE_2>"


def test_vault_eviction_and_clear():
    vault = Vault(max_entries=2)
    p1 = vault.placeholder("PHONE", "9845012345")
    vault.placeholder("PHONE", "9988776655")
    vault.placeholder("PHONE", "9123456789")
    assert len(vault) == 2 and vault.restore(p1) == p1  # oldest evicted
    vault.clear()
    assert len(vault) == 0


def test_json_text_restore_escapes():
    vault = Vault()
    ph = vault.placeholder("PERSON", 'Ravi "RK" Kumar')
    assert vault.restore_json_text(f'{{"name": "{ph}"}}') == '{"name": "Ravi \\"RK\\" Kumar"}'


@pytest.mark.parametrize("cut", range(1, 40))
def test_stream_restorer_any_split(cut):
    vault = Vault()
    ph = vault.placeholder("PHONE", "98450 12345")
    text = f"Sure, I will call {ph} today. 3 < 4"
    r = StreamRestorer(vault)
    out = r.feed(text[:cut]) + r.feed(text[cut:]) + r.flush()
    assert out == text.replace(ph, "98450 12345")


def test_stream_restorer_char_by_char():
    vault = Vault()
    ph1, ph2 = vault.placeholder("PERSON", "Ravi"), vault.placeholder("EMAIL", "r@x.io")
    text = f"<<{ph1}> wrote to {ph2}<"
    r = StreamRestorer(vault)
    out = "".join(r.feed(ch) for ch in text) + r.flush()
    assert out == "<<Ravi> wrote to r@x.io<"


def test_audit_listener_counts_only():
    events = []
    redactllm.on_redact(events.append)
    from redactllm.core.config import emit_audit

    emit_audit({"direction": "request", "mode": "redact", "counts": {"PHONE": 1}})
    assert events == [{"direction": "request", "mode": "redact", "counts": {"PHONE": 1}}]

    @redactllm.on_redact
    def broken(_):
        raise RuntimeError("boom")

    emit_audit({"counts": {"EMAIL": 1}})  # must not raise


def test_configure_and_env(monkeypatch):
    redactllm.configure(mode="detect", on_error="passthrough")
    assert redactllm.effective_mode() == "detect" and redactllm.get_config().on_error == "passthrough"
    monkeypatch.setenv("REDACTLLM_MODE", "off")
    assert redactllm.effective_mode() == "off"
    with pytest.raises(redactllm.ConfigError):
        redactllm.configure(mode="loud")
    with pytest.raises(redactllm.ConfigError):
        redactllm.configure(on_error="ignore")
