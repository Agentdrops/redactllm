import random
import re

import pytest

import redactllm
from redactllm import StreamRestorer, Vault, fakes
from redactllm.detection import validators as v
from tests.test_transport import FLAVORS, MSG, chat, client_for, stream_text

RNG = random.Random(7)


def digits(s):
    return re.sub(r"\D", "", s)


# ------------------------------------------------------------------ fakers make valid, same-shape values


@pytest.mark.parametrize("_", range(30))
def test_fakers_are_valid_and_keep_the_layout(_, aadhaar, gstin):
    phone = fakes.fake_phone("+91 98450 12345", RNG)
    assert re.fullmatch(r"\+91 [6-9]\d{4} \d{5}", phone)
    assert re.fullmatch(r"0[6-9]\d{2}-\d{3}-\d{4}", fakes.fake_phone("0984-501-2345", RNG))
    assert re.fullmatch(r"\+44 \d{2} \d{4} \d{4}", fakes.fake_phone("+44 20 7946 0958", RNG))
    a = fakes.fake_aadhaar(f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}", RNG)
    assert re.fullmatch(r"\d{4} \d{4} \d{4}", a) and v.aadhaar_ok(digits(a))
    card = fakes.fake_card("4111-1111-1111-1111", RNG)
    assert card[0] == "4" and card.count("-") == 3 and v.luhn_ok(digits(card))
    iban = fakes.fake_iban("GB82 WEST 1234 5698 7654 32", RNG)
    assert iban.startswith("GB") and len(iban) == len("GB82 WEST 1234 5698 7654 32") and v.iban_ok(iban)
    pan = fakes.fake_pan("AAPFU0939F", RNG)
    assert v.pan_ok(pan) and pan[3] == "F"  # same holder type
    g = fakes.fake_gstin(gstin, RNG)
    assert v.gstin_ok(g) and g[:2] == gstin[:2]
    assert re.fullmatch(r"HDFC0\d{6}", fakes.fake_ifsc("HDFC0001234", RNG))
    assert fakes.fake_email("ravi@acme.co.in", RNG).endswith("@example.in")
    assert fakes.fake_upi("ravi@okhdfcbank", RNG).endswith("@okhdfcbank")
    assert re.fullmatch(r"[6-9]\d{9}@ybl", fakes.fake_upi("9845012345@ybl", RNG))
    assert v.ip_ok(fakes.fake_ip("203.0.113.9", RNG)) and fakes.fake_ip("2001:db8::1", RNG).startswith("2001:db8::")
    key = fakes.fake_api_key("sk-proj-abcdefghijklmnopqrstuv123", RNG)
    assert key.startswith("sk-proj-") and len(key) == len("sk-proj-abcdefghijklmnopqrstuv123")
    assert len(fakes.fake_person("Ravi Kumar", RNG).split()) == 2
    assert fakes.fake_person("RAVI KUMAR", RNG).isupper()


# ------------------------------------------------------------------ policy


def test_fake_switch_and_round_trip(aadhaar):
    text = f"I'm Ravi Kumar, call +91 98450 12345, mail ravi@example.com, Aadhaar {aadhaar}, PAN AAPFU0939F"
    redactllm.set_policy(fake=True)
    with redactllm.context(known={"PERSON": ["Ravi Kumar"]}):
        r = redactllm.redact(text)
    assert "<" not in r.text and r.counts == {"PERSON": 1, "PHONE": 1, "EMAIL": 1, "AADHAAR": 1, "PAN": 1}
    assert all(e.action == "fake" for e in r.entities)
    for e in r.entities:
        assert e.text not in r.text and e.replacement in r.text
    assert redactllm.restore(r.text) == text
    # the fakes look real: the detectors recognise them
    assert {s.label for s in redactllm.detect(r.text)} == {"PHONE", "EMAIL", "AADHAAR", "PAN"}

    redactllm.set_policy(fake=False)
    assert redactllm.redact("call 9988776655").text == "call <PHONE_1>"


def test_fake_per_label():
    redactllm.set_policy({"PHONE": "fake", "EMAIL": "hash"})
    r = redactllm.redact("call 98450 12345, mail ravi@example.com")
    phone, email = r.entities
    assert phone.action == "fake" and re.fullmatch(r"[6-9]\d{4} \d{5}", phone.replacement)
    assert email.replacement.startswith("<EMAIL#")
    redactllm.configure(fake=True)  # the switch leaves explicit actions alone
    assert redactllm.redact("ravi@example.com").entities[0].action == "hash"


def test_same_value_same_fake_any_spelling():
    redactllm.set_policy(fake=True)
    a = redactllm.redact("call 98450 12345").entities[0].replacement
    assert redactllm.redact("again +91 98450-12345").entities[0].replacement == a


def test_labels_without_a_faker_use_placeholders():
    redactllm.set_policy(fake=True)
    redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
    with redactllm.context(known={"ADDRESS": ["Flat 302, Sai Residency, Pune 411001"]}):
        r = redactllm.redact("EMP-004211 lives at Flat 302, Sai Residency, Pune 411001")
    assert r.text == "<EMPLOYEE_ID_1> lives at <ADDRESS_1>"
    assert [e.action for e in r.entities] == ["mask", "mask"]


def test_set_faker():
    redactllm.set_policy({"EMPLOYEE_ID": "fake"})
    redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
    redactllm.set_faker("EMPLOYEE_ID", lambda value, rng: f"EMP-{rng.randint(0, 999999):06d}")
    r = redactllm.redact("ticket by EMP-004211")
    assert re.fullmatch(r"ticket by EMP-\d{6}", r.text) and r.text != "ticket by EMP-004211"
    assert redactllm.restore(r.text) == "ticket by EMP-004211"
    with pytest.raises(redactllm.ConfigError):
        redactllm.set_faker("X", "not a function")


def test_broken_or_stuck_faker_falls_back_to_placeholder():
    redactllm.set_policy(fake=True)
    redactllm.set_faker("PHONE", lambda value, rng: "1234567890")  # always the same fake
    a = redactllm.redact("call 98450 12345")
    b = redactllm.redact("call 99887 76655")
    assert a.text == "call 1234567890" and b.text == "call <PHONE_1>"  # never two values, one fake
    redactllm.set_faker("PHONE", lambda value, rng: 1 / 0)
    assert redactllm.redact("call 91234 56789").text == "call <PHONE_2>"


def test_fake_never_collides_with_the_request(monkeypatch):
    names = iter(["Arjun", "Arjun", "Kavya"])
    redactllm.set_policy({"PERSON": "fake"})
    redactllm.set_faker("PERSON", lambda value, rng: next(names))
    with redactllm.context(known={"PERSON": ["Ravi"]}):
        r = redactllm.redact("Ravi and Arjun are friends")  # "Arjun" is already in the text
    assert r.text == "Kavya and Arjun are friends"
    assert redactllm.restore("Kavya and Arjun") == "Ravi and Arjun"


# ------------------------------------------------------------------ restore


def test_restore_tolerates_how_models_rewrite_fakes():
    vault = Vault()
    phone = vault.fake("PHONE", "+91 98450 12345", lambda v, r: "+91 87654 32109")
    name = vault.fake("PERSON", "Ravi Kumar", lambda v, r: "Arjun Mehta", aliases=True)
    assert (phone, name) == ("+91 87654 32109", "Arjun Mehta")
    for said, back in [
        ("+91 87654 32109", "+91 98450 12345"),
        ("+918765432109", "+91 98450 12345"),
        ("87654-32109", "+91 98450 12345"),  # country code dropped
        ("८७६५४३२१०९", "+91 98450 12345"),  # Devanagari digits
        ("ARJUN  MEHTA", "Ravi Kumar"),
        ("Dear Arjun,", "Dear Ravi,"),  # first name alone
        ("Mr. Mehta's file", "Mr. Kumar's file"),  # surname alone
        ("Arjunan and 987654321090", "Arjunan and 987654321090"),  # not inside other words or numbers
    ]:
        assert vault.restore(said) == back, said
    assert vault.restore_json_text('{"to": "Arjun Mehta"}') == '{"to": "Ravi Kumar"}'


def test_partial_restore_applies_to_fakes():
    redactllm.set_policy(fake=True)
    r = redactllm.redact("call 98450 12345, mail ravi@example.com")
    assert redactllm.restore_partial(r.text) == "call ***** *2345, mail r***@example.com"


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 50])
def test_stream_restore_never_splits_a_fake(piece):
    vault = Vault()
    vault.placeholder("EMAIL", "ravi@example.com")
    vault.fake("PERSON", "Ravi Kumar", lambda v, r: "Arjun Mehta", aliases=True)
    vault.fake("PHONE", "98450 12345", lambda v, r: "87654 32109")
    reply = "Hi Arjun Mehta! We'll call 87654 32109 and write to <EMAIL_1>. Bye Arjun."
    s = StreamRestorer(vault)
    out = "".join(s.feed(reply[i : i + piece]) for i in range(0, len(reply), piece)) + s.flush()
    assert out == "Hi Ravi Kumar! We'll call 98450 12345 and write to ravi@example.com. Bye Ravi."


# ------------------------------------------------------------------ end to end through the HTTP layer


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("stream", [False, True])
def test_http_round_trip_with_fakes(flavor, stream):
    redactllm.set_policy(fake=True)
    client, server = client_for(flavor, stream_piece=2)
    with redactllm.context(known={"PERSON": ["Ravi"]}):
        resp = chat(client, stream=stream)
    sent = server.seen[-1][2]["messages"][0]["content"]
    assert "Ravi" not in sent and "98450 12345" not in sent and "ravi@example.com" not in sent
    assert "<" not in sent  # natural text, no placeholders
    got = stream_text(resp) if stream else resp.json()["choices"][0]["message"]["content"]
    assert got == "Echo: " + MSG
