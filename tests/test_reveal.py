import pytest

import redactllm
from redactllm import StreamRestorer, Vault
from redactllm.reveal import email, hide, keep_first, keep_last, resolve


def test_rule_helpers_keep_the_shape():
    assert keep_last(4)("+91 98450 12345") == "+** ***** *2345"
    assert keep_first(4)("sk-proj-abc123") == "sk-pr**-******"
    assert email()("ravi.k@example.co.in") == "r***.*@example.co.in"
    assert email()("ravi@okhdfcbank") == "r***@okhdfcbank"
    assert hide("#")("Ravi Kumar") == "#### #####"
    assert keep_last(4)("12") == "12"  # shorter than n: nothing to hide


def test_default_rules_per_label(aadhaar):
    text = (
        f"I'm Ravi Kumar, call +91 98450 12345, mail ravi@example.com, Aadhaar {aadhaar}, "
        "card 4111 1111 1111 1111, pay ravi@okhdfcbank, PAN AAPFU0939F, Flat 302, Sai Residency, Pune 411001"
    )
    known = {"PERSON": ["Ravi Kumar"], "ADDRESS": ["Flat 302, Sai Residency, Pune 411001"]}
    with redactllm.context(known=known):
        masked = redactllm.redact(text).text
    assert "Ravi Kumar" not in masked and "Sai Residency" not in masked
    out = redactllm.restore_partial(masked)
    assert "Ravi Kumar" in out  # names are shown in full
    assert "Flat 302, Sai Residency, Pune 411001" in out  # and so are addresses
    assert "+** ***** *2345" in out
    assert "r***@example.com" in out and "r***@okhdfcbank" in out
    assert "********" + aadhaar[-4:] in out
    assert "**** **** **** 1111" in out
    assert "******939F" in out
    assert redactllm.restore(masked) == text  # plain restore is unchanged


def test_custom_rules_and_char():
    with redactllm.context(known={"PERSON": ["Ravi"]}):
        masked = redactllm.redact("I'm Ravi, call 98450 12345, mail ravi@example.com").text
    out = redactllm.restore_partial(masked, rules={"phone": 2, "PERSON": "hide", "EMAIL": "show"}, char="X")
    assert out == "I'm XXXX, call XXXXX XXX45, mail ravi@example.com"
    out = redactllm.restore_partial(masked, rules={"PHONE": lambda v: "[phone ending " + v[-2:] + "]"})
    assert out == "I'm Ravi, call [phone ending 45], mail r***@example.com"


def test_custom_labels_show_in_full_unless_given_a_rule():
    redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
    masked = redactllm.redact("id EMP-004211").text
    assert redactllm.restore_partial(masked) == "id EMP-004211"
    assert redactllm.restore_partial(masked, rules={"EMPLOYEE_ID": keep_first(3)}) == "id EMP-******"


def test_unknown_placeholders_untouched():
    assert redactllm.restore_partial("see <PHONE_9>") == "see <PHONE_9>"


@pytest.mark.parametrize("bad", ["partial", True, 2.5])
def test_bad_rule(bad):
    with pytest.raises(redactllm.ConfigError):
        redactllm.restore_partial("x", rules={"PHONE": bad})


def test_json_and_stream_restore_take_a_render():
    vault = Vault()
    ph = vault.placeholder("PHONE", "98450 12345")
    render = resolve()
    assert vault.restore_json_text(f'{{"n": "{ph}"}}', render) == '{"n": "***** *2345"}'
    s = StreamRestorer(vault, render=render)
    out = s.feed("call <PHO") + s.feed("NE_1> now") + s.flush()
    assert out == "call ***** *2345 now"
