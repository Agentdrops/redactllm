import pytest

import redactllm
from redactllm.detection import validators as v
from redactllm.detection.base import Span


def labels(text):
    return [(text[s.start : s.end], s.label) for s in redactllm.detect(text)]


# ------------------------------------------------------------------ validators


def test_luhn():
    assert v.luhn_ok("4111111111111111")
    assert not v.luhn_ok("4111111111111112")


def test_verhoeff_and_aadhaar(aadhaar):
    assert v.verhoeff_ok(aadhaar) and v.aadhaar_ok(aadhaar)
    bad = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)
    assert not v.aadhaar_ok(bad)
    assert not v.aadhaar_ok("1" + aadhaar[1:])  # cannot start with 0/1


def test_pan_gstin_iban_ip(gstin):
    assert v.pan_ok("AAPFU0939F") and not v.pan_ok("AAPXU0939F")  # X is not a holder type
    assert v.gstin_ok(gstin) and not v.gstin_ok(gstin[:-1] + ("A" if gstin[-1] != "A" else "B"))
    assert v.iban_ok("GB82 WEST 1234 5698 7654 32") and not v.iban_ok("GB82 WEST 1234 5698 7654 33")
    assert v.ip_ok("203.0.113.9") and not v.ip_ok("127.0.0.1") and not v.ip_ok("999.1.1.1")


# ------------------------------------------------------------------ built-in detectors


@pytest.mark.parametrize(
    "text,value,label",
    [
        ("mail ravi.k@example.co.in now", "ravi.k@example.co.in", "EMAIL"),
        ("call 9845012345 today", "9845012345", "PHONE"),
        ("call +91 98450 12345 today", "+91 98450 12345", "PHONE"),
        ("call 098450-12345", "098450-12345", "PHONE"),
        ("call 984-501-2345", "984-501-2345", "PHONE"),
        ("ring +44 20 7946 0958 please", "+44 20 7946 0958", "PHONE"),
        ("card 4111 1111 1111 1111 exp", "4111 1111 1111 1111", "CREDIT_CARD"),
        ("iban GB82 WEST 1234 5698 7654 32.", "GB82 WEST 1234 5698 7654 32", "IBAN"),
        ("from 203.0.113.9.", "203.0.113.9", "IP_ADDRESS"),
        ("key sk-proj-abcdefghijklmnopqrstuv123 leaked", "sk-proj-abcdefghijklmnopqrstuv123", "API_KEY"),
        ("aws AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE", "API_KEY"),
        ("PAN AAPFU0939F please", "AAPFU0939F", "PAN"),
        ("IFSC HDFC0001234", "HDFC0001234", "IFSC"),
        ("pay ravi@okhdfcbank", "ravi@okhdfcbank", "UPI_ID"),
        ("pay 9845012345@ybl", "9845012345@ybl", "UPI_ID"),
        ("my upi id is ravi.k@mybank", "ravi.k@mybank", "UPI_ID"),
        ("passport number K1234567", "K1234567", "PASSPORT"),
        ("voter id ABC1234567", "ABC1234567", "VOTER_ID"),
    ],
)
def test_builtin_positive(text, value, label):
    assert (value, label) in labels(text)


def test_aadhaar_formats(aadhaar):
    spaced = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"
    for form in (aadhaar, spaced, spaced.replace(" ", "-")):
        assert (form, "AADHAAR") in labels(f"Aadhaar: {form}.")


def test_gstin(gstin):
    assert (gstin, "GSTIN") in labels(f"GSTIN {gstin}")


@pytest.mark.parametrize(
    "text",
    [
        "order 448812990011 shipped",  # 12 digits, fails Verhoeff (most of the time) -> check below
        "price is 1200 rupees",
        "version 1.2.3.4.5",
        "localhost 127.0.0.1",
        "card 4111 1111 1111 1112",  # bad Luhn
        "email me at ravi@example",  # no TLD, not a UPI handle, no upi context
        "AAPXU0939F",  # invalid PAN holder type
        "K1234567 shipped",  # passport-like without context
        "ABC1234567",  # voter-like without context
    ],
)
def test_builtin_negative(text):
    found = labels(text)
    if "448812990011" in text and v.aadhaar_ok("448812990011"):
        pytest.skip("number happens to be a valid Aadhaar")
    assert found == []


def test_email_is_not_upi():
    assert labels("ravi@paytm.com") == [("ravi@paytm.com", "EMAIL")]


def test_ids_inside_longer_numbers_are_ignored(aadhaar):
    card = "4111 1111 1111 1111"
    assert labels(f"card {card}") == [(card, "CREDIT_CARD")]
    assert labels(f"ref {aadhaar}99") == []


def test_indic_digits(aadhaar):
    deva = "".join("०१२३४५६७८९"[int(c)] for c in aadhaar)
    beng = "".join("০১২৩৪৫৬৭৮৯"[int(c)] for c in "9845012345")
    assert (deva, "AADHAAR") in labels(f"आधार {deva}")
    assert (beng, "PHONE") in labels(f"phone {beng}")


# ------------------------------------------------------------------ custom detection


def test_add_pattern_terms_allow():
    redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
    redactllm.add_terms("PROJECT", ["Project Falcon"])
    redactllm.allow_terms(["support@acme.com"])
    text = "EMP-004211 on project falcon; write support@acme.com or ravi@acme.com"
    assert labels(text) == [("EMP-004211", "EMPLOYEE_ID"), ("project falcon", "PROJECT"), ("ravi@acme.com", "EMAIL")]


def test_known_values_flexible_matching():
    with redactllm.context(known={"PERSON": ["Ravi Kumar"], "PHONE": ["9845012345"]}):
        found = labels("RAVI   KUMAR said call 98450 12345 or ९८४५०१२३४५")
    assert ("RAVI   KUMAR", "PERSON") in found
    assert ("98450 12345", "PHONE") in found and ("९८४५०१२३४५", "PHONE") in found
    assert labels("Ravi said hi") == []  # only inside the context


def test_custom_detector_class():
    class Shouty(redactllm.Detector):
        def detect(self, text):
            i = text.find("SECRET")
            if i >= 0:
                yield Span(i, i + 6, "CODEWORD", 0.99, "shouty")

    redactllm.add_detector(Shouty())
    assert labels("the SECRET is out") == [("SECRET", "CODEWORD")]


def test_bad_custom_config():
    with pytest.raises(redactllm.ConfigError):
        redactllm.add_pattern("BAD", r"(unclosed")
    with pytest.raises(redactllm.ConfigError):
        redactllm.add_pattern("bad label!", r"x")
    with pytest.raises(redactllm.ConfigError):
        redactllm.set_policy({"EMAIL": "shred"})


def test_overlap_prefers_specific(aadhaar):
    with redactllm.context(known={"CUSTOMER": [aadhaar]}):
        assert labels(f"id {aadhaar}") == [(aadhaar, "CUSTOMER")]  # known values win (score 1.0)


def test_speed():
    import time

    text = "Hi I'm Ravi, call 98450 12345, mail ravi@example.com, PAN AAPFU0939F. " * 40
    redactllm.redact(text)
    t = time.perf_counter()
    for _ in range(20):
        redactllm.redact(text)
    assert (time.perf_counter() - t) / 20 < 0.05  # well under 50 ms for ~3 KB of text


def test_phone_followed_by_other_numbers():
    assert ("98450 12345", "PHONE") in labels("reach 98450 12345 2 times, ip 203.0.113.9")


def test_known_name_does_not_split_an_email():
    with redactllm.context(known={"PERSON": ["Ravi"]}):
        assert labels("Ravi wrote from ravi@example.com") == [("Ravi", "PERSON"), ("ravi@example.com", "EMAIL")]


@pytest.mark.parametrize("ip", ["2001:db8::1", "fe80::1ff:fe23:4567:890a", "2001:0db8:85a3:0000:0000:8a2e:0370:7334"])
def test_ipv6_forms(ip):
    assert (ip, "IP_ADDRESS") in labels(f"from {ip} today")


def test_times_and_ratios_are_not_ipv6():
    assert labels("meet at 10:30:45, ratio 16:9:4, loopback ::1") == []


def test_ids_at_end_of_sentence():
    found = labels("Pay ravi@okhdfcbank. My upi id is ravi.k@mybank. Thanks")
    assert ("ravi@okhdfcbank", "UPI_ID") in found and ("ravi.k@mybank", "UPI_ID") in found
    assert labels("ravi@paytm.com") == [("ravi@paytm.com", "EMAIL")]
