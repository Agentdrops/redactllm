import pytest

import redactllm


def labels(text):
    return [(text[s.start : s.end], s.label) for s in redactllm.detect(text)]


def people(text):
    return [v for v, label in labels(text) if label == "PERSON"]


def addresses(text):
    return [v for v, label in labels(text) if label == "ADDRESS"]


# ------------------------------------------------------------------ names


@pytest.mark.parametrize(
    "text,name",
    [
        # honorifics
        ("Mr. Ravi Kumar called", "Ravi Kumar"),
        ("meet Dr Sharma at 5", "Sharma"),
        ("Smt. Lakshmi Devi signed", "Lakshmi Devi"),
        ("Shri R. K. Rao presided", "R. K. Rao"),
        ("MRS ANITA DESAI", "ANITA DESAI"),
        ("Dr. A. P. J. Kalam", "A. P. J. Kalam"),
        # strong cues
        ("My name is Abhiram Venkat and I need help", "Abhiram Venkat"),
        ("my name is ravi kumar", "ravi kumar"),
        ("myself Pooja, from Pune", "Pooja"),
        ("mera naam Rohit hai", "Rohit"),
        ("Name: Anitha Sharma\nAge: 32", "Anitha Sharma"),
        ("Father's name - Suresh Patel", "Suresh Patel"),
        ("Patient Name: Fatima Shaikh", "Fatima Shaikh"),
        # weak cues need a listed name
        ("I'm Ravi, call me", "Ravi"),
        ("Hi, this is Priya from Acme", "Priya"),
        ("i am pooja", "pooja"),
        # relation markers, and the name before them
        ("S/o Ramesh Kumar", "Ramesh Kumar"),
        ("w/o Gurpreet Kaur", "Gurpreet Kaur"),
        ("daughter of Mohan Lal", "Mohan Lal"),
        # name lists
        ("Priya Venkataraman joined", "Priya Venkataraman"),
        ("then Anitha Sharma joined", "Anitha Sharma"),
        ("Thanks Ravi Kumar, see you", "Ravi Kumar"),
        ("K.S. Ramesh and team", "K.S. Ramesh"),
        ("Sharma ji will call", "Sharma"),
        ("Ravi here.", "Ravi"),
        ("Mary D'Souza arrived", "Mary D'Souza"),
    ],
)
def test_person_positive(text, name):
    assert name in people(text)


def test_both_sides_of_a_relation_marker():
    assert people("RAVI KUMAR S/O RAMESH KUMAR") == ["RAVI KUMAR", "RAMESH KUMAR"]
    assert people("Ravi Kumar S/o Ramesh Kumar") == ["Ravi Kumar", "Ramesh Kumar"]


@pytest.mark.parametrize(
    "text",
    [
        "I am happy. This is great. I'm fine.",
        "Contact Sharma for details",  # a lone surname with no cue
        "Rajiv Gandhi Road and Indira Nagar are busy",  # place names
        "see you at Rajiv Gandhi Hospital",
        "Ganesh Chaturthi and Durga Puja are festivals",
        "MS Word and Gen Z and Miss you",
        "The Main Street Project",
        "my name is not important",
        "file name: report.pdf",
        "ravi.kumar@example.com wrote",
        "Please Call Me Back",
        "Lord Krishna and Arjun in the Bhagavad Gita",
    ],
)
def test_person_negative(text):
    assert people(text) == []


def test_add_names():
    assert people("Zorawar Thapliyal joined") == []
    redactllm.add_names(first_names=["Zorawar"])
    assert people("Zorawar Thapliyal joined") == ["Zorawar Thapliyal"]
    redactllm.add_names(surnames=["Thapliyal"])
    assert people("then Mehrunissa Thapliyal joined") == ["Mehrunissa Thapliyal"]


def test_known_value_wins_over_detected_name():
    with redactllm.context(known={"CUSTOMER": ["Ravi Kumar"]}):
        assert labels("Mr. Ravi Kumar called") == [("Ravi Kumar", "CUSTOMER")]


# ------------------------------------------------------------------ addresses


@pytest.mark.parametrize(
    "text,address",
    [
        (
            "Flat 302, Sai Residency, Koramangala 4th Block, Bengaluru 560034",
            "Flat 302, Sai Residency, Koramangala 4th Block, Bengaluru 560034",
        ),
        ("deliver to 12, MG Road, Pune 411001 please", "12, MG Road, Pune 411001"),
        ("near Shiv Mandir, Andheri East, Mumbai 400069", "near Shiv Mandir, Andheri East, Mumbai 400069"),
        ("My address is House No 45, Sector 21, Gurgaon, Haryana", "House No 45, Sector 21, Gurgaon, Haryana"),
        ("I live at 3 Gandhi Street, T. Nagar", "3 Gandhi Street, T. Nagar"),
        (
            "Address: Prestige Shantiniketan, Whitefield, Bengaluru 560066",
            "Prestige Shantiniketan, Whitefield, Bengaluru 560066",
        ),
        ("R/o H.No 12-3-456, Ameerpet, Hyderabad 500016", "H.No 12-3-456, Ameerpet, Hyderabad 500016"),
        ("#45, 2nd Cross, Jayanagar, Bangalore", "#45, 2nd Cross, Jayanagar, Bangalore"),
        ("ship it to plot no 7, opp. SBI, Salt Lake, Kolkata 700091", "plot no 7, opp. SBI, Salt Lake, Kolkata 700091"),
        ("flat 4b, green park extension, new delhi 110016", "flat 4b, green park extension, new delhi 110016"),
        ("Address: Flat 302, Prestige Lakeside.", "Flat 302, Prestige Lakeside"),
    ],
)
def test_address_positive(text, address):
    assert addresses(text) == [address]


@pytest.mark.parametrize(
    "text",
    [
        "We met on MG Road, Bengaluru last week.",  # a street and a city: not someone's home
        "Our office in Mumbai 400001 is closed.",
        "OTP is 560034, do not share",
        "the main issue is phase two of the project",
        "I moved from Pune to Chennai in 2019",
        "won 1st prize in block 3 of the contest",
        "Flat 302 is lovely",
        "Order #4521 shipped from Building 7, Phase 2 warehouse.",
        "Ram usage hit 90% on server 3, Sector 7 cluster in Pune.",
        "Version 2.3, Section 4, Block 12 of the config file",
    ],
)
def test_address_negative(text):
    assert addresses(text) == []


def test_address_and_phone_side_by_side():
    text = "Flat 302, Sai Residency, Pune 411001. Call 98450 12345"
    assert labels(text) == [("Flat 302, Sai Residency, Pune 411001", "ADDRESS"), ("98450 12345", "PHONE")]


def test_full_record_round_trip():
    text = "Ravi Kumar S/o Ramesh Kumar, R/o Flat 302, Sai Residency, Indiranagar, Bengaluru 560038"
    r = redactllm.redact(text)
    assert r.text == "<PERSON_1> S/o <PERSON_2>, R/o <ADDRESS_1>"
    assert redactllm.restore(r.text) == text


def test_policy_can_turn_names_and_addresses_off():
    redactllm.set_policy({"PERSON": "allow", "ADDRESS": "allow"})
    text = "I'm Ravi, Flat 302, Sai Residency, Pune 411001"
    assert redactllm.redact(text).text == text


def test_speed_with_names_and_addresses():
    import time

    text = (
        "Hi I'm Ravi Kumar S/o Ramesh, Flat 302, Sai Residency, Koramangala, Bengaluru 560034. "
        "Mr. Sharma will call 98450 12345, mail ravi@example.com. "
    ) * 30
    redactllm.redact(text)
    t = time.perf_counter()
    for _ in range(20):
        redactllm.redact(text)
    assert (time.perf_counter() - t) / 20 < 0.05
