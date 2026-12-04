"""Restore with part of each value hidden ("***** *2345"), chosen per kind of value. No API key needed.

Useful when the answer is shown to someone who shouldn't see full numbers: a support agent's
screen, a log line, a shared transcript.

python examples/09_restore_partial.py
"""

import redactllm
from redactllm.reveal import keep_first

text = (
    "I'm Ravi Kumar, call +91 98450 12345 or mail ravi@example.com. Aadhaar 2345 6789 0124, "
    "card 4111 1111 1111 1111, PAN AAPFU0939F. Deliver to Flat 302, Sai Residency, Pune 411001."
)
# Names and addresses have no fixed format: pass the ones your app knows (from the user record).
known = {"PERSON": ["Ravi Kumar"], "ADDRESS": ["Flat 302, Sai Residency, Pune 411001"]}
with redactllm.context(known=known):
    masked = redactllm.redact(text).text
print("to the model:   ", masked)

# Pretend this came back from the model; it repeats placeholders, never real values.
reply = (
    "Thanks <PERSON_1>! We'll call <PHONE_1> and email <EMAIL_1>. The order for card <CREDIT_CARD_1> "
    "(PAN <PAN_1>, Aadhaar <AADHAAR_1>) ships to <ADDRESS_1>."
)

print("full restore:   ", redactllm.restore(reply))
# Defaults: phone/Aadhaar/card/PAN keep the last 4, email keeps the first letter and the domain,
# names and addresses come back in full.
print("partial restore:", redactllm.restore_partial(reply))

# Your own rules, per label: an int keeps that many last characters; "show", "hide" or any function.
print(
    "custom rules:   ",
    redactllm.restore_partial(
        reply,
        rules={
            "PHONE": 2,
            "PERSON": "hide",
            "ADDRESS": lambda a: a.split(",")[-1].strip(),  # only the city and PIN
            "EMAIL": "show",
        },
        char="X",
    ),
)

# Your own labels come back in full unless you give them a rule.
redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
note = redactllm.redact("Escalated by EMP-004211").text
print("own label:      ", redactllm.restore_partial(note, rules={"EMPLOYEE_ID": keep_first(3)}))

# Streaming: placeholders split across chunks are handled too.
render = redactllm.reveal.resolve()  # the default rules as a render function
stream = redactllm.StreamRestorer(redactllm.default_redactor().current_vault(), render=render)
chunks = ["We'll call <PHO", "NE_1> at 5 pm, ", "<PERSON_1>."]
print("streamed:       ", "".join(stream.feed(c) for c in chunks) + stream.flush())
