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
    result = redactllm.redact(text)
print("to the model:   ", result.text)

# Pretend this came back from the model; it repeats placeholders (with their random tag), never real values.
ph = {e.label: e.replacement for e in result.entities}  # e.g. {"PHONE": "<PHONE_1·k3f9>", ...}
reply = (
    f"Thanks {ph['PERSON']}! We'll call {ph['PHONE']} and email {ph['EMAIL']}. The order for card "
    f"{ph['CREDIT_CARD']} (PAN {ph['PAN']}, Aadhaar {ph['AADHAAR']}) ships to {ph['ADDRESS']}."
)

print("full restore:   ", result.restore(reply))  # only values masked in this result
# Defaults: phone/Aadhaar/card/PAN keep the last 4, email keeps the first letter and the domain,
# names and addresses come back in full.
print("partial restore:", result.restore_partial(reply))

# Your own rules, per label: an int keeps that many last characters; "show", "hide" or any function.
print(
    "custom rules:   ",
    result.restore_partial(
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
note = redactllm.redact("Escalated by EMP-004211")
print("own label:      ", note.restore_partial(note.text, rules={"EMPLOYEE_ID": keep_first(3)}))

# Streaming: placeholders split across chunks are handled too.
render = redactllm.reveal.resolve()  # the default rules as a render function
stream = redactllm.StreamRestorer(result.vault, render=render)
streamed = f"We'll call {ph['PHONE']} at 5 pm, {ph['PERSON']}."
chunks = [streamed[:15], streamed[15:30], streamed[30:]]  # a placeholder split across chunks
print("streamed:       ", "".join(stream.feed(c) for c in chunks) + stream.flush())
