"""Realistic fake values instead of <PHONE_1>-style tags, still restored in the answer. No API key needed.

python examples/12_fake_values.py
"""

import redactllm

redactllm.set_policy(fake=True)  # set_policy(fake=False) goes back to placeholders

text = (
    "I'm Ravi Kumar, call +91 98450 12345 or mail ravi@example.com. "
    "Aadhaar 2345 6789 0124, PAN AAPFU0939F, card 4111 1111 1111 1111."
)

with redactllm.context(known={"PERSON": ["Ravi Kumar"]}):  # names your app knows
    result = redactllm.redact(text)

print("your app:  ", text)
print("to the API:", result.text)  # natural text, no <TAGS>
for e in result.entities:
    print(f"   {e.label:<12} {e.text!r:>26} -> {e.replacement!r}")

# Pretend this came back from the model. It uses the fakes, and rewrites some of them.
fake = {e.label: e.replacement for e in result.entities}
first_name = fake["PERSON"].split()[0]
phone_digits = "".join(c for c in fake["PHONE"] if c.isdigit())[-10:]
reply = f"Thanks {first_name}! I'll call {phone_digits} and email {fake['EMAIL']} about card {fake['CREDIT_CARD']}."

print()
print("model said:", reply)
print("restored:  ", redactllm.restore(reply))  # first name alone and reformatted number come back too
print("partial:   ", redactllm.restore_partial(reply))

# Your own labels keep placeholders unless you give them a faker:
redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
print()
print(redactllm.redact("Escalated by EMP-004211").text)
redactllm.set_faker("EMPLOYEE_ID", lambda value, rng: f"EMP-{rng.randint(0, 999999):06d}")
print(redactllm.redact("Escalated by EMP-073311").text)
