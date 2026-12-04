"""Redact and restore plain text. No API key needed.

pip install redactllm
python examples/01_redact_text.py
"""

import redactllm

text = (
    "Hi, I'm Ravi. Aadhaar 2345 6789 0124, PAN AAPFU0939F. "
    "Call +91 98450 12345 or pay ravi@okhdfcbank. Card 4111 1111 1111 1111."
)

result = redactllm.redact(text)
print(result.text)
print(result.counts)

# Pretend the model answered with the placeholders it was given (each has a random tag, <PHONE_1·k3f9>).
ph = {e.label: e.replacement for e in result.entities}
reply = f"Thanks! We'll call {ph['PHONE']} and send the receipt for {ph['CREDIT_CARD']}."
print(result.restore(reply))  # only values masked in `result` come back
