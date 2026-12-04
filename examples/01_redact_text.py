"""Redact and restore plain text. No API key needed.

pip install redactllm
python examples/01_redact_text.py
"""

import redactllm

text = (
    "Hi, I'm Ravi. Aadhaar 2345 6789 0124, PAN AAPFU0939F. "
    "Call +91 98450 12345 or pay ravi@okhdfcbank. Card 4111 1111 1111 1111. "
    "Deliver to Flat 302, Sai Residency, Koramangala, Bengaluru 560034."
)

result = redactllm.redact(text)
print(result.text)
print(result.counts)

reply = "Thanks! We'll call <PHONE_1> and send the receipt for <CREDIT_CARD_1>."
print(redactllm.restore(reply))
