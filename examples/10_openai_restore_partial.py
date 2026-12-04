"""A support-desk flow: the model never sees real values, and the agent's screen shows only the
last digits. Needs OPENAI_API_KEY.

pip install redactllm openai
python examples/10_openai_restore_partial.py
"""

from openai import OpenAI

import redactllm

client = OpenAI()  # a plain client: here we redact and restore by hand

ticket = (
    "Customer Ravi Kumar (+91 98450 12345, ravi@example.com) says card 4111 1111 1111 1111 was charged "
    "twice. Ship the refund letter to Flat 302, Sai Residency, Pune 411001."
)

# Names and addresses have no fixed format: pass the ones your app knows (from the ticket's record).
known = {"PERSON": ["Ravi Kumar"], "ADDRESS": ["Flat 302, Sai Residency, Pune 411001"]}

with redactllm.session(), redactllm.context(known=known):  # this ticket gets its own placeholder numbering
    masked = redactllm.redact(ticket).text
    resp = client.chat.completions.create(
        model="gpt-6-luna",
        messages=[
            {"role": "system", "content": "Write a two-line note for the agent. Keep <...> placeholders as-is."},
            {"role": "user", "content": masked},
        ],
    )
    answer = resp.choices[0].message.content

    print("model saw:    ", masked)
    print("agent screen: ", redactllm.restore_partial(answer))  # card **** **** **** 1111
    print("letter (full):", redactllm.restore(answer))  # the real values, for the outgoing letter
