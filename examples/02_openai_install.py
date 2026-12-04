"""Protect every OpenAI client with one line, including streaming.

pip install redactllm openai
export OPENAI_API_KEY=sk-...
python examples/02_openai_install.py
"""

import logging

import redactllm

logging.basicConfig(level=logging.INFO)  # shows "redactllm: redact request {'PHONE': 1, ...}" (counts only)
redactllm.install()

from openai import OpenAI  # noqa: E402

client = OpenAI()
user_text = "I'm Ravi, my number is 98450 12345. Repeat my number back to me."

reply = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": user_text}])
print(reply.choices[0].message.content)  # contains the real number; OpenAI only saw <PHONE_1>

stream = client.chat.completions.create(
    model="gpt-6-luna", stream=True, messages=[{"role": "user", "content": user_text}]
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
