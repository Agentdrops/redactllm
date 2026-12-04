"""Protect one Anthropic client explicitly with wrap().

pip install redactllm anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python examples/03_anthropic_wrap.py
"""

from anthropic import Anthropic

import redactllm

client = redactllm.wrap(Anthropic())

with client.messages.stream(
    model="claude-opus-5-5",
    max_tokens=200,
    messages=[{"role": "user", "content": "My email is ravi@example.com. Write a one-line signature with it."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
print()
