"""LiteLLM with any provider: personal data is masked going out and restored coming back.

pip install "redactllm[litellm]"
export GEMINI_API_KEY=...
python examples/06_litellm.py

For the LiteLLM Proxy, add RedactLLMGuardrail to config.yaml instead (see the README).
"""

from redactllm.integrations import litellm as rl

messages = [{"role": "user", "content": "I'm Ravi, PAN AAPFU0939F. Repeat my PAN back to me in one sentence."}]

resp = rl.completion(model="gemini/gemini-3-pro", messages=messages)
print(resp.choices[0].message.content)

for chunk in rl.completion(model="gemini/gemini-3-pro", messages=messages, stream=True):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
