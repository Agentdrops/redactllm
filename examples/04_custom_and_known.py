"""Your own ID formats, names your app already knows, policies and a dry run. No API key needed.

python examples/04_custom_and_known.py
"""

import redactllm

redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")
redactllm.add_terms("PROJECT", ["Project Falcon"])
redactllm.allow_terms(["support@acme.com"])
redactllm.set_policy({"API_KEY": "drop", "IP_ADDRESS": "allow"})

text = (
    "EMP-004211 (Meera Iyer) leaked sk-proj-abcdefghijklmnopqrstuv123 for Project Falcon "
    "from 203.0.113.9; cc support@acme.com"
)

# Names have no fixed format; if your app knows them (from the user record), pass them in:
with redactllm.context(known={"PERSON": ["Meera Iyer"]}):
    print(redactllm.redact(text).text)


# Audit hook: receives counts only, never the values.
@redactllm.on_redact
def audit(event):
    print("audit:", event["mode"], event["counts"])
