# Security policy

redactllm is a privacy tool, so a missed detection or a leak is a security issue.

## Reporting

Please **do not open a public issue** for:
- personal data that reaches the provider when it should have been masked,
- placeholders or vault contents leaking into logs, audit events or error messages,
- a way to make redactllm send a request unredacted while `on_error="block"`.

Report these privately through GitHub's "Report a vulnerability" button on the repository's
Security tab. Include a minimal example using **synthetic** data only, never real personal data.

## What redactllm guarantees

- No network calls of its own, no telemetry.
- The vault lives in process memory only; audit events and logs contain counts, never values.
- With `on_error="block"` (the default), a failure inside redactllm sends nothing to the provider.

## What it does not guarantee

Detection is rule-based. It covers the formats documented in the README, not every possible personal
detail (for example, names with no cue). Validate it on your own traffic with `mode="detect"` and
treat it as one layer of your privacy controls, not the only one.
