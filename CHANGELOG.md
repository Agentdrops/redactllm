# Changelog

## 0.1.1 (2026-12-04)

- No library changes. Releases now wait for manual approval before publishing to PyPI.

## 0.1.0 (2026-12-04)

First release.

- Rule-based detectors (no models): email, phone (India + international), credit card (Luhn),
  IBAN (mod-97), IPv4/IPv6, API keys, Aadhaar (Verhoeff), PAN, GSTIN (check character), IFSC,
  UPI ID, passport, voter ID. Indic-script digits are normalized before matching.
- Reversible placeholders; same value, same placeholder within a request or session.
- Cross-user isolation: integrations (`install()`, `wrap()`, `http_client()`, LangChain, LiteLLM,
  Google ADK) use a fresh vault for every request and restore only placeholders issued in that
  request, or in an explicit `session()` for stored conversations (`previous_response_id`).
  Placeholders carry a random per-vault tag (`<PHONE_1·k3f9>`) and untagged or foreign placeholders
  are never restored, so they can't be guessed or injected. `RedactResult.restore()` restores only
  the values of one `redact()` call. A warning is logged once for `previous_response_id` without a session.
- Policies per label: mask, fake, hash, drop, allow.
- `fake` policy: realistic, valid-format fake values (`Arjun Mehta`, a Luhn-valid card, a Verhoeff-valid
  Aadhaar...) instead of `<PHONE_1>` placeholders, restored like placeholders, including rewritten
  forms, first names alone and streams. `set_policy(fake=True/False)` or `configure(fake=...)` switches
  every fakeable label; `set_faker()` adds fakers for your own labels.
- Custom patterns, terms, allow-lists, custom `Detector` classes, and known values per request.
- HTTP-layer integration for `httpx` and `httpx2`: `install()`, `wrap()`, `http_client()`,
  `async_http_client()`, `unwrap()`, `uninstall()`; proxy transports are covered.
- Request rewriting for OpenAI Chat Completions, Responses, Completions, Embeddings, Anthropic
  Messages and Gemini `generateContent`, including tool calls and tool results.
- Response restore for JSON and server-sent-event streams, with placeholders split across chunks.
- Production safety: `mode` (redact / detect / off), `REDACTLLM_MODE` env override,
  `on_error` (block / passthrough), audit callbacks with counts only.
- Kill switch: `REDACTLLM_ENABLED=false`, in the environment or a `.env` file, turns redactllm
  off completely (nothing is patched, wrapped or redacted). `REDACTLLM_MODE` is also read from `.env`.
- `restore_partial()`: restore with part of each value hidden, per label (phone `***** *2345`, email
  `r***@example.com`; other labels in full). Rules can be changed per label (`redactllm.reveal`).
- `redactllm` command-line tool. Bad `--policy` values and unreadable files are reported as usage
  errors (exit code 2), not tracebacks.
- The `redactllm` logger has a `NullHandler`, as libraries should: your app decides where its
  messages go.
- LangChain: `redactllm.integrations.langchain.RedactionMiddleware` for `create_agent` (LangChain 1.0+).
  Masks every model call, restores replies, tool-call arguments and structured output, so tools get
  real values. Works with any LangChain chat model. Extra: `redactllm[langchain]`.
- LiteLLM: `redactllm.integrations.litellm.completion` / `acompletion` for the SDK (any provider,
  streaming included), and `RedactLLMGuardrail` for the LiteLLM Proxy (`/chat/completions`, streamed
  or not, per-request vaults). Extra: `redactllm[litellm]`.
- Google ADK: `redactllm.integrations.google_adk.RedactionPlugin` for `App` / `Runner` (google-adk 1.14+).
  Masks every model call (contents, system instruction, function calls and responses), restores
  replies and function-call arguments so tools get real values, streamed or not, with a fresh vault
  per model call. Extra: `redactllm[google-adk]`.
