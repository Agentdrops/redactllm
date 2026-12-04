# Changelog

## 0.1.0 (unreleased)

First release.

- Rule-based detectors (no models): email, phone (India + international), credit card (Luhn),
  IBAN (mod-97), IPv4/IPv6, API keys, Aadhaar (Verhoeff), PAN, GSTIN (check character), IFSC,
  UPI ID, passport, voter ID. Indic-script digits are normalized before matching.
- Reversible placeholders with a per-process vault; same value, same placeholder.
- Policies per label: mask, hash, drop, allow.
- Custom patterns, terms, allow-lists, custom `Detector` classes, and known values per request.
- HTTP-layer integration for `httpx` and `httpx2`: `install()`, `wrap()`, `http_client()`,
  `async_http_client()`, `unwrap()`, `uninstall()`; proxy transports are covered.
- Request rewriting for OpenAI Chat Completions, Responses, Completions, Embeddings, Anthropic
  Messages and Gemini `generateContent`, including tool calls and tool results.
- Response restore for JSON and server-sent-event streams, with placeholders split across chunks.
- Production safety: `mode` (redact / detect / off), `REDACTLLM_MODE` env override,
  `on_error` (block / passthrough), audit callbacks with counts only.
- `redactllm` command-line tool.
