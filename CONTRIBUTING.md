# Contributing to redactllm

Thanks for helping keep personal data out of LLM APIs.

## Ground rules

- **No LLMs and no remote calls** for detection, ever. The core stays rule-based and dependency-free.
- **Use synthetic data only** in tests, issues and examples. Never paste real personal data.
- **Precision matters as much as recall.** A new detector needs validation (a checksum, structure
  check or context words) so ordinary numbers and words aren't over-redacted.
- **Only user text is rewritten.** Request handlers must never touch model names, roles, IDs,
  tool schemas or binary data, and unknown formats must pass through unchanged.

## Code layout

```
src/redactllm/
  __init__.py      public API (redact, restore, install, wrap, configure...)
  cli.py  exceptions.py  reveal.py
  core/            redactor.py (Redactor, sessions, known values), config.py (global config,
                   kill switch, audit hooks, default redactor), vault.py, envfile.py, normalize.py
  detection/       base.py (Span, Detector, PatternDetector, LiteralDetector), builtin.py (default
                   rule set), validators.py, names.py, addresses.py, wordlists.py
  http/            transport.py (httpx patching), payloads.py (request formats), sse.py (streams)
  integrations/    LangChain, LiteLLM, Google ADK adapters
```

Dependencies point one way: `detection` → `core.normalize`; `core` → `detection`; `http` and
`integrations` → `core`. Keep new modules inside that order to avoid import cycles.

## Adding a detector

1. Add a `PatternDetector` in `src/redactllm/detection/builtin.py` (and a validator in
   `detection/validators.py` if the format has a checksum).
2. Add positive **and** negative cases in `tests/test_detectors.py`, including look-alikes that must
   *not* match.
3. Add it to the table in the README.

## Development

```bash
git clone https://github.com/Agentdrops/redactllm
cd redactllm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

Tests never call real APIs: they use mock transports with the real OpenAI and Anthropic SDKs.
