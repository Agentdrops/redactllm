# Contributing to redactllm

Thanks for helping keep personal data out of LLM APIs.

## Ground rules

- **No LLMs and no remote calls** for detection, ever. The core stays rule-based and dependency-free.
- **Use synthetic data only** in tests, issues and examples. Never paste real personal data.
- **Precision matters as much as recall.** A new detector needs validation (a checksum, structure
  check or context words) so ordinary numbers and words aren't over-redacted.
- **Only user text is rewritten.** Request handlers must never touch model names, roles, IDs,
  tool schemas or binary data, and unknown formats must pass through unchanged.

## Adding a detector

1. Add a `PatternDetector` in `src/redactllm/detectors.py` (and a validator in `validators.py` if
   the format has a checksum).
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
