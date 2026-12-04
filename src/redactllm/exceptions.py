"""Exceptions raised by redactllm."""


class RedactLLMError(Exception):
    """Base class for redactllm errors."""


class ConfigError(RedactLLMError, ValueError):
    """Invalid configuration (unknown policy action, bad label, bad regex...)."""


class RedactionError(RedactLLMError):
    """Redaction failed and ``on_error="block"`` stopped the request so nothing leaked.

    The original exception is available as ``__cause__``.
    """
