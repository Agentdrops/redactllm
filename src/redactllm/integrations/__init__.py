"""Framework integrations. Each one is imported on its own and needs its framework installed:

- :mod:`redactllm.integrations.langchain`: ``RedactionMiddleware`` for LangChain agents
  (``pip install "redactllm[langchain]"``).
- :mod:`redactllm.integrations.litellm`: ``completion``/``acompletion`` for the LiteLLM SDK and
  ``RedactLLMGuardrail`` for the LiteLLM Proxy (``pip install "redactllm[litellm]"``).
- :mod:`redactllm.integrations.google_adk`: ``RedactionPlugin`` for Google ADK apps and runners
  (``pip install "redactllm[google-adk]"``).

They mask and restore at the framework level, so they also cover providers that don't go
through the OpenAI or Anthropic SDKs (Gemini, Bedrock, Ollama, Mistral...).
"""
