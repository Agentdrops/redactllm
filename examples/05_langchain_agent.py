"""A LangChain agent whose model never sees the user's phone number, while the tool gets the real one.

pip install "redactllm[langchain]" langchain-anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python examples/05_langchain_agent.py
"""

from langchain.agents import create_agent
from langchain_core.tools import tool

from redactllm.integrations.langchain import RedactionMiddleware


@tool
def send_sms(phone: str, text: str) -> str:
    """Send an SMS to a phone number."""
    print(f"[tool] sending to {phone!r}")  # the real number, not <PHONE_1>
    return f"Sent to {phone}"


agent = create_agent(
    model="anthropic:claude-sonnet-5-5",
    tools=[send_sms],
    middleware=[RedactionMiddleware()],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Text 98450 12345 that the order has shipped, then confirm."}]}
)
print(result["messages"][-1].content)
