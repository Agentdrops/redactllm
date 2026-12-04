"""A Google ADK agent whose model never sees the user's phone number, while the tool gets the real one.

pip install "redactllm[google-adk]"
export GOOGLE_API_KEY=...
python examples/07_google_adk.py
"""

import asyncio

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from redactllm.integrations.google_adk import RedactionPlugin


def send_sms(phone: str, text: str) -> dict:
    """Send an SMS to a phone number."""
    print(f"[tool] sending to {phone!r}")  # the real number, not <PHONE_1>
    return {"status": f"sent to {phone}"}


agent = Agent(
    name="support",
    model="gemini-3-pro",
    instruction="Help the user. Use send_sms to text people.",
    tools=[send_sms],
)
app = App(name="support", root_agent=agent, plugins=[RedactionPlugin()])


async def main() -> None:
    sessions = InMemorySessionService()
    runner = Runner(app=app, session_service=sessions)
    session = await sessions.create_session(app_name="support", user_id="u1")
    message = types.UserContent(parts=[types.Part(text="Text 98450 12345 that the order has shipped, then confirm.")])
    async for event in runner.run_async(user_id="u1", session_id=session.id, new_message=message):
        if event.is_final_response() and event.content and event.content.parts:
            print(event.content.parts[0].text)


asyncio.run(main())
