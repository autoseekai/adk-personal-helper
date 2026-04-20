import asyncio
import uuid

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai.types import Content, Part

from agent import agent
from sqlite_memory import SqliteMemoryService

load_dotenv()

APP_NAME = "note_demo"
USER_ID  = "user_001"
DB_URL   = "sqlite+aiosqlite:///./agent_data.db"

session_service = DatabaseSessionService(db_url=DB_URL)
memory_service  = SqliteMemoryService(db_path="./memory.db")

runner = Runner(
    agent=agent,
    app_name=APP_NAME,
    session_service=session_service,
    memory_service=memory_service,
)



async def get_or_create_session() -> str:
    """Resume the most recent session or create a fresh one."""
    resp = await session_service.list_sessions(app_name=APP_NAME, user_id=USER_ID)
    sessions = resp.sessions or []
    if sessions:
        sid = sessions[0].id
        print(f"✅ Resumed session: {sid}")
    else:
        sid = str(uuid.uuid4())
        await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=sid
        )
        print(f"🆕 New session: {sid}")
    return sid


async def chat(session_id: str, text: str) -> None:
    msg = Content(parts=[Part(text=text)], role="user")
    print("Agent: ", end="", flush=True)
    streamed = False
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=msg
    ):
        # Print streaming chunks as they arrive.
        if event.partial and event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(part.text, end="", flush=True)
                    streamed = True
        # Fallback for models that don't stream (print the final response once).
        elif event.is_final_response() and not streamed:
            if event.content and event.content.parts:
                print(event.content.parts[0].text, end="")
    print()  # newline after response


async def main() -> None:
    session_id = await get_or_create_session()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = "exit"

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Bye!")
            break

        await chat(session_id, user_input)


asyncio.run(main())
