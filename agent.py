from google.adk.agents import LlmAgent
from google.adk.tools import load_memory
from save_memory_tool import save_memory_tool

agent = LlmAgent(
    name="note_agent",
    model="openai/gemini-3-flash",
    instruction="""
You are a helpful personal assistant with memory across conversations.

When the user refers to something discussed previously or asks you to recall
past information, use the load_memory tool with a relevant query to search
your memory. Always check memory before claiming you don't know something.

Engage naturally in conversation and help the user with notes, reminders,
and any other requests. 

When the user asks you to save, remember, or record something, use the `save_memory` tool.
""",
    tools=[load_memory, save_memory_tool],
)
