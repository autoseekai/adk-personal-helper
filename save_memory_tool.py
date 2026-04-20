from typing import Any
from pydantic import BaseModel

from google.adk.tools import ToolContext, FunctionTool
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

class SaveMemoryResponse(BaseModel):
    success: bool
    message: str

async def save_memory(
    memory_text: str, tool_context: ToolContext
) -> SaveMemoryResponse:
    """Saves a specific memory or information into the long-term memory for later recall.

    Args:
        memory_text: The specific text, note, or information to save.
    """
    try:
        # We manually construct a memory entry with the given text
        content = types.Content(
            role="user",
            parts=[types.Part(text=f"Note/Memory: {memory_text}")]
        )
        
        entry = MemoryEntry(content=content, author="user")
        
        # We use the ToolContext's add_memory which forwards to the configured memory_service
        # and implicitly uses the current app_name and user_id.
        await tool_context.add_memory(memories=[entry])
        return SaveMemoryResponse(success=True, message="Memory saved successfully.")
    except Exception as e:
        return SaveMemoryResponse(success=False, message=f"Failed to save memory: {e}")

save_memory_tool = FunctionTool(save_memory)
