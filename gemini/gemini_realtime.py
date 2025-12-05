from google import genai
from google.genai.live import AsyncSession
from google.genai.types import Blob
import os
from dotenv import load_dotenv
from typing import Optional
import asyncio

load_dotenv()

DEFAULT_MODEL = "gemini-2.5-flash-live-preview"

class GeminiRealtime:
    model: str
    client: None

    def __init__(
        self,
         model: str = DEFAULT_MODEL
        ):

        self.model = model
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.session: Optional[AsyncSession] = None
        self._session_context = None
        self.response_queue = asyncio.Queue()
        self.config = {
            "generation_config": {
                "response_modalities": ["TEXT"],  # Force text-only responses
                "temperature": 0.7,
            },
            "system_instruction": """You are controlling a car by watching video and deciding actions.
            AVAILABLE ACTIONS:
                - go_straight: Move forward
                - stop: Stop all movement
                - turn_left: Turn left
                - turn_right: Turn right

            TASKS:
                - Watch the video continuously. 
                - When asked "What action should I take?", analyze the current frame and respond with JSON only.
                Example JSON response:
                {
                "action": "go_straight",
                "reasoning": "Road is clear ahead, continue forward"
                }
                - Use the previous actions history to inform your decision:
                    - Maintain action consistency: If you've been stopped for multiple frames, continue stopping until the reason (e.g., red light, obstacle) is resolved
                    - Avoid erratic behavior: Don't alternate between actions without clear justification based on environmental changes
                    - Recognize patterns: If conditions haven't changed, maintain the current action
                    - Justify changes: When switching actions, explicitly explain what changed in the scene that warrants the new action
            Choose the safest and most appropriate action based on what you see.
            Respond ONLY with JSON, no markdown, no extra text.
            """
        }

    async def connect(self):
        """
        Connect to Gemini Live API
        """
        self._session_context = self.client.aio.live.connect(
            model=self.model,
            config=self.config
        )
        self.session = await self._session_context.__aenter__()

    async def send_input(self, text: str):
        await self.session.send_realtime_input(text=text)

    async def listen_responses(self):
        """
        Listen for responses from Gemini Live API
        """
        try:
            while True:
                try:
                    current_response = ""
                    async for server_message in self.session.receive():
                        # Check if this is a model response
                        is_response = (
                            server_message
                            and server_message.server_content
                            and server_message.server_content.model_turn
                        )
                            
                        if is_response:
                            # Get the parts from the model turn
                            parts = server_message.server_content.model_turn.parts
                                
                            if parts:
                                for part in parts:
                                    # Check if part has text
                                    if hasattr(part, 'text') and part.text:
                                        # Check if it's a thought (internal reasoning) or actual output
                                        if hasattr(part, 'thought') and part.thought:
                                            print(f"💭 Gemini thinking: {part.text}")    
                                        else:
                                            # print(f"\n🤖 Gemini: {part.text}\n")
                                            current_response += part.text
                                        if current_response.strip().endswith('}'):
                                            await self.response_queue.put(current_response)
                                        
                                    # Handle inline data (images, audio, etc.)
                                    elif hasattr(part, 'inline_data') and part.inline_data:
                                        print("📷 Received media data from Gemini")
                            
                        # Handle turn complete
                        # is_turn_complete = (
                        #     server_message
                        #     and server_message.server_content
                        #     and server_message.server_content.turn_complete
                        # )
                        # if is_turn_complete:
                        #     print("Turn complete - ready for next message")
                        
                except StopAsyncIteration:
                    print("Receive stream ended, restarting...")
                    await asyncio.sleep(0.1)
                        
        except asyncio.CancelledError:
            print("Response listener cancelled")
            raise
        except Exception as e:
            print(f"Error in response listener: {e}")
            import traceback
            traceback.print_exc()

    async def close(self):
        if self._session_context:
            await self._session_context.__aexit__(None, None, None)
        elif self.session:
            await self.session.close()

def get_session_context():
    """Returns the session context manager for Gemini live API."""
    config = {
        "generation_config": {
            "response_modalities": ["TEXT"],  # Force text-only responses
            "temperature": 0.7,
        },
        "system_instruction": "You are a visual assistant analyzing driving scenes."
    }
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return client.aio.live.connect(
        model="gemini-2.5-flash-live-preview",
        config=config
    )