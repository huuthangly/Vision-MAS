import asyncio
import json
from typing import List, Dict, Optional
from dataclasses import dataclass
from VisionAgent.memory import Memory

@dataclass
class Task:
    id: int
    action: str
    description: str
    completion_criteria: str


class Agent:
    def __init__(self, gemini, memory_enabled: bool = False):
        self.gemini = gemini
        self.running = False
        self.memory_enabled = memory_enabled

        if self.memory_enabled:
            self.memory = Memory()

        self.actions = {
            'go_straight': self.action_go_straight,
            'stop': self.action_stop,
            'turn_left': self.action_turn_left,
            'turn_right': self.action_turn_right,
        }
    
    async def action_go_straight(self):
        print("Tool Calling: Going straight") #Should be replaced with actual code to go straight
        print()

    async def action_stop(self):
        print("Tool Calling: Stopping") #Should be replaced with actual code to stop
        print()

    async def action_turn_left(self):
        print("Tool Calling: Turning left") #Should be replaced with actual code to turn left
        print()

    async def action_turn_right(self):
        print("Tool Calling: Turning right") #Should be replaced with actual code to turn right
        print()

    async def start(self):
        self.running = True
        print("Agent started")

        while self.running:

            await asyncio.sleep(1)

            # Build the input prompt with memory context if enabled
            prompt = "What action should I take?"
            if self.memory_enabled:
                prompt += f"\n{self.memory.get_context()}"
            #print(f"Prompt: {prompt}")
            await self.gemini.send_input(prompt)
            respons       e = await self.gemini.response_queue.get()

            if not response:
                print("No response from Gemini")
                continue
            
            await self.parse_and  _execute(response)

    def stop(self):
        self.running = False
        print("Agent stopped")
    
    async def parse_and_execute(self, response: str):
        """Parse the response from Gemini and execute the action"""
        try:
            clean_json = response.strip()

            if '```json' in clean_json:
                clean_json = clean_json.split('```json')[1].split('```')[0].strip()
            elif '```' in clean_json:
                clean_json = clean_json.split('```')[1].split('```')[0].strip()

            start = clean_json.find('{')
            end = clean_json.rfind('}') + 1
            if start != -1 and end != 0:
                clean_json = clean_json[start:end]

            decision = json.loads(clean_json)

            action = decision.get('action')
            reasoning = decision.get('reasoning', 'No reasoning provided')

            print(f"ACTION: {action}")
            print(f"REASONING: {reasoning}")

            # Update memory if enabled
            if self.memory_enabled:
                self.memory.add(action, reasoning)

            if action in self.actions:
                await self.actions[action]()
            else:
                print(f"Unknown action: {action}")
        
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            print(f"Response: {response}")

        except Exception as e:
            print(f"Error: {e}")

      