from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Available Gemini models:")
print("=" * 60)

models = client.models.list()
for model in models:
    print(f"Model: {model.name}")
    print(f"  Display name: {model.display_name}")
    print("-" * 60)