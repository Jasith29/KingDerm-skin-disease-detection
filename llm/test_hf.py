import sys
from pathlib import Path

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import InferenceClient
from backend.config import settings


client = InferenceClient(
    provider="together",
    api_key=settings.HUGGINGFACE_API_KEY
)


response = client.chat_completion(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {
            "role": "user",
            "content": "Explain acne in simple words"
        }
    ],
    max_tokens=100
)


print(response.choices[0].message.content)