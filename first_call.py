"""One small call to check that the key, the model and structured output work."""
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel

# override=True: always use the key in .env, never another key set on this computer.
load_dotenv(override=True)


class TestAnswer(BaseModel):
    occasion: str
    colours_to_avoid: list[str]


key = os.getenv("LLM_API_KEY", "").strip()
if not key:
    sys.exit("No key yet. Open .env and paste your key after LLM_API_KEY=")

client = OpenAI(api_key=key, base_url=os.environ["LLM_BASE_URL"], timeout=30)

try:
    reply = client.chat.completions.parse(
        model=os.environ["LLM_MODEL"],
        messages=[
            {"role": "system", "content": "Read the outfit request and fill in the fields."},
            {"role": "user", "content": "Summer wedding, no black, I like light colours"},
        ],
        response_format=TestAnswer,
    )
except OpenAIError as error:
    sys.exit(f"The call failed: {error}")

print("It works:", reply.choices[0].message.parsed)
print("Tokens used:", reply.usage.total_tokens)
