import os

from dotenv import load_dotenv
from crewai import LLM

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env")

if not model:
    raise RuntimeError("MODEL is missing from .env")

llm = LLM(
    model=model,
    provider="openai",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    temperature=0.2,
    reasoning_effort="low",
    max_completion_tokens=2048,
)

response = llm.call(
    "Reply with exactly: JobOrama Groq connection works."
)

print(response)