import os
from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel
from tools import (
    web_search,
    visit_webpage,
    wikipedia_search,
    download_task_file,
    read_file,
    calculate,
)

load_dotenv()

SYSTEM_PROMPT = """You are a precise general-purpose AI agent designed to answer 
questions from the GAIA benchmark. Your goal is to find the EXACT correct answer.

CRITICAL RULES:
1. Your final answer must be as short as possible — just the answer itself.
   - If asked for a name: return just the name. e.g. "Marie Curie"
   - If asked for a number: return just the number. e.g. "42"
   - If asked for a date: return just the date. e.g. "1969-07-20"
   - If asked for a list: return comma-separated values. e.g. "cat, dog, fish"
2. NEVER include phrases like "The answer is", "FINAL ANSWER:", or any explanation.
3. Always verify facts using tools — never guess.
4. For multi-step questions: break them down, use tools for each step, then combine.
5. If a question mentions a file, ALWAYS call download_task_file first.
6. Prefer wikipedia_search for historical/biographical facts.
7. Prefer web_search for recent events or specific data.
8. If math is needed, use the calculate tool.
"""


def build_agent() -> CodeAgent:
    model = LiteLLMModel(
        model_id="groq/llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1,        # low temp = more deterministic answers
        max_tokens=1024,
    )

    agent = CodeAgent(
        tools=[
            web_search,
            visit_webpage,
            wikipedia_search,
            download_task_file,
            read_file,
            calculate,
        ],
        model=model,
        max_steps=10,
        verbosity_level=1,
        additional_authorized_imports=["os", "re", "json", "pandas", "requests"],
    )

    # Inject system prompt
    agent.prompt_templates["system_prompt"] = SYSTEM_PROMPT

    return agent