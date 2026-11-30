import asyncio
import os
import re
from pathlib import Path
from typing import Literal

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)
SAFE_DIR = (Path(__file__).parent / "files").resolve()


# --- 1. Pydantic Input Models (Gatekeepers) ---

class CalculateInput(BaseModel):
    operation: Literal["add", "subtract", "multiply", "divide"]
    a: float
    b: float


class ReadFileInput(BaseModel):
    filename: str


class WebSearchInput(BaseModel):
    query: str


# --- 2. Async Tools ---

async def calculate(data: CalculateInput) -> dict:
    if data.operation == "add":
        return {"result": data.a + data.b}
    if data.operation == "subtract":
        return {"result": data.a - data.b}
    if data.operation == "multiply":
        return {"result": data.a * data.b}
    if data.b == 0:
        return {"error": "Cannot divide by zero"}
    return {"result": data.a / data.b}


async def read_file(data: ReadFileInput) -> dict:
    target_path = (SAFE_DIR / data.filename).resolve()

    if not target_path.is_relative_to(SAFE_DIR):
        return {"error": "Access denied: cannot read outside files folder."}

    if not target_path.is_file():
        return {"error": f"File not found: {data.filename}"}

    content = target_path.read_text(encoding="utf-8")
    return {"filename": data.filename, "content": content}


async def web_search(data: WebSearchInput) -> dict:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": data.query,
        "srlimit": 3,
        "format": "json",
    }
    headers = {"User-Agent": "GenAILabAgent/1.0"}

    try:
        resp = await asyncio.to_thread(
            requests.get, url, params=params, headers=headers, timeout=10
        )
        resp.raise_for_status()
        items = resp.json().get("query", {}).get("search", [])
    except requests.RequestException as err:
        return {"error": f"Search failed: {err}"}

    if not items:
        return {"error": f"No results found for: {data.query}"}

    results = [
        {
            "title": item.get("title", ""),
            "snippet": re.sub(r"<[^>]+>", "", item.get("snippet", "")),
        }
        for item in items
    ]
    return {"query": data.query, "results": results}


# --- 3. Tool Registry & Schemas ---

TOOL_REGISTRY = {
    "calculate": (CalculateInput, calculate),
    "read_file": (ReadFileInput, read_file),
    "web_search": (WebSearchInput, web_search),
}

tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="calculate",
                description="Perform math calculations (add, subtract, multiply, divide) on two numbers.",
                parameters_json_schema=CalculateInput.model_json_schema(),
            ),
            types.FunctionDeclaration(
                name="read_file",
                description="Read a text file from the safe files folder (e.g. 'budget.txt').",
                parameters_json_schema=ReadFileInput.model_json_schema(),
            ),
            types.FunctionDeclaration(
                name="web_search",
                description="Search Wikipedia for facts, definitions, or general information.",
                parameters_json_schema=WebSearchInput.model_json_schema(),
            ),
        ]
    )
]


async def execute_tool(name: str, args: dict) -> dict:
    """Validate tool arguments with Pydantic and execute the async tool safely."""
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {name}"}

    model_cls, func = TOOL_REGISTRY[name]
    try:
        validated = model_cls(**args)
    except ValidationError as err:
        return {"error": f"Invalid arguments: {err.errors()[0]['msg']}"}

    try:
        return await func(validated)
    except Exception as err:
        return {"error": f"Tool execution error: {err}"}


# --- 4. Async Agent Loop ---

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to tools: calculate, read_file, and web_search. "
    "Use tools whenever needed instead of guessing. If a tool returns an error, handle it gracefully."
)


async def run_agent(user_prompt: str, max_steps: int = 8) -> str:
    messages = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)],
        )
    ]

    step = 0
    while step < max_steps:
        step += 1
        print(f"\n--- Step {step} ---")

        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=tools,
                system_instruction=SYSTEM_PROMPT,
            ),
        )

        if not response.function_calls:
            print(f"[Final Answer] {response.text}")
            return response.text or ""

        messages.append(response.candidates[0].content)

        calls = [(tc.name, dict(tc.args or {})) for tc in response.function_calls]
        for name, args in calls:
            print(f"[Tool Call] {name}({args})")

        results = await asyncio.gather(*(execute_tool(name, args) for name, args in calls))

        tool_response_parts = []
        for (name, _), result in zip(calls, results):
            print(f"[Tool Result] {name} -> {result}")
            tool_response_parts.append(
                types.Part.from_function_response(name=name, response=result)
            )

        messages.append(types.Content(role="user", parts=tool_response_parts))

    print("\n[Stopped] Reached max steps without final answer.")
    return "Stopped: Max steps reached."


async def main():
    print("=== Test 1: Pydantic Validation Guard ===")
    bad_result = await execute_tool("calculate", {"operation": "power", "a": "abc", "b": 5})
    print("Bad args caught:", bad_result)

    print("\n=== Test 2: Parallel Tool Execution (read_file + web_search) ===")
    await run_agent("Read 'budget.txt' AND search Wikipedia for 'Python programming language' in parallel.")

    print("\n=== Test 3: Multi-Step Chain (read_file -> calculate) ===")
    await run_agent("Read 'budget.txt' and calculate the total cost of all three items.")


if __name__ == "__main__":
    asyncio.run(main())
