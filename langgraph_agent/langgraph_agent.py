"""
LangGraph tool-calling agent (single file)
Tools: calculator, read_file, web_search
Features: conversation memory (MemorySaver), safe calculator, CLI chat loop

Run (inside .venv):
    python langgraph_agent/langgraph_agent.py

Env (.env file):
    GEMINI_API_KEY=...
"""

import ast
import operator as op
import os
import re
import uuid

import requests
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

MODEL = os.getenv("AGENT_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file!")
MAX_FILE_CHARS = 8000  # truncate big files so we don't blow the context window

SYSTEM_PROMPT = (
    "You are a helpful assistant with three tools: calculator, read_file and web_search. "
    "Use calculator for any math, read_file when the user gives a file path, and web_search "
    "for current or unknown facts. If a tool returns an error, explain it simply. "
    "Reply in the same language the user writes in."
)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression like '25 * 48' or '(2 + 3) ** 2 / 5'.
    Supports + - * / // % ** and parentheses."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Calculator error: {e}"


@tool
def read_file(path: str) -> str:
    """Read a local text file and return its content. Input is the file path."""
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
        if len(content) > MAX_FILE_CHARS:
            content = content[:MAX_FILE_CHARS] + "\n...[truncated]"
        return content
    except Exception as e:
        return f"File read error: {e}"


@tool
def web_search(query: str) -> str:
    """Search Wikipedia for current facts or definitions. Returns top results with title and snippet."""
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": 3,
        "format": "json",
    }
    headers = {"User-Agent": "GenAILabAgent/1.0"}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        items = resp.json().get("query", {}).get("search", [])
        if not items:
            return "No results found."
        results = []
        for item in items:
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            results.append(f"{item.get('title', '')}\n{snippet}")
        return "\n\n".join(results)
    except Exception as e:
        return f"Search error: {e}"


tools = [calculator, read_file, web_search]

# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=GEMINI_API_KEY).bind_tools(tools)


def agent_node(state: MessagesState):
    """Call the LLM with the system prompt + conversation so far."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    return {"messages": [llm.invoke(messages)]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", else -> END
builder.add_edge("tools", "agent")  # after tools, go back to the LLM

graph = builder.compile(checkpointer=MemorySaver())

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def chat():
    thread_id = str(uuid.uuid4())  # one thread = one remembered conversation
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}

    print(f"Agent ready (model: {MODEL}). Type 'exit' to quit, 'new' for a fresh conversation.\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "new":
            config["configurable"]["thread_id"] = str(uuid.uuid4())
            print("Started a new conversation.\n")
            continue

        try:
            # stream so you can see each tool call as it happens
            for step in graph.stream(
                {"messages": [("user", user_input)]}, config, stream_mode="updates"
            ):
                for node, update in step.items():
                    msg = update["messages"][-1]
                    if node == "agent" and getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            print(f"  [tool call] {tc['name']}({tc['args']})")
                    elif node == "tools":
                        preview = str(msg.content)[:150].replace("\n", " ")
                        print(f"  [tool result] {preview}")
                    elif node == "agent":
                        content = msg.content
                        if isinstance(content, list):
                            content = "".join(
                                part.get("text", "") if isinstance(part, dict) else str(part)
                                for part in content
                            )
                        print(f"\nAgent: {content}\n")
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    chat()
