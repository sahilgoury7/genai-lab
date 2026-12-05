import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# 1. API key load karke Gemini model setup karo
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)


# 2. Tool define karo aur LLM ke saath bind karo (Step 4)
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers a and b and return the product."""
    return a * b


llm_with_tools = llm.bind_tools([multiply])


# 3. Graph State: add_messages purani chat ko yaad rakhne ke liye list mein jodta hai (Step 3)
class State(TypedDict):
    messages: Annotated[list, add_messages]


# 4. Agent Node: user ke messages LLM ko bhejta hai
def agent_node(state: State):
    reply = llm_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


# 5. Graph banao: START -> agent -> (tools agar zaroorat ho -> agent) -> END (Steps 1, 2, 4B)
builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([multiply]))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

# 6. MemorySaver lagao taaki poori chat yaad rahe (Step 5)
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# 7. Interactive Chat Loop: user question pooche aur agent reply de
config = {"configurable": {"thread_id": "user-chat-1"}}
print("Agent ready! Sawal poochein (band karne ke liye 'exit' likhein).\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Bye!")
        break

    try:
        result = graph.invoke({"messages": [("user", user_input)]}, config)
        print("Agent:", result["messages"][-1].text, "\n")
    except Exception as e:
        print("Error:", e, "\n")
