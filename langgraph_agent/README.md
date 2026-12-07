# 🕸️ Autonomous Multi-Tool LangGraph Agent

[![GitHub](https://img.shields.io/badge/GitHub-genai--lab-181717?style=flat&logo=github&logoColor=white)](https://github.com/sahilgoury7/genai-lab)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sahil%20Goury-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sahil-goury-269107370/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2%2B-1C3C3C?style=flat)](#)
[![Gemini](https://img.shields.io/badge/Gemini-ChatGoogleGenerativeAI-4285F4?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Status-Completed%20%E2%9C%85-success)](#)

> A modular, stateful AI Agent built with **LangGraph** and **Google Gemini** (`ChatGoogleGenerativeAI`). Designed as a cyclic state graph with autonomous tool selection, AST-safe expression evaluation, local file reading, live Wikipedia search, in-memory thread persistence (`MemorySaver`), and real-time CLI streaming.

---

## 👨‍💻 Author & Connect

* **Developer:** [Sahil Goury](https://www.linkedin.com/in/sahil-goury-269107370/)
* **Repository:** [github.com/sahilgoury7/genai-lab](https://github.com/sahilgoury7/genai-lab)

---

## 📌 Project Overview & Key Highlights

* **Cyclic State-Graph Agent:** Replaces manual `while` loops with LangGraph's `StateGraph(MessagesState)`, `ToolNode`, and `tools_condition`.
* **3 Integrated `@tool` Functions:**
  * **`calculator`:** AST-based safe evaluator (`ast.parse(..., mode="eval")`) supporting `+`, `-`, `*`, `/`, `//`, `%`, `**`, and parentheses without exposing Python's `eval()`.
  * **`read_file`:** Reads UTF-8 local text files with an `8,000`-character truncation guard (`MAX_FILE_CHARS`) to protect the LLM context window.
  * **`web_search`:** Queries the Wikipedia API (`srlimit=3`, `timeout=10`) and strips HTML highlight tags from snippets.
* **Session Memory (`MemorySaver`):** Maintains multi-turn conversation history per `uuid4` `thread_id`, with instant reset via the `new` CLI command.
* **Real-Time Observability:** Streams intermediate `[tool call]`, `[tool result]`, and final `Agent:` outputs live using `graph.stream(..., stream_mode="updates")`.
* **Loop & Error Guardrails:** Enforces `recursion_limit: 15` to prevent infinite tool loops and wraps tool/API failures in graceful error handling.

---

## 🏗️ Graph Architecture & Execution Flow

```mermaid
flowchart TD
    A["CLI Input (thread_id + recursion_limit=15)"] --> B["START"]
    B --> C["agent_node: [SystemMessage] + state['messages'] -> Gemini"]
    C --> D{"tools_condition<br/>(tool_calls present?)"}
    D -- "Yes" --> E["tools: ToolNode([calculator, read_file, web_search])"]
    E --> F["ToolMessage appended to MessagesState"]
    F --> C
    D -- "No" --> G["END -> MemorySaver stores checkpoint"]
```

### How a Request Executes
1. **User Input:** The CLI reads a prompt and invokes `graph.stream(..., stream_mode="updates")`.
2. **Reasoning (`agent_node`):** Prepends `SYSTEM_PROMPT` to `MessagesState` and calls `llm.bind_tools(tools)`.
3. **Conditional Routing (`tools_condition`):** Routes to `"tools"` if Gemini emits `tool_calls`, or to `END` if a final response is ready.
4. **Tool Execution (`ToolNode`):** Runs the requested Python `@tool`, appends the `ToolMessage` to state, and loops back to `"agent"`.
5. **Checkpointing (`MemorySaver`):** Saves the updated conversation state in RAM under the active `thread_id`.

---

## 📁 Folder Structure & About These Files

```text
langgraph_agent/
├── langgraph_agent.py   # Full LangGraph agent + streaming CLI
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── README.md            # Project documentation
```

### 📄 File-by-File Breakdown

| File | Purpose | What's Inside |
| :--- | :--- | :--- |
| **`langgraph_agent.py`** | Main executable agent | Env config (`GEMINI_API_KEY`, `AGENT_MODEL`), 3 `@tool` functions (`calculator`, `read_file`, `web_search`), `StateGraph(MessagesState)` + `ToolNode` + `MemorySaver`, and `chat()` streaming CLI. |
| **`requirements.txt`** | Dependency manifest | Pins required packages (`langgraph`, `langchain-google-genai`, `langchain-core`, `python-dotenv`, `requests`). |
| **`.env.example`** | Safe secrets template | Shows required/optional environment variables (`GEMINI_API_KEY`, `AGENT_MODEL`) without exposing real API keys. |
| **`README.md`** | Project documentation | Architecture diagram, file overview, setup instructions, CLI commands, and sample usage. |

### 🔍 Inside `langgraph_agent.py`
* **Configuration & Guardrails:** Loads `.env`, validates `GEMINI_API_KEY`, sets `MODEL` (default `gemini-3.5-flash-lite`), `MAX_FILE_CHARS = 8000`, and `SYSTEM_PROMPT`.
* **Tools Layer:** Implements `_safe_eval` + `calculator`, UTF-8 `read_file`, and Wikipedia `web_search` wrapped with `@tool` and `try/except` error handling.
* **Graph Layer:** Wires `agent_node` and `ToolNode(tools)` using `START`, `tools_condition`, `"tools" -> "agent"`, and compiles with `MemorySaver()`.
* **CLI Layer (`chat()`):** Generates a `uuid4` `thread_id` (resettable via `new`), caps loops at `recursion_limit: 15`, and streams live `[tool call]`, `[tool result]`, and `Agent:` responses.

---

## ⚙️ Setup & Execution

### 1. Install Dependencies
From the repository root (`genai-lab`):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r langgraph_agent\requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root (or inside `langgraph_agent/`) using `.env.example`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: override default model (gemini-3.5-flash-lite)
AGENT_MODEL=gemini-3.5-flash-lite
```

### 3. Run the Agent
```powershell
python langgraph_agent\langgraph_agent.py
```

### CLI Commands
* Type any question (math, file path, general/Wikipedia lookup, or multi-step follow-up).
* `new` — Start a fresh conversation with a new `thread_id`.
* `exit` or `quit` — Exit the CLI.

---

## 💬 Example CLI Session

```text
Agent ready (model: gemini-3.5-flash-lite). Type 'exit' to quit, 'new' for a fresh conversation.

You: What is (25 + 15) * 3?
  [tool call] calculator({'expression': '(25 + 15) * 3'})
  [tool result] 120

Agent: (25 + 15) * 3 is 120.

You: Who created Python?
  [tool call] web_search({'query': 'Who created Python programming language'})
  [tool result] Python (programming language) ...

Agent: Python was created by Guido van Rossum.
```
