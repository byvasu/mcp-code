# Agent SDK Integrations

Every SDK integration inherits from `BaseSDKIntegration`, giving you:

- 1-line `from_config("mcp.json")` with `SubprocessSandbox()`, `PolicyGate.safe_default()`, `CacheMiddleware` (`cache=True`), and optional `extensions=[DuckDBExtension(), SparkExtension(...)]`
- Live MCP 2.3 typed Python class rendering (`render_api()`) with automatic prompt deduplication and auto-progressive BM25 search (`DEFAULT_INLINE_THRESHOLD = 30`)
- Host-side `trace` audit log, `cache` hit/miss telemetry, and `broker_env()`
- Works both with and without `with` (lazy persistent broker + `weakref.finalize` cleanup)

---

## LangGraph & LangChain `create_agent`

```python
from langchain.agents import create_agent
from mcp_code.adapters import MCPCodeLangGraph

mcp_lg = MCPCodeLangGraph.from_config("mcp.json")
agent = create_agent(
    model="openai:gpt-4o",
    tools=mcp_lg.tools(),
    system_prompt=mcp_lg.system_prompt("You are an engineering ops assistant."),
)
```

- **Automatic API deduplication:** Calling both `mcp_lg.tools()` and `mcp_lg.system_prompt(...)` in **either order** automatically embeds the rendered Python API block once (no duplicate tokens).
- **Auto-progressive BM25 tool search (`DEFAULT_INLINE_THRESHOLD = 30`):** When total connected tools exceed 30 (or when you pass `inline_api=False`), `MCPCodeLangGraph`, `MCPCodeADK`, and `MCPCodeCrewAI` automatically switch to progressive discovery exposing `search_mcp_tools(query, server=None, top_k=10)` (BM25 + `regex:`), `list_mcp_connectors`, paginated `inspect_mcp_connector`, and `run_mcp_code`. Override with `inline_threshold=None` to always inline.
- `return_command=False` *(default)*: uses `response_format="content_and_artifact"` so `ToolMessage.content` stays tiny while `ToolMessage.artifact` holds off-context files and the execution trace.
- `return_command=True` returns a LangGraph `Command`. On completed runs, it applies allowed state updates and routes `ctx.set_control("approval_required", ...)` to `approval_node`. Use `allowed_goto_nodes` to authorize other targets and `allowed_state_keys` to restrict state writes. The adapter reserves the `messages` key.
- Failed runs set `ToolMessage.status="error"`. In command mode, failed and partial runs return only the tool message by default. Use `mcp_lg.tools(return_command=True, retain_partial_state=True)` when the graph deliberately consumes staged state or routing from those runs.

---

## LangChain DeepAgents

Instead of duplicating DeepAgents' shell tool, `MCPCodeDeepAgent.wrap_backend(...)` wraps DeepAgents' **own** `SandboxBackendProtocol` (`LocalShellBackend`, Docker, Modal, E2B, Daytona):

```python
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from mcp_code.adapters import MCPCodeDeepAgent

mcp_da = MCPCodeDeepAgent.from_config("mcp.json")
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-5",
    backend=mcp_da.wrap_backend(
        LocalShellBackend(root_dir="./workspace", inherit_env=False, env=mcp_da.safe_shell_env())
    ),
    system_prompt=mcp_da.system_prompt("Triage Sprint 14 blockers."),
)
```

- `MCPCodeSandboxBackend` dynamically subclasses `deepagents.backends.protocol.SandboxBackendProtocol` (when `deepagents` is installed) and delegates all sync + async protocol methods (`ls`, `read`, `write`, `edit`, `delete`, `grep`, `glob`, `execute`, `upload_files`, `download_files`, `id`).
- DeepAgents uses its native `write_file` + `execute` tools; `from mcp_code import connect` inside the sandbox transparently calls your host MCP servers.
- Each wrapped shell command receives its own broker credentials. If a command times out with a write in flight, its MCP execution report includes the run ID. Matching writes stay on hold until the host reconciles them. See [recovering after a failed script](context-and-sandboxes.md#recovering-after-a-failed-script).
- `LocalShellBackend` executes commands on the host with the current user's filesystem and network permissions. A filtered environment limits which environment variables reach the shell.
- Reading `/mcp/API.py` returns a paginated `ReadResult` containing the live rendered Python classes on demand; reading `/mcp/search?q=<keywords>` searches large catalogs via BM25 without dumping all signatures into context.
- `safe_shell_env()`, `wrap_backend()`, and `system_prompt()` automatically propagate `RuntimeExtension` environment variables and prompt docs (e.g. `DuckDBExtension`, `SparkExtension`).
- **Windows `virtual_mode` normalization:** On Windows local shells, commands referencing virtual workspace paths like `python /script.py` are automatically rewritten to `python script.py` when `<root_dir>/script.py` exists, while CLI flags (`/c`, `/s`) and URLs remain untouched.
- If you use DeepAgents with a non-shell `StateBackend`, fall back to `mcp_da.tools()`.

---

## Google ADK

Plug directly into `LlmAgent`'s native `BaseCodeExecutor` **or** use ADK function tools:

=== "Native BaseCodeExecutor (Recommended)"

    ```python
    from google.adk.agents import LlmAgent
    from mcp_code.adapters import MCPCodeADK

    mcp_adk = MCPCodeADK.from_config("mcp.json")
    agent = LlmAgent(
        name="ops_agent",
        model="gemini-2.5-flash",
        instruction=mcp_adk.instruction("Triage Sprint 14 blockers."),
        code_executor=mcp_adk.code_executor(),
    )
    ```

=== "ADK Function Tools"

    ```python
    agent = LlmAgent(
        name="ops_agent",
        model="gemini-2.5-flash",
        tools=mcp_adk.tools(inline_api=True),
        instruction=mcp_adk.instruction("Triage Sprint 14 blockers."),
    )
    ```

ADK function tools return the execution envelope and apply staged state and control flags
on completed runs. A failed or partial run leaves staged state and `skip_summarization`
withheld by default, so the function result can reach the next model turn. The native
executor includes the structured recovery report in stderr for failed runs. ADK forwards
that output to the next model request.

Use `mcp_adk.tools(retain_partial_state=True)` or
`mcp_adk.code_executor(retain_partial_state=True)` for workflows that intentionally use
staged state from failed or partial runs. The native executor applies eligible state
updates to the invocation's session object. Use ADK function tools when your workflow
needs persisted ADK session deltas across invocations. Both modes can publish registered
artifacts through ADK.

---

## CrewAI

```python
from crewai import Agent, Crew, Process, Task
from mcp_code import DockerSandbox
from mcp_code.adapters import MCPCodeCrewAI

mcp_crew = MCPCodeCrewAI.from_config("mcp.json", sandbox=DockerSandbox())
analyst = Agent(
    role="Engineering Ops Analyst",
    goal="Correlate Jira tickets and GitHub PRs using Python.",
    backstory=mcp_crew.backstory("Senior Python automation engineer."),
    tools=mcp_crew.tools(inline_api=True),
)
```

---

## Building Your Own SDK Integration (~15 Lines)

Subclass `BaseSDKIntegration` to integrate PydanticAI, OpenAI Agents SDK, AutoGen, or any custom loop:

```python
from mcp_code.adapters import BaseSDKIntegration


class MCPCodePydanticAI(BaseSDKIntegration):
    def system_prompt(self, base: str = "") -> str:
        return self.build_prompt(base, "Write Python using these connected MCP classes:")

    def run_tool(self, code: str) -> str:
        return self.run(code).to_llm_text()
```

---

## Attaching Data & Compute Extensions to Any SDK Adapter

All four SDK adapters (`MCPCodeLangGraph`, `MCPCodeDeepAgent`, `MCPCodeADK`, `MCPCodeCrewAI`) and `BaseSDKIntegration` subclasses accept `extensions=[...]` directly (or load them from `mcp.json`'s `"extensions"` block):

```python
from mcp_code.adapters import MCPCodeLangGraph
from mcp_code.ext.duckdb import DuckDBExtension
from mcp_code.ext.spark import SparkExtension, SparkPolicyGate

mcp_lg = MCPCodeLangGraph.from_config(
    "mcp.json",
    extensions=[
        DuckDBExtension(memory_limit="1GB", auto_spill_bytes=65_536),
        SparkExtension.from_remote("127.0.0.1:15002", policy=SparkPolicyGate.safe_read_only()),
    ],
)
```
