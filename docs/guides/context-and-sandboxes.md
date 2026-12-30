# Host Broker, Sandboxes & Context Management

## Zero-Secret Host Broker (`MCPHostBroker`)

When an AI agent executes Python in a subprocess, container, or isolate, **never place MCP API keys or `mcp.json` inside the sandbox**.

`MCPHostBroker` runs in the trusted host process and exposes an authenticated HTTP/1.1 keep-alive JSON API on `127.0.0.1`, a Docker gateway interface, or a Unix-domain socket (`AF_UNIX`). Managed subprocesses, containers, and wrapped DeepAgents commands authenticate with a bearer token tied to the current run ID. The broker revokes it at the end of the attempt. Trusted direct clients can use the broker's session token.

- `GET /v1/servers` — list connected server names
- `GET /v1/servers/{name}/tools` — live `ToolSpec` catalog
- `POST /v1/servers/{name}/call` — executes through the host's `Trace` + `PolicyGate` + `CacheMiddleware` + `SpillMiddleware` + official `mcp.Client` session (which attaches real OAuth/Bearer/stdio auth on the host)

Inside the sandbox, `BridgeBackend` (stdlib `http.client` persistent connection pool, zero extra dependencies) reads `MCP_CODE_BRIDGE_URL` and `MCP_CODE_BRIDGE_TOKEN` automatically via `from mcp_code import connect`.

See the [Authentication & Zero-Secret Security Guide](authentication.md) for OAuth 2.1, static Bearer headers, dynamic `httpx2.Auth`, stdio credential isolation, and multi-tenant sessions.

---

## Pluggable Sandboxes (`BaseSandbox`)

| Sandbox | Isolation | Best For |
| :--- | :--- | :--- |
| `SubprocessSandbox` *(default for SDK integrations)* | Separate OS process + `DEFAULT_ENV_ALLOWLIST` + attempt-scoped scratch dir + wall-clock timeout | Local dev, CI, single-tenant servers |
| `DockerSandbox` | Hardened container (`--cap-drop=ALL`, `--read-only`, `--pids-limit`, `--user 65534:65534`, mode-`0600` `--env-file`, `--network=none` over `AF_UNIX`, forced timeout cleanup) | Production multi-step scripts needing DuckDB, PySpark, pandas, or scratch files |

On Linux, the default Docker runner creates its broker socket inside a private host directory and mounts just the socket into the container as read-only. A POSIX access control list grants the container's numeric UID permission to connect, and the script uses its per-attempt broker credentials.
| `MontySandbox` *(`mcp-code[monty]`)* | Zero-FS, zero-network Rust Python isolate (`pydantic-monty`) + sub-millisecond startup + memory/recursion caps | High-security untrusted pure-Python orchestration without Docker |
| `InProcessSandbox` | Same process (`ContextVar` isolation + worker thread timeout) | Ultra-fast unit tests & trusted internal scripts |

```python
from mcp_code import DockerSandbox, MontySandbox
from mcp_code.adapters import MCPCodeLangGraph

# Hardened Docker container:
mcp_docker = MCPCodeLangGraph.from_config(
    "mcp.json",
    sandbox=DockerSandbox(image="python:3.12-slim", memory_limit="512m", pids_limit=128),
)

# Zero-FS, zero-network pure-Python Rust isolate:
mcp_monty = MCPCodeLangGraph.from_config(
    "mcp.json",
    sandbox=MontySandbox(max_memory=64 * 1024 * 1024, max_recursion_depth=500),
)
```

---

## Recovering after a failed script

The SDK integrations use `SubprocessSandbox` and `PolicyGate.safe_default()` by default.
A bare `ScriptRunner` uses trusted in-process execution and has no policy unless you
configure one. The SDK prompt shows the gate's permission rules and limits separately
from MCP tool annotations. A gate's counters span scripts until the host resets them.
Cache hits count as calls.

Check `execution.outcome`, `execution.steps` and `failed_calls` alongside `ok`.
In collect mode, a script that finishes after a tool error can still return `ok=true`.
`strict=True` marks runs with recorded tool failures unsuccessful. Use `.unwrap()`
on required steps to stop the running script when a tool fails. In LangGraph command
mode, set `retain_partial_state=True` when your recovery flow needs state updates and
routing from a partial or failed run.

A script timeout can leave a dispatched write running. The execution summary reports
the pending call and run ID. A matching non-idempotent write is held within the same
broker session, using the server, tool and mapped arguments to identify it. Earlier
writes that completed before a script timeout are also held. Read-only and explicitly
idempotent calls are exempt. After checking the remote outcome, a trusted host can
call `runner.broker.reconcile_writes(run_id)` to release the hold. Keep the same broker
across retries. A new broker starts a new recovery session, and operations with different
arguments require application-level idempotency or reconciliation.

The native Deep Agents wrapper applies the same hold when a command times out or is
terminated. Its error output includes the broker's execution report and run ID when
MCP calls were recorded. ADK native executor errors include the execution report in
stderr, which ADK forwards to the model. Both ADK entry points accept
`retain_partial_state=True` for recovery flows that need staged state and, for
function tools, control flags from failed or partial runs.

## Multi-Channel Context Control (`AgentContext` & `ExecutionEnvelope`)

Modern agent SDKs (LangGraph, DeepAgents, Google ADK) separate **small LLM-facing working memory** from **heavy off-context files**, **remote data handles**, and **cross-turn state**. `AgentContext` exposes all four channels directly inside the agent's script:

```python
from mcp_code import AgentContext, connect

ctx = AgentContext.current()
atlassian = connect("atlassian")

out = scratch_dir / "sprint14.json"
res = atlassian.save_to_file(out).search_jira_tickets(jql="sprint = 14")

# 1. Off-context local file artifact (auto-detected MIME type, size, schema & row_count)
ctx.register_artifact("sprint14", out, summary="Full Sprint 14 Jira payload")

# 2. Pass-by-reference remote DataHandle (URI scheme validated by active extensions)
ctx.register_handle(
    "jira_lake", "s3://analytics/jira/sprint14.parquet", kind="dataset", row_count=12500
)

# 3. Cross-turn state update & HITL control signal (LangGraph state / Google ADK session.state)
ctx.set_state("sprint14_count", len(res.unwrap()["issues"]))
ctx.set_control("approval_required", reason="Bulk transition affects >100 tickets")

# 4. Compact final result for the LLM prompt
ctx.return_result({"count": len(res.unwrap()["issues"]), "saved_to": str(out)})
```

---

## Host-Side Spilling & Automatic Context-Budget Guard

- **`SpillMiddleware` & `SpillStore`:** Intercepts oversized MCP tool responses on the **host** before they cross the HTTP bridge into sandbox RAM, writing them to `LocalJsonlSpillStore` (built-in), `ParquetSpillStore` (`DuckDBExtension`), or `RemoteStageSpillStore` (`SparkExtension`) and returning a compact Data Manifest (`{"spilled": True, "handle": ..., "sample_rows": [...]}`).
- **`ContextBudgetGuard`:** Runs after every script execution. If `llm_content`, `stdout`, or `stderr` exceeds `max_chars` (default `16_000`), it automatically writes the full payload to `scratch_dir` and hands the LLM a bounded head/tail preview + file path pointer.
