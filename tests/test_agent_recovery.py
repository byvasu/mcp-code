"""Cross the real adapter and broker boundaries when checking retry semantics."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mcp_code import InProcessSandbox, MCPRegistry, PolicyGate, ScriptRunner, SubprocessSandbox
from mcp_code._env import ENV_RUN_ID
from mcp_code.adapters import MCPCodeADK, MCPCodeDeepAgent, MCPCodeLangGraph
from mcp_code.backend.bridge import ENV_BRIDGE_TOKEN
from mcp_code.types import CallRequest, ToolResult, ToolSpec

READ = "atlassian.add_numbers(a=1, b=2).unwrap()"
WRITE = "atlassian.delete_jira_ticket(issue_key='ENG-2').unwrap()"


def test_discovery_and_collect_mode(registry: MCPRegistry, tmp_path: Path) -> None:
    pytest.importorskip("langchain_core")
    gate = PolicyGate(max_calls=2, deny=["atlassian.delete_*"], on_violation="fail")
    with MCPCodeLangGraph(registry, scratch_dir=tmp_path, policy=gate) as sdk:
        tool = sdk.tools()[0]
        assert "atlassian.delete_*" in tool.description
        assert "calls=2" in sdk.system_prompt()
        assert "atlassian.delete_*" in sdk.search_tools("delete")
        assert gate.calls == 0
        code = "atlassian.delete_jira_ticket(issue_key='ENG-2')\n" + READ
        payload = json.loads(tool.invoke({"code": code}))
        assert payload["ok"]
        assert payload["result"] == 3
        summary = payload["execution"]
        assert summary["outcome"] == "partial"
        assert [s["status"] for s in summary["steps"]] == ["blocked", "completed"]
        assert summary["budget"]["remaining_calls"] == 1
        assert "ENG-2" not in json.dumps(summary)


def test_strict_and_budget(registry: MCPRegistry, tmp_path: Path) -> None:
    with ScriptRunner(
        registry,
        scratch_dir=tmp_path,
        strict=True,
        policy=PolicyGate(max_calls=1, on_violation="fail"),
    ) as runner:
        env = runner.run(READ + "\n" + READ.removesuffix(".unwrap()"))
        assert not env.ok
        assert env.execution["script_ok"]
        assert env.execution["budget"]["remaining_calls"] == 0
        assert not env.execution["retryable"]
        assert runner.run(READ).execution["steps"][0]["status"] == "blocked"


def test_failed_command_is_not_committed(registry: MCPRegistry, tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    with MCPCodeLangGraph(registry, scratch_dir=tmp_path) as sdk:
        code = "ctx.set_state('step', 3)\nctx.set_control('goto', node='next_step')\n1/0"
        call = {"type": "tool_call", "name": "run_mcp_code", "args": {"code": code}, "id": "one"}
        message = sdk.tools()[0].invoke(call)
        assert message.status == "error"
        assert not json.loads(message.content)["ok"]
        for retain in (False, True):
            command = sdk.tools(
                return_command=True, retain_partial_state=retain, allowed_goto_nodes=["next_step"]
            )[0].invoke(call)
            assert command.update["messages"][0].status == "error"
            assert ("step" in command.update) is retain
            assert (command.goto == "next_step") is retain


def test_policy_crash_is_distinct(registry: MCPRegistry, tmp_path: Path) -> None:
    class Broken(PolicyGate):
        def check(self, request: CallRequest) -> str | None:
            raise RuntimeError("offline")

    with ScriptRunner(
        registry, scratch_dir=tmp_path, sandbox=SubprocessSandbox(), policy=Broken()
    ) as runner:
        result = runner.run(WRITE)
        assert not result.ok
        assert result.execution["steps"][0]["reason"] == "policy_error"
        assert not result.execution["retryable"]


@pytest.mark.parametrize("partial", [False, True], ids=["failure", "partial"])
async def test_adk_recovery_feedback_and_state(
    registry: MCPRegistry, tmp_path: Path, partial: bool
) -> None:
    gate = PolicyGate(deny=["atlassian.delete_*"], on_violation="fail")
    with MCPCodeADK(registry, sandbox=InProcessSandbox(), scratch_dir=tmp_path, policy=gate) as sdk:
        setup = "ctx.set_state('stage', 'started')\nctx.set_control('skip_summarization')\n"
        code = setup + (
            WRITE.removesuffix(".unwrap()") if partial else "raise ValueError('fixture')"
        )
        for retain in (False, True):
            invocation = SimpleNamespace(session=SimpleNamespace(state={}))
            executor = sdk.code_executor(retain_partial_state=retain)
            native = executor.execute_code(invocation, SimpleNamespace(code=code))
            assert bool(invocation.session.state) is retain
            if partial:
                assert not native.stderr
                feedback = json.loads(native.stdout)
                assert feedback["execution"]["steps"][0]["reason"] == "policy_denied"
            else:
                assert "ValueError: fixture" in native.stderr
                feedback = json.loads(native.stderr.split("Execution report:\n")[1])
            assert feedback["execution"]["outcome"] == ("partial" if partial else "failed")

            tool_context = SimpleNamespace(
                state={}, actions=SimpleNamespace(skip_summarization=False)
            )
            function = sdk.tools(inline_api=True, retain_partial_state=retain)[0]
            result = await function(code=code, tool_context=tool_context)
            assert result["execution"]["outcome"] == feedback["execution"]["outcome"]
            assert bool(tool_context.state) is retain
            assert tool_context.actions.skip_summarization is retain

        successful = sdk.code_executor().execute_code(
            invocation, SimpleNamespace(code="print('fixture success')")
        )
        assert successful.stdout == "fixture success\n"
        assert not successful.stderr


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_native_deepagents_timeout_holds_completed_write(
    registry: MCPRegistry, tmp_path: Path, use_async: bool
) -> None:
    pytest.importorskip("deepagents")
    from deepagents.backends import LocalShellBackend

    with MCPCodeDeepAgent(registry, scratch_dir=tmp_path, policy=PolicyGate.unrestricted()) as sdk:
        inner = LocalShellBackend(root_dir=tmp_path, inherit_env=False, env=sdk.safe_shell_env())
        shell = sdk.wrap_backend(inner)
        script = tmp_path / "write.py"
        script.write_text(
            "import sys\nfrom mcp_code import connect\natlassian = connect('atlassian')\n"
            + WRITE
            + "\n"
            + "sys.exit(124)\n",
            encoding="utf-8",
        )
        command = f'"{sys.executable}" write.py'

        async def execute() -> Any:
            if use_async:
                return await shell.aexecute(command, timeout=30)
            return shell.execute(command, timeout=30)

        first = await execute()
        assert first.exit_code == 124, first.output
        summary = json.loads(first.output.split("MCP execution report:\n")[1])
        assert summary["steps"][0]["status"] == "completed"
        retry = await execute()
        assert retry.exit_code == 1, retry.output
        assert "reconciliation_required" in retry.output
        assert [record.ok for record in sdk.trace] == [True, False]
        assert sdk.trace[0].run_id == summary["run_id"]

        sdk.runner.broker.reconcile_writes(summary["run_id"])
        assert (await execute()).exit_code == 124
        assert [record.ok for record in sdk.trace] == [True, False, True]


async def test_native_deepagents_cancellation_while_waiting_for_local_env(
    registry: MCPRegistry, tmp_path: Path
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    attempts: list[tuple[str, str]] = []

    class Backend:
        def __init__(self) -> None:
            self.env = {"FIXTURE": "original"}

        async def aexecute(self, command: str) -> dict[str, Any]:
            credentials = self.env[ENV_RUN_ID], self.env[ENV_BRIDGE_TOKEN]
            attempts.append(credentials)
            entered.set()
            await release.wait()
            assert (self.env[ENV_RUN_ID], self.env[ENV_BRIDGE_TOKEN]) == credentials
            return {"exit_code": 0, "output": command}

    with MCPCodeDeepAgent(registry, scratch_dir=tmp_path) as sdk:
        backend = Backend()
        shell = sdk.wrap_backend(backend)
        first = asyncio.create_task(shell.aexecute("first"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            waiting = asyncio.create_task(shell.aexecute("cancelled"))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        finally:
            release.set()
            await first
        assert await shell.aexecute("next") == {"exit_code": 0, "output": "next"}
        assert len(attempts) == 2
        assert attempts[0][0] != attempts[1][0]
        assert attempts[0][1] != attempts[1][1]
        assert backend.env == {"FIXTURE": "original"}


@pytest.mark.parametrize("subprocess", [False, True], ids=["in-process", "subprocess"])
def test_timeout_holds_write_until_reconciliation(tmp_path: Path, subprocess: bool) -> None:
    started = threading.Event()
    finished = threading.Event()
    release = threading.Event()
    ledger: list[int] = []

    class Backend:
        name = "lab"

        async def list_tools(self) -> list[ToolSpec]:
            return [ToolSpec("lab", "record", read_only=False)]

        async def call_tool(self, name: str, arguments: Any) -> ToolResult[Any]:
            ledger.append(1)
            started.set()
            await asyncio.to_thread(release.wait, 10)
            finished.set()
            return ToolResult(server="lab", tool=name, ok=True, data=1)

        async def aclose(self) -> None:
            pass

    with MCPRegistry() as reg:
        reg.add_backend(Backend())
        sandbox = SubprocessSandbox() if subprocess else None
        with ScriptRunner(reg, scratch_dir=tmp_path, sandbox=sandbox) as runner:
            write = "lab.record().unwrap()"
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    runner.run, write + "\n" + write, timeout_seconds=4 if subprocess else 2
                )
                try:
                    assert started.wait(5)
                    overlapping = runner.run(write)
                    assert overlapping.execution["steps"][0]["reason"] == "reconciliation_required"
                    first = future.result(timeout=10)
                    assert first.execution["outcome"] == "timeout"
                    assert first.execution["steps"][0]["status"] == "pending"
                    run_id = first.execution["run_id"]
                    with pytest.raises(ValueError, match="outstanding"):
                        runner.broker.reconcile_writes(run_id)
                finally:
                    release.set()
            assert finished.wait(5)
            retry = runner.run(write)
            assert retry.execution["steps"][0]["reason"] == "reconciliation_required"
            assert ledger == [1]
            runner.broker.reconcile_writes(run_id)
            assert runner.run(write).ok
            assert ledger == [1, 1]
