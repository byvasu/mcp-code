"""Run timeout and replay against a real Docker engine and a synthetic host tool."""

import asyncio
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from mcp_code import DockerSandbox, MCPRegistry, PolicyGate, ScriptRunner, ToolResult, ToolSpec
from mcp_code.backend.base import BaseBackend


class Ledger(BaseBackend):
    def __init__(self):
        super().__init__("lab")
        self.writes = []
        self.allow_completion = threading.Event()
        self.finished = threading.Event()

    async def list_tools(self):
        return [
            ToolSpec(self.name, "probe", read_only=True),
            ToolSpec(self.name, "record", read_only=False),
        ]

    async def call_tool(self, name, arguments):
        if name == "probe":
            return ToolResult(self.name, name, True, data="fixture-ready")
        self.writes.append("started")
        if not await asyncio.to_thread(self.allow_completion.wait, 45):
            raise TimeoutError("test failed to release fixture")
        self.writes.append("finished")
        self.finished.set()
        return ToolResult(self.name, name, True, data="recorded")


def containers():
    result = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=mcp-code-", "--format", "{{.ID}}"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return set(result.stdout.split())


def check(label, **options):
    ledger = Ledger()
    frozen = containers()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "scratch"
        with MCPRegistry().add_backend(ledger) as registry, ScriptRunner(
            registry,
            scratch_dir=scratch,
            sandbox=DockerSandbox(),
            policy=PolicyGate.safe_default(),
            **options,
        ) as runner:
            warm = runner.run("import os\nassert os.geteuid() == 65534\nprint(lab.probe().unwrap())")
            assert warm.ok, warm.stderr
            assert warm.stdout.strip() == "fixture-ready", warm.to_llm_dict()
            print(f"{label}: container authenticated and called the read-only tool", flush=True)

            result = runner.run("ctx.return_result(lab.probe().unwrap())")
            if result.ok and result.llm_content == "fixture-ready":
                print(f"{label}: structured result returned", flush=True)
            else:
                detail = result.stderr.strip().splitlines()
                print(f"{label}: structured result probe: {detail[-1] if detail else 'missing result'}", flush=True)

            code = "print(lab.record().unwrap())"
            try:
                timed = runner.run(code, timeout_seconds=8)
                assert timed.execution["outcome"] == "timeout", timed.to_llm_dict()
                assert timed.execution["steps"][0]["status"] == "pending", timed.to_llm_dict()
                assert timed.execution["uncertain_writes"] == 1, timed.to_llm_dict()
                assert timed.execution["retryable"] is False, timed.to_llm_dict()
                assert ledger.writes == ["started"], ledger.writes
                assert containers() == frozen, "timed-out container survived cleanup"
                print(f"{label}: timeout captured the pending write and removed the container", flush=True)

                repeat = runner.run(code)
                assert not repeat.ok, repeat.to_llm_dict()
                assert repeat.execution["steps"][0]["reason"] == "reconciliation_required", repeat.to_llm_dict()
                assert ledger.writes == ["started"], ledger.writes
            finally:
                ledger.allow_completion.set()
                if ledger.writes:
                    assert ledger.finished.wait(10), "fixture did not settle"

            repeat = runner.run(code)
            assert not repeat.ok, repeat.to_llm_dict()
            assert repeat.execution["steps"][0]["reason"] == "reconciliation_required", repeat.to_llm_dict()
            assert ledger.writes == ["started", "finished"], ledger.writes
            assert containers() == frozen, "a test container survived cleanup"
            print(f"{label}: retries blocked before and after completion, exactly one write", flush=True)


def main():
    if sys.argv[1:] == ["--baseline"]:
        with tempfile.TemporaryDirectory() as tmp, MCPRegistry().add_backend(Ledger()) as registry:
            with ScriptRunner(
                registry, sandbox=DockerSandbox(), scratch_dir=Path(tmp) / "scratch",
                broker_host="0.0.0.0",
            ) as runner:
                warm = runner.run("print(lab.probe().unwrap())")
                assert warm.ok and warm.stdout.strip() == "fixture-ready", warm.to_llm_dict()
                result = runner.run("ctx.return_result(lab.probe().unwrap())")
                assert not result.ok and "PermissionError:" in result.stderr, result.to_llm_dict()
                assert "/scratch/" in result.stderr and "/envelope.json" in result.stderr, result.stderr
                print("main-baseline: TCP read succeeded, structured result hit the same permission error", flush=True)
        return
    failed = []
    for label, options in (("linux-default-unix", {}), ("tcp-gateway", {"broker_host": "0.0.0.0"})):
        try:
            check(label, **options)
        except Exception as error:
            failed.append(label)
            print(f"{label}: FAILED: {error}", flush=True)
    if failed:
        raise SystemExit("Failed profiles: " + ", ".join(failed))


if __name__ == "__main__":
    main()

