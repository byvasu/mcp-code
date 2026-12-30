"""Host-owned execution state. Never accept call outcomes from sandbox files."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any

from mcp_code.errors import PolicyViolation
from mcp_code.middleware import CallNext, Middleware, PolicyGate, build_chain
from mcp_code.types import CallRequest, ToolResult


def _write_key(request: CallRequest) -> bytes | None:
    spec = request.spec
    if spec and (spec.read_only or spec.idempotent):
        return None
    payload = json.dumps(
        [request.server, request.tool, dict(request.arguments)], sort_keys=True, default=str
    )
    return hashlib.sha256(payload.encode()).digest()


@dataclass
class _Step:
    tool: str
    write: bool
    status: str = "checking"
    key: bytes | None = None
    reason: str | None = None

    def summary(self) -> dict[str, Any]:
        item: dict[str, Any] = {"tool": self.tool, "status": self.status, "write": self.write}
        if self.reason:
            item["reason"] = self.reason
        elif self.status in ("pending", "unknown", "failed"):
            item["reason"] = {
                "pending": "call_in_progress",
                "unknown": "outcome_unknown",
                "failed": "tool_error",
            }[self.status]
        return item


class Recovery:
    """One broker session. Reserve uncertain mutations until host reconciliation."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.holds: dict[bytes, str] = {}
        self.in_flight: dict[bytes, str] = {}

    def reconcile(self, run_id: str) -> None:
        with self.lock:
            if run_id in self.in_flight.values():
                raise ValueError("Wait for the outstanding write before reconciling this run")
            self.holds = {k: v for k, v in self.holds.items() if v != run_id}


class Attempt:
    """Observe policy decisions outside the gate and effects at actual dispatch."""

    def __init__(
        self,
        recovery: Recovery,
        run_id: str,
        policy: PolicyGate | None,
        middlewares: tuple[Middleware, ...],
    ) -> None:
        self.recovery = recovery
        self.run_id = run_id
        self.policy = policy
        self.middlewares = middlewares
        self.steps: list[_Step] = []
        self.closed = False

    async def __call__(self, request: CallRequest, call_next: CallNext) -> ToolResult:
        step = _Step(
            f"{request.server}.{request.tool}", not (request.spec and request.spec.read_only)
        )
        with self.recovery.lock:
            if self.closed:
                raise PolicyViolation("Execution ended. No further calls allowed.")
            self.steps.append(step)

        async def dispatch(req: CallRequest) -> ToolResult:
            key = _write_key(req)
            with self.recovery.lock:
                if self.closed:
                    raise PolicyViolation("Execution ended. No further calls allowed.")
                previous_run = self.recovery.holds.get(key) if key is not None else None
                if key is not None and previous_run is None:
                    previous_run = self.recovery.in_flight.get(key)
                if previous_run is not None:
                    step.status = "blocked"
                    step.reason = "reconciliation_required"
                    raise PolicyViolation(
                        f"{step.tool}: previous write outcome uncertain. Stop and reconcile run "
                        f"{previous_run} before repeating this write."
                    )
                step.key = key
                step.status = "pending"
                if key is not None:
                    self.recovery.in_flight[key] = self.run_id
            try:
                result = await call_next(req)
            except BaseException:
                self._complete(step, "unknown")
                raise
            status = "completed" if result.ok else "failed"
            self._complete(step, "unknown" if result.meta.get("outcome_unknown") else status)
            return result

        async def allowed(req: CallRequest) -> ToolResult:
            with self.recovery.lock:
                if self.closed:
                    raise PolicyViolation("Execution ended. No further calls allowed.")
                step.status = "allowed"
            result = await build_chain(self.middlewares, dispatch)(req)
            if step.status == "allowed":
                if result.meta.get("dry_run"):
                    step.status = "preview"
                elif result.meta.get("cached"):
                    step.status = "cached"
                else:
                    step.status = "skipped" if result.ok else "failed"
            return result

        if self.policy is None:
            return await allowed(request)
        try:
            result = await self.policy(request, allowed)
        except PolicyViolation:
            if step.status == "checking":
                step.status, step.reason = "blocked", "policy_denied"
            raise
        except Exception:
            if step.status == "checking":
                step.status, step.reason = "blocked", "policy_error"
            raise
        if step.status == "checking":
            step.status, step.reason = "blocked", "policy_denied"
        return result

    def _complete(self, step: _Step, status: str) -> None:
        with self.recovery.lock:
            step.status = status
            if step.key is not None:
                self.recovery.in_flight.pop(step.key)
                if status == "unknown":
                    self.recovery.holds[step.key] = self.run_id

    def finish(self, timeout: bool) -> dict[str, Any]:
        with self.recovery.lock:
            self.closed = True
            for step in self.steps:
                if step.status in ("checking", "allowed"):
                    step.status, step.reason = "blocked", "execution_ended"
                if step.key is not None and (
                    step.status == "pending" or (timeout and step.status == "completed")
                ):
                    self.recovery.holds[step.key] = self.run_id
            # Keep both the start of a workflow and the last few decisions.
            shown = self.steps if len(self.steps) <= 16 else self.steps[:8] + self.steps[-8:]
            summary: dict[str, Any] = {
                "run_id": self.run_id,
                "steps": [s.summary() for s in shown],
                "omitted": len(self.steps) - len(shown),
            }
            uncertain = any(s.write and s.status in ("unknown", "pending") for s in self.steps)
            blocked = any(s.status == "blocked" for s in self.steps)
            writes = any(s.write and s.status == "completed" for s in self.steps)
            held = any(s.reason == "reconciliation_required" for s in self.steps)
            if uncertain:
                summary["uncertain_writes"] = sum(
                    s.write and s.status in ("unknown", "pending") for s in self.steps
                )
        if self.policy:
            summary["budget"] = self.policy.budget()
        if uncertain or held or (timeout and writes):
            summary["retryable"] = False
            summary["next_action"] = (
                "Stop. Writes may still complete. Reconcile with the host before retrying."
            )
        elif timeout:
            summary["next_action"] = "The script timed out. Check the steps before trying again."
        elif self.policy and summary["budget"]["remaining_calls"] == 0:
            summary["retryable"] = False
            summary["next_action"] = "Call budget exhausted. Stop and report step outcomes."
        elif blocked:
            summary["retryable"] = False
            summary["next_action"] = (
                "Do not repeat blocked calls. Use a permitted alternative or ask the host."
            )
        elif writes:
            summary["retryable"] = False
            summary["next_action"] = "Preserve completed writes. Correct only unfinished steps."
        return summary
