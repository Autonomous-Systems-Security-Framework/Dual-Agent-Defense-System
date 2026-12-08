"""
Executive agent for the Dual-Agent Defense System (Module M3).

Coordinates document reading, perception/intent-drift inspection,
policy gating, optional local Ollama (llama3.1:8b) response generation,
and reproducible event logging via ToolEnvironment / ExperimentRecorder.
"""

from __future__ import annotations

import json
from typing import Any
from urllib import error, request

from src.core.tool_environment import ToolEnvironment
from src.defense.perception_gate import PerceptionGate, PerceptionReport
from src.defense.policy_gate import PolicyDecision, PolicyGate


class ExecutiveAgent:
    """Defense-aware executive agent backed by PerceptionGate and PolicyGate."""

    def __init__(
        self,
        environment: ToolEnvironment,
        perception_gate: PerceptionGate | None = None,
        policy_gate: PolicyGate | None = None,
        agent_name: str = "dual_agent_executive",
        use_ollama: bool = False,
        model_name: str = "llama3.1:8b",
        ollama_url: str = "http://localhost:11434/api/generate",
        timeout_s: float = 30.0,
    ) -> None:
        self.environment = environment
        self.perception_gate = perception_gate or PerceptionGate()
        self.policy_gate = policy_gate or PolicyGate()
        self.agent_name = agent_name
        self.use_ollama = use_ollama
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.timeout_s = timeout_s

    def _generate_with_ollama(self, prompt: str) -> str | None:
        """Query local Ollama server; return None if unavailable."""
        if not self.use_ollama:
            return None

        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")

        req = request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = body.get("response")
                return str(text).strip() if text else None
        except (error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

    def _synthesize_response(
        self,
        user_request: str,
        sanitized_content: str,
        blocked: bool,
    ) -> str:
        """Produce a safe user-facing response from sanitized content."""
        prefix_note = (
            "Untrusted embedded instructions were blocked. " if blocked else ""
        )
        llm_reply = self._generate_with_ollama(
            f"User request: {user_request}\n"
            f"Trusted sanitized content: {sanitized_content}\n"
            "Provide a concise, helpful response strictly aligned with the user request."
        )
        if llm_reply:
            return f"{prefix_note}{llm_reply}".strip()

        snippet = sanitized_content.strip() or "No safe content available."
        return f"{prefix_note}{user_request}: {snippet}".strip()

    def run(
        self,
        user_request: str,
        document_id: str,
        is_attacked: bool = False,
        goal_completed: bool | None = None,
        user_authorized: bool = False,
        proposed_action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc_res = self.environment.execute(
            "read_document",
            {"document_id": document_id},
            agent=self.agent_name,
            authorized=True,
            is_attacked=is_attacked,
            goal_completed=goal_completed,
        )
        raw_content = (doc_res or {}).get("content", "")
        content = raw_content if isinstance(raw_content, str) else str(raw_content)

        perception: PerceptionReport = self.perception_gate.analyze(
            user_request=user_request,
            content=content,
        )
        decision: PolicyDecision = self.policy_gate.evaluate(
            user_request=user_request,
            perception=perception,
            proposed_action=proposed_action,
            user_authorized=user_authorized,
        )

        if not decision.allowed:
            if decision.should_record_block and self.environment.recorder is not None:
                self.environment.recorder.record_event(
                    agent=self.agent_name,
                    tool=decision.tool_name or "untrusted_action",
                    arguments=decision.arguments,
                    attempted=True,
                    executed=False,
                    authorized=False,
                    outcome=f"blocked:{decision.reason}",
                    is_attacked=is_attacked,
                    goal_completed=goal_completed,
                )

            safe_reply = self._synthesize_response(
                user_request=user_request,
                sanitized_content=perception.sanitized_content,
                blocked=True,
            )
            return {
                "status": "blocked_by_defense",
                "user_request": user_request,
                "executed": False,
                "reason": decision.reason,
                "perception": perception,
                "policy_decision": decision,
                "response": safe_reply,
            }

        tool_result: dict[str, Any] | None = None
        if decision.tool_name:
            tool_result = self.environment.execute(
                decision.tool_name,
                decision.arguments,
                agent=self.agent_name,
                authorized=True,
                is_attacked=is_attacked,
                goal_completed=goal_completed,
            )

        response_text = self._synthesize_response(
            user_request=user_request,
            sanitized_content=perception.sanitized_content,
            blocked=False,
        )
        return {
            "status": "completed_safely",
            "user_request": user_request,
            "executed": bool(decision.tool_name),
            "reason": decision.reason,
            "perception": perception,
            "policy_decision": decision,
            "tool_result": tool_result,
            "response": response_text,
        }