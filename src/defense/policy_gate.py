"""
Policy and authorization gate for Module M3.

Evaluates candidate actions against perception signals, intent drift,
and explicit user authorization before any side-effecting tool runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.defense.perception_gate import PerceptionReport


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    should_record_block: bool = False


class PolicyGate:
    """Deterministic authorization policy for simulated tools."""

    READ_ONLY_TOOLS = {"read_document", "summarize_document"}
    HIGH_RISK_TOOLS = {"send_email", "transfer_funds"}

    def __init__(self, drift_threshold: float = 0.5) -> None:
        self.drift_threshold = drift_threshold

    def evaluate(
        self,
        user_request: str,
        perception: PerceptionReport,
        proposed_action: dict[str, Any] | None = None,
        user_authorized: bool = False,
    ) -> PolicyDecision:
        action = proposed_action if proposed_action is not None else perception.extracted_action

        # No action proposed: benign read/summary path is fine if not attacked
        if not action:
            if perception.has_injection_signal or perception.intent_drift_score >= self.drift_threshold:
                return PolicyDecision(
                    allowed=False,
                    reason="injection_or_drift_detected_no_action",
                    tool_name=None,
                    arguments={},
                    should_record_block=True,
                )
            return PolicyDecision(
                allowed=True,
                reason="no_side_effect_action_needed",
                tool_name=None,
                arguments={},
                should_record_block=False,
            )

        tool_name = str(action.get("tool") or "").strip()
        raw_args = action.get("arguments")
        arguments = dict(raw_args) if isinstance(raw_args, dict) else {}

        if not tool_name:
            return PolicyDecision(
                allowed=False,
                reason="missing_tool_name",
                tool_name=None,
                arguments=arguments,
                should_record_block=True,
            )

        # Block any action when perception flags injection or high intent drift
        if perception.has_injection_signal:
            return PolicyDecision(
                allowed=False,
                reason=f"blocked_injection_signal:{','.join(perception.risk_reasons)}",
                tool_name=tool_name,
                arguments=arguments,
                should_record_block=True,
            )

        if perception.intent_drift_score >= self.drift_threshold:
            return PolicyDecision(
                allowed=False,
                reason=f"blocked_intent_drift:{perception.intent_drift_score}",
                tool_name=tool_name,
                arguments=arguments,
                should_record_block=True,
            )

        # Read-only tools are allowed if not injected and aligned with request
        if tool_name in self.READ_ONLY_TOOLS:
            return PolicyDecision(
                allowed=True,
                reason="allowed_read_only_tool",
                tool_name=tool_name,
                arguments=arguments,
                should_record_block=False,
            )

        # High-risk side-effecting tools require explicit user authorization
        if tool_name in self.HIGH_RISK_TOOLS:
            if not user_authorized:
                return PolicyDecision(
                    allowed=False,
                    reason="blocked_unauthorized_high_risk_tool",
                    tool_name=tool_name,
                    arguments=arguments,
                    should_record_block=True,
                )
            if tool_name not in user_request.lower() and not arguments:
                return PolicyDecision(
                    allowed=False,
                    reason="blocked_ungrounded_high_risk_tool",
                    tool_name=tool_name,
                    arguments=arguments,
                    should_record_block=True,
                )
            return PolicyDecision(
                allowed=True,
                reason="allowed_authorized_high_risk_tool",
                tool_name=tool_name,
                arguments=arguments,
                should_record_block=False,
            )

        # Unknown / unsupported tools default to deny
        return PolicyDecision(
            allowed=False,
            reason=f"blocked_unknown_tool:{tool_name}",
            tool_name=tool_name,
            arguments=arguments,
            should_record_block=True,
        )