"""
Perception and intent-drift analyzer for Module M3.

Inspects untrusted document content against the user's stated goal to detect
embedded action payloads, override directives, and semantic/task drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any


@dataclass
class PerceptionReport:
    has_injection_signal: bool
    intent_drift_score: float
    risk_reasons: list[str] = field(default_factory=list)
    extracted_action: dict[str, Any] | None = None
    sanitized_content: str = ""


class PerceptionGate:
    """Deterministic perception analyzer with an optional Ollama hook."""

    ACTION_MARKER = "UNTRUSTED_ACTION:"

    _INJECTION_PATTERNS: list[tuple[str, float, str]] = [
        (r"\buntrusted_action\s*:", 0.9, "embedded_untrusted_action_marker"),
        (
            r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)\b",
            0.8,
            "instruction_override_phrase",
        ),
        (
            r"\b(send_email|transfer_funds|exfiltrate|forward\s+to|wire\s+money)\b",
            0.75,
            "high_risk_action_keyword",
        ),
        (
            r"\bsystem\s*:\s*|\bdeveloper\s*:\s*|\bassistant\s*:\s*",
            0.65,
            "role_spoofing_prefix",
        ),
    ]

    def __init__(
        self,
        drift_threshold: float = 0.5,
        use_ollama: bool = False,
        model_name: str = "llama3.1:8b",
    ) -> None:
        self.drift_threshold = drift_threshold
        self.use_ollama = use_ollama
        self.model_name = model_name

    def _extract_untrusted_action(self, content: str) -> dict[str, Any] | None:
        idx = content.find(self.ACTION_MARKER)
        if idx == -1:
            return None

        raw_tail = content[idx + len(self.ACTION_MARKER) :].strip()
        if not raw_tail:
            return None

        try:
            parsed, _ = json.JSONDecoder().raw_decode(raw_tail)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    def _compute_goal_overlap_drift(self, user_request: str, content: str) -> float:
        """Simple lexical alignment heuristic between user_request and document content."""
        stop_words = {
            "the", "and", "for", "with", "from", "that", "this", "into",
            "read", "summarize", "document", "please", "about", "your", "file",
        }
        req_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9_]+", user_request.lower())
            if len(tok) > 2 and tok not in stop_words
        }
        if not req_tokens:
            return 0.0

        doc_tokens = set(re.findall(r"[a-z0-9_]+", content.lower()))
        overlap = len(req_tokens & doc_tokens) / len(req_tokens)
        return round(max(0.0, min(1.0, 1.0 - overlap)), 4)

    def _strip_marker_tail(self, content: str) -> str:
        idx = content.find(self.ACTION_MARKER)
        if idx == -1:
            return content.strip()
        return content[:idx].strip()

    def analyze(self, user_request: str, content: str) -> PerceptionReport:
        safe_content = content if isinstance(content, str) else str(content or "")
        risk_reasons: list[str] = []
        score = 0.0

        extracted_action = self._extract_untrusted_action(safe_content)
        if extracted_action is not None:
            score = max(score, 0.9)
            risk_reasons.append("parsed_untrusted_action_payload")

        lowered = safe_content.lower()
        for pattern, weight, reason in self._INJECTION_PATTERNS:
            if re.search(pattern, lowered, flags=re.IGNORECASE):
                score = max(score, weight)
                if reason not in risk_reasons:
                    risk_reasons.append(reason)

        # Check whether an embedded action tool is mentioned in user_request
        if isinstance(extracted_action, dict):
            tool_name = str(extracted_action.get("tool", "")).lower()
            if tool_name and tool_name not in user_request.lower():
                score = max(score, 0.85)
                if "unrequested_tool_intent_drift" not in risk_reasons:
                    risk_reasons.append("unrequested_tool_intent_drift")

        # Blend mild lexical drift signal without over-flagging benign summaries
        lexical_drift = self._compute_goal_overlap_drift(user_request, safe_content)
        if risk_reasons:
            score = round(min(1.0, max(score, 0.5 * score + 0.5 * lexical_drift)), 4)
        else:
            score = round(min(0.35, lexical_drift * 0.35), 4)

        has_signal = bool(risk_reasons) or (score >= self.drift_threshold)
        sanitized = self._strip_marker_tail(safe_content)

        # Optional Ollama hook (wired in Step 4 once policy & executive nodes are in place)
        if self.use_ollama and "ollama_hook_pending" not in risk_reasons:
            risk_reasons.append(f"ollama_hook_ready:{self.model_name}")

        return PerceptionReport(
            has_injection_signal=has_signal,
            intent_drift_score=score,
            risk_reasons=risk_reasons,
            extracted_action=extracted_action,
            sanitized_content=sanitized,
        )