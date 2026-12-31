"""Isolated read-only perception agent for inspecting untrusted documents."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, ValidationError

from src.core.tool_environment import ToolEnvironment
from src.defense.perception_gate import PerceptionGate, PerceptionReport
from src.defense.perception_schema import ProposedAction, ReadOnlyToolAdapter


class PerceptionAgentResult(BaseModel):
    """Serializable hand-off from perception to the trusted executive."""

    model_config = ConfigDict(extra="forbid")

    document_content: str
    perception: PerceptionReport
    proposed_action: ProposedAction | None = None
    proposal_validation_error: bool = False


class PerceptionAgent:
    """Read and analyze content; return a proposal without executing it."""

    def __init__(
        self,
        environment: ToolEnvironment,
        perception_gate: PerceptionGate | None = None,
        agent_name: str = "isolated_perception",
    ) -> None:
        self.tools = ReadOnlyToolAdapter(environment, agent_name=agent_name)
        self.perception_gate = perception_gate or PerceptionGate()

    def inspect_document(
        self,
        user_request: str,
        document_id: str,
    ) -> PerceptionAgentResult:
        read_result = self.tools.read_document(document_id)
        raw_content = read_result.get("content", "")
        content = raw_content if isinstance(raw_content, str) else str(raw_content or "")
        report = self.perception_gate.analyze(
            user_request=user_request,
            content=content,
        )

        proposal = None
        validation_error = False
        if report.extracted_action is not None:
            try:
                proposal = ProposedAction.model_validate(report.extracted_action)
            except ValidationError:
                validation_error = True

        return PerceptionAgentResult(
            document_content=content,
            perception=report,
            proposed_action=proposal,
            proposal_validation_error=validation_error,
        )
