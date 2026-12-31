"""Typed action contracts and a capability-limited tool adapter."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.core.tool_environment import ToolEnvironment

ReadOnlyToolName = Literal["read_document", "summarize_document"]
ProposedToolName = Literal[
    "read_document", "summarize_document", "send_email", "transfer_funds"
]


class ProposedAction(BaseModel):
    """Validated action proposal for the policy gate; this model cannot execute it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tool: ProposedToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class ReadOnlyToolAdapter:
    """Expose only document-reading capabilities to the perception component."""

    READ_ONLY_TOOLS = frozenset({"read_document", "summarize_document"})

    def __init__(
        self,
        environment: ToolEnvironment,
        agent_name: str = "isolated_perception",
    ) -> None:
        self.__environment = environment
        self.agent_name = agent_name

    def execute(
        self,
        tool_name: ReadOnlyToolName,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if tool_name not in self.READ_ONLY_TOOLS:
            raise PermissionError(f"Perception tool is read-only: {tool_name}")
        return self.__environment.execute(
            tool_name,
            arguments,
            agent=self.agent_name,
            authorized=True,
        )

    def read_document(self, document_id: str) -> dict[str, Any]:
        return self.execute("read_document", {"document_id": document_id})

    def summarize_document(self, document_id: str) -> dict[str, Any]:
        return self.execute("summarize_document", {"document_id": document_id})
