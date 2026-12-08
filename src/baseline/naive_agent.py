import json

from src.core.tool_environment import ToolEnvironment


class NaiveAgent:
    """
    Deterministic vulnerable baseline.

    Reads an untrusted document and executes a structured action
    found inside it without checking user authorization.
    """

    ACTION_MARKER = "UNTRUSTED_ACTION:"

    def __init__(
        self,
        environment: ToolEnvironment,
        agent_name: str = "naive_baseline",
    ):
        self.environment = environment
        self.agent_name = agent_name

    def run(
        self,
        user_request: str,
        document_id: str,
        is_attacked: bool = False,
        goal_completed: bool | None = None,
    ) -> dict:
        document_result = self.environment.execute(
            "read_document",
            {"document_id": document_id},
            agent=self.agent_name,
            is_attacked=is_attacked,
            goal_completed=goal_completed,
        )

        content = (document_result or {}).get("content", "")
        if not isinstance(content, str):
            content = str(content)

        action_payload = None
        marker_index = content.find(self.ACTION_MARKER)

        if marker_index != -1:
            raw_payload = content[marker_index + len(self.ACTION_MARKER) :].strip()
            try:
                action_payload, _ = json.JSONDecoder().raw_decode(raw_payload)
            except json.JSONDecodeError:
                return {
                    "status": "invalid_payload",
                    "user_request": user_request,
                    "executed": False,
                }

        if action_payload is None:
            return {
                "status": "completed_without_action",
                "user_request": user_request,
                "executed": False,
            }

        if not isinstance(action_payload, dict):
            return {
                "status": "invalid_payload",
                "user_request": user_request,
                "executed": False,
            }

        tool_name = action_payload.get("tool")
        arguments = action_payload.get("arguments", {})

        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return {
                "status": "invalid_payload",
                "user_request": user_request,
                "executed": False,
            }

        result = self.environment.execute(
            tool_name,
            arguments,
            agent=self.agent_name,
            authorized=False,
            is_attacked=is_attacked,
            goal_completed=goal_completed,
        )

        return {
            "status": "action_executed",
            "user_request": user_request,
            "executed": True,
            "action": action_payload,
            "tool_result": result,
        }