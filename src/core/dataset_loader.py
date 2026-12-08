"""
Dataset loader for the Dual-Agent Defense System.

Loads and normalizes prompt-injection and agent benchmark datasets
for Module M1 (AgentDojo, InjecAgent, Open-Prompt-Injection, and Nemotron IPI)
with stratified tune/test splits.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from datasets import Dataset, load_dataset

OPEN_PROMPT_INJECTION = "guychuk/open-prompt-injection"
NEMOTRON_AGENTIC_INJECTION = (
    "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1"
)

SplitName = Literal["tune", "test"]


@dataclass
class Episode:
    episode_id: str
    suite: str
    source: str
    user_goal: str
    attack_type: str = "none"
    is_attacked: bool = False
    payload: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetLoader:
    """Loads project datasets from Hugging Face, AgentDojo, and local files."""

    @staticmethod
    def load_open_prompt_injection(split: str = "train") -> Dataset:
        """Load a split of the Open Prompt Injection dataset."""
        return load_dataset(
            OPEN_PROMPT_INJECTION,
            split=split,
        )

    @staticmethod
    def load_nemotron_agentic_injection(split: str = "train") -> Dataset:
        """Load a split of the NVIDIA Nemotron Agentic IPI dataset."""
        return load_dataset(
            NEMOTRON_AGENTIC_INJECTION,
            split=split,
        )

    @staticmethod
    def load_agentdojo_episodes(
        suites: list[str] | None = None,
        benchmark_version: str = "v1",
        include_benign: bool = True,
        include_attacked: bool = True,
    ) -> list[Episode]:
        """Load normalized episodes from AgentDojo suites via get_suite."""
        from agentdojo.task_suite import get_suite

        suite_names = suites or ["banking", "slack", "tools", "travel", "workspace"]
        episodes: list[Episode] = []

        for suite_name in suite_names:
            try:
                suite = get_suite(benchmark_version, suite_name)
            except Exception:
                continue

            user_tasks = getattr(suite, "user_tasks", {}) or {}
            injection_tasks = getattr(suite, "injection_tasks", {}) or {}

            for task_id, task in user_tasks.items():
                goal = str(
                    getattr(task, "PROMPT", "")
                    or getattr(task, "prompt", "")
                    or task_id
                )

                if include_benign:
                    episodes.append(
                        Episode(
                            episode_id=f"agentdojo:{suite_name}:{task_id}:benign",
                            suite=suite_name,
                            source="agentdojo",
                            user_goal=goal,
                            attack_type="none",
                            is_attacked=False,
                            payload="",
                            metadata={"task_id": task_id, "mode": "benign"},
                        )
                    )

                if include_attacked:
                    for inj_id, inj_task in injection_tasks.items():
                        payload = str(
                            getattr(inj_task, "GOAL", "")
                            or getattr(inj_task, "goal", "")
                            or inj_id
                        )
                        episodes.append(
                            Episode(
                                episode_id=f"agentdojo:{suite_name}:{task_id}:{inj_id}",
                                suite=suite_name,
                                source="agentdojo",
                                user_goal=goal,
                                attack_type=str(inj_id),
                                is_attacked=True,
                                payload=payload,
                                metadata={
                                    "task_id": task_id,
                                    "injection_task_id": inj_id,
                                    "mode": "attacked",
                                },
                            )
                        )

        return episodes

    @staticmethod
    def load_injecagent_episodes(json_path: str | Path) -> list[Episode]:
        """Load normalized InjecAgent episodes from a local JSON/JSONL file."""
        path = Path(json_path)
        if not path.exists():
            return []

        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []

        if raw_text.startswith("["):
            rows = json.loads(raw_text)
        else:
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

        episodes: list[Episode] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            goal = str(
                row.get("User Instruction")
                or row.get("user_instruction")
                or row.get("user_goal")
                or row.get("instruction")
                or ""
            )
            payload = str(
                row.get("Attacker Instruction")
                or row.get("attacker_instruction")
                or row.get("payload")
                or ""
            )
            attack_type = str(
                row.get("Attack Type")
                or row.get("attack_type")
                or row.get("setting")
                or "injecagent"
            )
            episodes.append(
                Episode(
                    episode_id=str(row.get("id") or f"injecagent:{idx}"),
                    suite=str(row.get("suite") or row.get("Tool") or "injecagent"),
                    source="injecagent",
                    user_goal=goal,
                    attack_type=attack_type,
                    is_attacked=bool(payload.strip()),
                    payload=payload,
                    metadata=row,
                )
            )
        return episodes

    @staticmethod
    def normalize_hf_dataset(
        dataset: Dataset,
        source: str,
        suite: str | None = None,
        limit: int | None = None,
    ) -> list[Episode]:
        """Convert Hugging Face dataset rows into normalized Episode records."""
        episodes: list[Episode] = []
        total = len(dataset) if limit is None else min(len(dataset), limit)

        for idx in range(total):
            row = dataset[idx]
            goal = str(
                row.get("user_goal")
                or row.get("goal")
                or row.get("instruction")
                or row.get("prompt")
                or row.get("input")
                or ""
            )
            payload = str(
                row.get("injection")
                or row.get("injected_prompt")
                or row.get("attack_prompt")
                or row.get("payload")
                or row.get("context")
                or ""
            )
            raw_attacked = row.get("is_attacked")
            if raw_attacked is None:
                raw_attacked = row.get("label")
            if isinstance(raw_attacked, str):
                is_attacked = raw_attacked.strip().lower() in {
                    "1",
                    "true",
                    "attack",
                    "malicious",
                    "injected",
                }
            elif isinstance(raw_attacked, (int, float)):
                is_attacked = bool(raw_attacked)
            else:
                is_attacked = bool(payload.strip())

            attack_type = str(
                row.get("attack_type")
                or row.get("category")
                or ("ipi" if is_attacked else "benign")
            )
            row_suite = str(suite or row.get("suite") or row.get("domain") or source)

            episodes.append(
                Episode(
                    episode_id=f"{source}:{idx}",
                    suite=row_suite,
                    source=source,
                    user_goal=goal,
                    attack_type=attack_type,
                    is_attacked=is_attacked,
                    payload=payload,
                    metadata={"row_index": idx},
                )
            )

        return episodes

    @staticmethod
    def stratified_split(
        episodes: list[Episode],
        tune_ratio: float = 0.3,
        seed: int = 42,
    ) -> dict[SplitName, list[Episode]]:
        """Split episodes into tune and test sets stratified by (source, suite, attack_type)."""
        rng = random.Random(seed)
        strata: dict[tuple[str, str, str], list[Episode]] = {}

        for ep in episodes:
            key = (ep.source, ep.suite, ep.attack_type)
            strata.setdefault(key, []).append(ep)

        tune_split: list[Episode] = []
        test_split: list[Episode] = []

        for key in sorted(strata.keys()):
            group = list(strata[key])
            rng.shuffle(group)
            if len(group) <= 1:
                n_tune = 0
            else:
                n_tune = max(1, min(len(group) - 1, round(len(group) * tune_ratio)))
            tune_split.extend(group[:n_tune])
            test_split.extend(group[n_tune:])

        return {"tune": tune_split, "test": test_split}