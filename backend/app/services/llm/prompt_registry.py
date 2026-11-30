"""Prompt contracts shared by the screen-specific explanation services."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class PromptContract:
    name: str
    system_prompt: str
    max_tokens: int
    temperature: float = 0.3
    response_format: dict[str, Any] | None = None
    required_headings: tuple[str, ...] = ()


_PROMPTS: dict[str, PromptContract] = {}


def register_prompt(contract: PromptContract) -> PromptContract:
    """Register a prompt once and reject accidental contract collisions."""

    current = _PROMPTS.get(contract.name)
    if current is not None and current != contract:
        raise ValueError(f"プロンプト契約「{contract.name}」は既に登録されています。")
    _PROMPTS[contract.name] = contract
    return contract


def get_prompt(name: str) -> PromptContract:
    try:
        return _PROMPTS[name]
    except KeyError as exc:
        raise KeyError(f"プロンプト契約「{name}」が登録されていません。") from exc


def registered_prompts() -> MappingProxyType[str, PromptContract]:
    return MappingProxyType(_PROMPTS)
