"""Shared LLM infrastructure for backend services."""

from .client import chat_completion
from .errors import LLMErrorKind, LLMServiceError
from .prompt_registry import PromptContract, get_prompt, register_prompt

__all__ = [
    "LLMErrorKind",
    "LLMServiceError",
    "PromptContract",
    "chat_completion",
    "get_prompt",
    "register_prompt",
]
