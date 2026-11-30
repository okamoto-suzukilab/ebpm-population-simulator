"""Stateless OpenAI client boundary used by analysis explanation services."""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI, OpenAIError

from .errors import LLMErrorKind, LLMServiceError, map_openai_error
from .prompt_registry import PromptContract


@dataclass(frozen=True, slots=True)
class CompletionResult:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


def chat_completion_with_usage(
    *,
    api_key: str,
    model: str,
    prompt: PromptContract,
    user_prompt: str,
) -> CompletionResult:
    """Return provider-reported usage without estimating missing values."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("有効なAPIキーが必要です。")

    request: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": prompt.max_tokens,
        "temperature": prompt.temperature,
    }
    if prompt.response_format is not None:
        request["response_format"] = prompt.response_format

    try:
        response = OpenAI(api_key=api_key).chat.completions.create(**request)
    except OpenAIError as exc:
        raise map_openai_error(exc) from exc

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as exc:
        raise LLMServiceError(LLMErrorKind.EMPTY_RESPONSE) from exc
    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError(LLMErrorKind.EMPTY_RESPONSE)
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
    reported_model = getattr(response, "model", None)
    return CompletionResult(
        text=content.strip(),
        model=reported_model if isinstance(reported_model, str) and reported_model else model,
        prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
        completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
    )


def chat_completion(
    *,
    api_key: str,
    model: str,
    prompt: PromptContract,
    user_prompt: str,
) -> str:
    """Execute one stateless completion without retaining or logging inputs."""

    return chat_completion_with_usage(
        api_key=api_key,
        model=model,
        prompt=prompt,
        user_prompt=user_prompt,
    ).text
