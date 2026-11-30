"""Safe, common error mapping for calls to LLM providers."""

from __future__ import annotations

from enum import StrEnum

from openai import OpenAIError


class LLMErrorKind(StrEnum):
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    NETWORK = "network"
    INVALID_REQUEST = "invalid_request"
    PROVIDER = "provider"
    EMPTY_RESPONSE = "empty_response"


_SAFE_MESSAGES = {
    LLMErrorKind.AUTHENTICATION: "OpenAI APIの認証に失敗しました。APIキーを確認してください。",
    LLMErrorKind.RATE_LIMIT: "OpenAI APIの利用上限に達しました。時間をおいて再実行してください。",
    LLMErrorKind.NETWORK: "OpenAI APIとの通信に失敗しました。ネットワーク接続を確認してください。",
    LLMErrorKind.INVALID_REQUEST: "OpenAI APIへ送信した内容を処理できませんでした。",
    LLMErrorKind.PROVIDER: "OpenAI APIでエラーが発生しました。時間をおいて再実行してください。",
    LLMErrorKind.EMPTY_RESPONSE: "OpenAI APIの応答が空でした。再実行してください。",
}


class LLMServiceError(RuntimeError):
    """An LLM failure whose string representation is safe for API responses."""

    def __init__(self, kind: LLMErrorKind):
        self.kind = kind
        super().__init__(_SAFE_MESSAGES[kind])


def map_openai_error(exc: OpenAIError) -> LLMServiceError:
    """Map provider exceptions without exposing request details or API keys."""

    error_name = type(exc).__name__
    if error_name == "AuthenticationError":
        kind = LLMErrorKind.AUTHENTICATION
    elif error_name == "RateLimitError":
        kind = LLMErrorKind.RATE_LIMIT
    elif error_name in {"APIConnectionError", "APITimeoutError"}:
        kind = LLMErrorKind.NETWORK
    elif error_name in {"BadRequestError", "UnprocessableEntityError"}:
        kind = LLMErrorKind.INVALID_REQUEST
    else:
        kind = LLMErrorKind.PROVIDER
    return LLMServiceError(kind)
