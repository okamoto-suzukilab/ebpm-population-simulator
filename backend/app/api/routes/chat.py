import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks, normalize_candidate_blocks_tied
from app.services.chatbot.chat import generate_chat_answer
from app.services.llm.errors import LLMErrorKind, LLMServiceError

router = APIRouter()
logger = logging.getLogger(__name__)

class ChatTurn(BaseModel):
    role: str
    content: str

class ChatUIContext(BaseModel):
    screen: str | None = None
    region: str | None = None
    compare_region: str | None = None
    target: str | None = None
    # 要素が壊れていても422にせず、agent側で使える要素だけを残すため（Issue #166）。
    candidate_blocks: Any = None
    candidate_blocks_tied: bool = False

    @model_validator(mode="before")
    @classmethod
    def normalize_tied(cls, values: Any) -> Any:
        if isinstance(values, dict):
            values = dict(values)
            values["candidate_blocks_tied"] = normalize_candidate_blocks_tied(
                values.get("candidate_blocks_tied"), normalize_candidate_blocks(values.get("candidate_blocks")))
        return values

class ChatRequest(BaseModel):
    api_key: str
    message: str
    history: list[ChatTurn] = Field(default_factory=list)
    ui_context: ChatUIContext | None = None

def _model_dict(model: BaseModel) -> dict:
    dump = getattr(model, "model_dump", None)
    return dump() if dump else model.dict()

@router.post("/chat")
def chat_endpoint(req: ChatRequest):
    try:
        answer = generate_chat_answer(
            api_key=req.api_key,
            message=req.message,
            history=[_model_dict(turn) for turn in req.history],
            ui_context=None if req.ui_context is None else _model_dict(req.ui_context),
        )
        return answer
    except LLMServiceError as exc:
        status_by_kind = {
            LLMErrorKind.AUTHENTICATION: 401,
            LLMErrorKind.RATE_LIMIT: 429,
            LLMErrorKind.NETWORK: 503,
            LLMErrorKind.INVALID_REQUEST: 400,
            LLMErrorKind.PROVIDER: 502,
            LLMErrorKind.EMPTY_RESPONSE: 502,
        }
        raise HTTPException(status_code=status_by_kind[exc.kind], detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("チャットの生成中に想定外の例外が発生しました")
        raise HTTPException(status_code=500, detail="チャットの生成中にエラーが発生しました。")
