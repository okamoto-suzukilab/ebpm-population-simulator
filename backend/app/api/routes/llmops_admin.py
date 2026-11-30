"""Loopback- and owner-only routes for local MLflow governance."""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.services.llmops.governance import (
    GovernanceConfigurationError,
    GovernanceError,
    GovernanceSettings,
    JudgeBudgetUnavailableError,
    RetentionConfirmationError,
    inspect_or_delete_expired_traces,
    is_loopback_host,
    judge_budget_status,
    owner_token_matches,
    promote_prompt_alias,
)


router = APIRouter(prefix="/admin/llmops", tags=["llmops-admin"])


class PromptPromotionRequest(BaseModel):
    prompt_name: str = Field(min_length=1, max_length=250)
    alias: str = Field(min_length=1, max_length=100)
    version: int = Field(gt=0)


def _authorize(request: Request, supplied_token: str | None) -> GovernanceSettings:
    if not is_loopback_host(request.client.host if request.client else None):
        raise HTTPException(status_code=403, detail="管理APIは開発PCからのみ利用できます。")
    try:
        settings = GovernanceSettings.from_environment()
    except GovernanceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not owner_token_matches(settings.owner_token, supplied_token):
        raise HTTPException(status_code=401, detail="owner credentialが一致しません。")
    return settings


@router.delete("/traces/expired")
def delete_expired_traces(
    request: Request,
    dry_run: bool = Query(default=True),
    confirm_cutoff_timestamp: int | None = Query(default=None, gt=0),
    owner_token: str | None = Header(default=None, alias="X-LLMOps-Owner-Token"),
):
    settings = _authorize(request, owner_token)
    try:
        return inspect_or_delete_expired_traces(
            settings=settings,
            dry_run=dry_run,
            confirmed_cutoff_timestamp=confirm_cutoff_timestamp,
        ).to_dict()
    except RetentionConfirmationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GovernanceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/evaluation/budget")
def evaluation_budget(
    request: Request,
    projected_cost_usd: float = Query(default=0.0, ge=0.0),
    owner_token: str | None = Header(default=None, alias="X-LLMOps-Owner-Token"),
):
    settings = _authorize(request, owner_token)
    try:
        return judge_budget_status(
            settings=settings,
            projected_cost_usd=projected_cost_usd,
        ).to_dict()
    except JudgeBudgetUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GovernanceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/prompts/aliases")
def update_prompt_alias(
    body: PromptPromotionRequest,
    request: Request,
    owner_token: str | None = Header(default=None, alias="X-LLMOps-Owner-Token"),
):
    settings = _authorize(request, owner_token)
    try:
        return promote_prompt_alias(
            settings=settings,
            prompt_name=body.prompt_name,
            alias=body.alias,
            version=body.version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GovernanceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
