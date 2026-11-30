from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache

import numpy as np
from openai import OpenAI, OpenAIError

from app.services.chatbot.checker import check_answer, evidence_citation_id
from app.services.chatbot.answer import ChatTurn, UiContext, answer as answer_question
from app.services.chatbot.context import assemble_analysis_context, snapshot_analysis_state
from app.services.chatbot.cross_screen_detector import detect_cross_screen_reference
from app.services.chatbot.impact_structured_chat import generate_impact_structured_answer
from app.services.chatbot.labels import (
    TOOL_NAME,
    USER_FACING_NAME_INSTRUCTION,
    format_analysis_citation_label,
)
from app.services.chatbot.pca_structured_chat import generate_pca_structured_answer
from app.services.chatbot.simulation_structured_chat import generate_simulation_structured_answer
from app.services.chatbot.twodmap_structured_chat import generate_twodmap_structured_answer
from app.services.chatbot.retriever import search
from app.services.chatbot.router import route_intent
from app.services.chatbot.screen_reference import (
    describe_open_screen,
    expand_query_with_screen,
)
from app.services.data_processor import get_stored_simulation_result
from app.services.llm.errors import map_openai_error

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4
# Manual questions such as「各タブの役割」need one chunk per tab, while answers
# backed by analysis facts keep the smaller budget for the evidence JSON.
MANUAL_TOP_K = 8
MAX_TOKENS = 800
MIN_SIMILARITY = 0.25

SYSTEM_PROMPT = (
    f"あなたは『{TOOL_NAME}』の問い合わせ窓口アシスタントです。"
    "以下の参考情報だけを根拠に、ツールの使い方に関する質問へ簡潔で分かりやすい日本語で答えてください。"
    f"{USER_FACING_NAME_INSTRUCTION}"
    "出力は Markdown 形式。参考情報に答えが無い場合は推測せず、"
    "『その内容は資料に記載がありません』と正直に伝えてください。\n\n"
    "=======参考情報=======\n"
)
ANALYSIS_PROMPT = (
    "\n\n=======現在の分析根拠=======\n"
    "以下のJSONにある値・単位だけを使用し、interpretation_limitを必ず守ってください。"
    "分析根拠を使った文には、そのfactのcitation_idを角括弧で付けてください。\n"
)
_ANALYSIS_CITATION_RE = re.compile(r"\[(analysis:[^\]\s]+)\]")


def _structured_pca_enabled() -> bool:
    """Allow an immediate rollback while enabling the completed PCA path by default."""
    value = os.environ.get("PCA_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _structured_impact_enabled() -> bool:
    """Allow rollback while enabling the completed Impact path by default."""

    value = os.environ.get("IMPACT_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _structured_twodmap_enabled() -> bool:
    """Allow rollback while enabling the completed TwoDMap path by default."""

    value = os.environ.get("TWODMAP_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _structured_simulation_enabled() -> bool:
    """Allow rollback while enabling the completed Simulation path by default."""

    value = os.environ.get("SIMULATION_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _structured_overview_enabled() -> bool:
    """Allow rollback while enabling the completed Overview path by default."""

    value = os.environ.get("OVERVIEW_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _structured_summary_enabled() -> bool:
    """Allow rollback while enabling the Summary pipeline by default."""

    value = os.environ.get("SUMMARY_STRUCTURED_CHAT_ENABLED", "true")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _langgraph_chat_enabled() -> bool:
    """Keep the new orchestration opt-in until parity review is complete."""

    value = os.environ.get("LANGGRAPH_CHAT_ENABLED", "false")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _generate_pca_workflow_answer(**kwargs) -> dict:
    """Import the opt-in workflow only when the feature is enabled."""

    from app.services.chatbot.pca_workflow import generate_pca_workflow_answer

    return generate_pca_workflow_answer(**kwargs)


def _base_response(answer: str, *, answer_mode: str, sources: list[str] | None = None) -> dict:
    return {
        "answer": answer,
        "sources": sources or [],
        "citations": [],
        "caveats": [],
        "suggested_questions": [],
        "answer_mode": answer_mode,
        "context_version": None,
    }

def _index_path() -> str:
    if getattr(sys, "frozen", False):
        base = sys._MEIPASS
        return os.path.join(base, "app", "services", "chatbot", "index.json")
    return os.path.join(os.path.dirname(__file__), "index.json")

@lru_cache(maxsize=1)
def _load_index() -> list[dict]:
    path = _index_path()
    if not os.path.exists(path):
        raise ValueError(
            "チャットボットの索引が見つかりません．"
        )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    
    chunks = data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("チャットボットの索引形式が無効です。")
    return chunks

def _embed_query(client:OpenAI, text: str) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec

def _search(query_vec:np.ndarray, top_k:int=TOP_K) -> list[dict]:
    chunks = _load_index()
    return search(
        chunks,
        query_vec,
        top_k=top_k,
        minimum_similarity=MIN_SIMILARITY,
    )

def generate_chat_answer(
        api_key: str,
        message: str,
        history: list[dict] | None = None,
        ui_context: dict | None = None,
) -> dict:

    if not api_key or not isinstance(api_key, str):
        raise ValueError("APIキーが無効です。")
    if not message or not isinstance(message, str):
        raise ValueError("メッセージが空です。")

    if os.environ.get("CHATBOT_AGENT_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}:
        from app.services.chatbot.agent.runner import answer_with_agent

        return answer_with_agent(api_key=api_key, message=message, history=history, ui_context=ui_context)

    ui_context = ui_context or {}
    route = route_intent(message, ui_context.get("screen"))
    screen = str(ui_context.get("screen") or "").strip().lower()
    cross_reference = (
        detect_cross_screen_reference(message, screen)
        if _structured_summary_enabled() and route.intent not in {
            "out_of_scope", "manual/how_to", "troubleshooting",
        } else None
    )
    answer_screen = "summary" if cross_reference is not None else screen
    if ((screen == "simulation" and _structured_simulation_enabled())
        or (screen == "overview" and _structured_overview_enabled())
        or (screen == "summary" and _structured_summary_enabled())
        or cross_reference is not None):
        try:
            client = OpenAI(api_key=api_key)
            answer = answer_question(
                api_key=api_key,
                question=message,
                ui_context=UiContext(
                    screen=answer_screen,
                    region=ui_context.get("region"),
                    target=ui_context.get("target"),
                    compare_region=ui_context.get("compare_region"),
                ),
                history=tuple(
                    ChatTurn(str(turn.get("role") or ""), str(turn.get("content") or ""))
                    for turn in (history or ())
                ),
                analysis_snapshot=snapshot_analysis_state(),
                embed_query=lambda text: _embed_query(client, text),
                search_index=_search,
                cross_screen_from=cross_reference.current_screen if cross_reference else None,
                referenced_screens=cross_reference.referenced_screens if cross_reference else (),
            )
        except OpenAIError as exc:
            raise map_openai_error(exc) from exc
        return answer.to_response()
    if route.intent == "out_of_scope":
        return _base_response(
            "その内容は資料に記載がありません。このツールの使い方や分析結果について質問してください。",
            answer_mode=route.intent,
        )

    if (
        _structured_pca_enabled()
        and str(ui_context.get("screen") or "").strip().lower() == "pca"
        and route.intent not in {"manual/how_to", "troubleshooting"}
    ):
        generator = (
            _generate_pca_workflow_answer
            if _langgraph_chat_enabled()
            else generate_pca_structured_answer
        )
        return generator(
            api_key=api_key,
            message=message,
            current_region=ui_context.get("region"),
            history=tuple(history or ()),
        )

    if (
        _structured_impact_enabled()
        and str(ui_context.get("screen") or "").strip().lower() == "impact"
        and route.intent not in {"manual/how_to", "troubleshooting"}
    ):
        return generate_impact_structured_answer(
            api_key=api_key,
            message=message,
            current_region=ui_context.get("region"),
            current_target=ui_context.get("target"),
            history=tuple(history or ()),
        )

    if (
        _structured_twodmap_enabled()
        and str(ui_context.get("screen") or "").strip().lower() == "twodmap"
        and route.intent in {"analysis_interpretation", "unknown"}
    ):
        return generate_twodmap_structured_answer(
            api_key=api_key,
            message=message,
            current_region=ui_context.get("region"),
            current_target=ui_context.get("target"),
            history=tuple(history or ()),
        )

    if screen == "summary" and route.intent in {
        "analysis_interpretation", "comparison", "simulation", "unknown",
    }:
        response = _base_response(
            "まとめ画面のチャットは、現在は各分析結果の読み方の案内にのみ対応しています。"
            "個別の数値は、現状把握・重回帰分析・4象限分析・シミュレーションの各タブで質問してください。",
            answer_mode="summary_unavailable",
        )
        response["caveats"] = ["summary_not_supported"]
        return response

    analysis_pack = None
    if route.intent in {"analysis_interpretation", "comparison", "simulation"}:
        if route.intent == "comparison":
            return _base_response(
                "現在のチャットでは2地域の根拠を同時に検証できないため、地域間比較にはまだ対応していません。",
                answer_mode=route.intent,
            )
        screen = ui_context.get("screen")
        region = ui_context.get("region")
        simulation_result = get_stored_simulation_result() if route.intent == "simulation" else None
        if simulation_result is not None:
            screen = "simulation"
            region = simulation_result.get("region")
        if not screen or not region:
            return _base_response(
                "分析結果を確認するため、対象の画面と地域を選択してからもう一度質問してください。",
                answer_mode=route.intent,
            )
        try:
            analysis_pack = assemble_analysis_context(
                screen,
                region,
                target=(simulation_result or {}).get("target") or ui_context.get("target"),
                simulation_result=simulation_result,
                compare_region=ui_context.get("compare_region"),
            )
        except ValueError as exc:
            response = _base_response(
                f"分析根拠を準備できませんでした。{exc}",
                answer_mode=route.intent,
            )
            response["caveats"] = [str(exc)]
            return response
        if not analysis_pack.facts:
            response = _base_response(
                "対象の分析が未実行のため、結果を説明できません。先に該当する分析を実行してください。",
                answer_mode=route.intent,
            )
            response["context_version"] = analysis_pack.context_version
            return response

    try:
        client = OpenAI(api_key=api_key)
        screen = ui_context.get("screen")
        query_vec = _embed_query(client, expand_query_with_screen(message, screen))
        hits = _search(query_vec, top_k=TOP_K if analysis_pack else MANUAL_TOP_K)

        context = "\n\n".join(
            f"[出典: {c['source']}]\n{c['text']}" for c in hits
        )

        analysis_context = ""
        if analysis_pack is not None:
            pack_data = analysis_pack.to_dict()
            for fact in pack_data["facts"]:
                fact["citation_id"] = evidence_citation_id(fact["provenance"])
            analysis_context = ANALYSIS_PROMPT + json.dumps(
                pack_data, ensure_ascii=False
            )

        messages: list[dict] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
                + context
                + describe_open_screen(screen)
                + analysis_context,
            }
        ]

        for turn in (history or [])[-6:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": message})

        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.2,
        )

        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("チャットボットからの回答が空です。")

        sources = list(dict.fromkeys(c["source"] for c in hits))
        result = _base_response(answer, answer_mode=route.intent, sources=sources)
        if analysis_pack is not None:
            citation_ids = list(dict.fromkeys(_ANALYSIS_CITATION_RE.findall(answer)))
            checked = check_answer(answer, citation_ids, analysis_pack)
            if not checked.passed:
                result["answer"] = (
                    "生成した回答を根拠と照合できなかったため表示を控えました。"
                    "対象や指標を具体的にして、もう一度質問してください。"
                )
                result["caveats"] = [error.code for error in checked.errors]
                return result
            result["citations"] = [
                {
                    "id": citation_id,
                    "label": format_analysis_citation_label(
                        analysis_pack.screen,
                        analysis_pack.region,
                    ),
                }
                for citation_id in citation_ids
            ]
            result["caveats"] = list(
                dict.fromkeys(fact.interpretation_limit for fact in analysis_pack.facts)
            )
            result["context_version"] = analysis_pack.context_version
        return result

    except OpenAIError as exc:
        raise map_openai_error(exc) from exc
