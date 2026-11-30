from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

from app.services.chatbot import chat
from app.services.chatbot.router import route_intent
from app.services.llm.model_policy import ModelPolicy, PolicySelection, resolve_policy
from evals.chatbot.metrics import (
    evaluate_answer,
    mean_applicable,
    recall_at_k,
    reciprocal_rank,
    summarize_answer_runs,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "cases.json"
DEFAULT_OUTPUT = HERE / "reports" / "latest.json"


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        cases = json.load(handle)
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("評価ケースの id が重複しています。")
    return cases


def retrieve(client: OpenAI, question: str, top_k: int) -> tuple[list[dict], int | None]:
    response = client.embeddings.create(model=chat.EMBED_MODEL, input=question)
    vector = np.asarray(response.data[0].embedding, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm

    hits = chat._search(vector, top_k)
    usage = getattr(response, "usage", None)
    return hits, getattr(usage, "total_tokens", None)


def generate(
    client: OpenAI, question: str, hits: list[dict], selection: PolicySelection
) -> tuple[str, dict]:
    context = "\n\n".join(f"[出典: {hit['source']}]\n{hit['text']}" for hit in hits)
    response = client.chat.completions.create(
        model=selection.model,
        messages=[
            {"role": "system", "content": chat.SYSTEM_PROMPT + context},
            {"role": "user", "content": question},
        ],
        max_tokens=min(chat.MAX_TOKENS, selection.max_output_tokens),
        temperature=0.2,
    )
    usage = response.usage
    return (response.choices[0].message.content or "").strip(), {
        "prompt": getattr(usage, "prompt_tokens", None),
        "completion": getattr(usage, "completion_tokens", None),
        "total": getattr(usage, "total_tokens", None),
    }


def run(
    cases: list[dict],
    api_key: str,
    top_k: int,
    with_answers: bool,
    *,
    selection: PolicySelection | None = None,
    pricing: dict | None = None,
) -> dict:
    selection = selection or resolve_policy(None)
    client = OpenAI(api_key=api_key)
    results = []
    for case in cases:
        ui_context = case.get("ui_context") or {}
        route = route_intent(case["question"], ui_context.get("screen"))
        started = time.perf_counter()
        hits, embedding_tokens = retrieve(client, case["question"], top_k)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 1)
        sources = [hit["source"] for hit in hits]
        item = {
            "id": case["id"],
            "route": {
                "intent": route.intent,
                "required_evidence": list(route.required_evidence),
                "needs_clarification": route.needs_clarification,
            },
            "retrieval": {
                "sources": sources,
                "scores": [round(hit["similarity"], 6) for hit in hits],
                "recall_at_k": recall_at_k(case.get("expected_sources", []), sources),
                "reciprocal_rank": reciprocal_rank(case.get("expected_sources", []), sources),
                "latency_ms": retrieval_ms,
                "embedding_tokens": embedding_tokens,
            },
        }
        if with_answers:
            answer_started = time.perf_counter()
            answer, tokens = generate(client, case["question"], hits, selection)
            answer_ms = round((time.perf_counter() - answer_started) * 1000, 1)
            item["answer"] = {
                "text": answer,
                "answer_mode": route.intent,
                "evaluation": evaluate_answer(answer, sources, case),
                "latency_ms": answer_ms,
                "tokens": tokens,
            }
        results.append(item)

    recalls = [item["retrieval"]["recall_at_k"] for item in results]
    ranks = [item["retrieval"]["reciprocal_rank"] for item in results]
    summary = {
        "case_count": len(results),
        "retrieval_recall_at_k": mean_applicable(recalls),
        "retrieval_mrr": mean_applicable(ranks),
        "mean_retrieval_latency_ms": mean(item["retrieval"]["latency_ms"] for item in results),
    }
    if with_answers:
        answer_summary = summarize_answer_runs(results, pricing)
        summary["answer_pass_rate"] = answer_summary["quality_pass_rate"]
        summary["mean_answer_latency_ms"] = answer_summary["latency_ms"]["mean"]
        summary["answer_metrics"] = answer_summary

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "embedding_model": chat.EMBED_MODEL,
            "model_policy": selection.policy.value if with_answers else None,
            "chat_model": selection.model if with_answers else None,
            "model_policy_feature_enabled": selection.enabled,
            "top_k": top_k,
            "with_answers": with_answers,
        },
        "summary": summary,
        "results": results,
    }


def mean(values) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="現行チャットボットの品質基準値を測定します。")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=chat.TOP_K)
    parser.add_argument("--with-answers", action="store_true")
    parser.add_argument("--policy", choices=[item.value for item in ModelPolicy], default="fast")
    parser.add_argument(
        "--pricing-config",
        type=Path,
        help="モデル別単価(JSON)。値は input/output_usd_per_million_tokens。",
    )
    args = parser.parse_args()

    load_dotenv(HERE.parents[1] / ".env")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        parser.error("環境変数 OPENAI_API_KEY を設定してください。")
    if args.top_k < 1:
        parser.error("--top-k は1以上を指定してください。")

    selection = resolve_policy(args.policy)
    pricing = None
    if args.pricing_config:
        pricing_by_model = json.loads(args.pricing_config.read_text(encoding="utf-8"))
        pricing = pricing_by_model.get(selection.model)
    report = run(
        load_cases(args.cases),
        api_key,
        args.top_k,
        args.with_answers,
        selection=selection,
        pricing=pricing,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"レポート: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
