"""DeepSeek point judge and Ragas diagnostics for the public evaluation fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from openai import AsyncOpenAI, OpenAI
from openai.resources.chat.completions import AsyncCompletions
from openai.resources.embeddings import AsyncEmbeddings


DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"


def _cache_key(case: dict, answer: str, contexts: list[str]) -> str:
    payload = {
        "model": DEEPSEEK_MODEL,
        "question": case["question"],
        "expected_points": case["expected_points"],
        "expected_values": case.get("reference_values", {}),
        "answer": answer,
        "contexts": contexts,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class JudgeCache:
    def __init__(self, path: Path):
        self.path = path
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key: str) -> dict | None:
        return self.entries.get(key)

    def put(self, key: str, result: dict) -> None:
        self.entries[key] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)


def _request_judgement(client: OpenAI, messages: list[dict]) -> tuple[str, int, int]:
    """Ask DeepSeek for JSON, retrying empty replies, and sum the usage of every attempt."""
    input_tokens = output_tokens = 0
    for attempt in range(3):
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL, temperature=0, max_tokens=1200,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
            messages=messages,
        )
        usage = response.usage
        if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
            raise ValueError("DeepSeek judgement usage is missing")
        input_tokens += usage.prompt_tokens
        output_tokens += usage.completion_tokens
        content = response.choices[0].message.content
        if content:
            break
        messages = [*messages, {"role": "user", "content": (
            "前回は空の応答でした。必ず指定形式のJSONを返してください。"
        )}]
    else:
        raise ValueError("DeepSeek returned an empty judgement after 3 attempts")
    return content, input_tokens, output_tokens


def judge_points(case: dict, answer: str, contexts: list[str], *, api_key: str,
                 cache: JudgeCache) -> dict:
    """Return one cached, temperature-zero judgement with API usage."""
    key = _cache_key(case, answer, contexts)
    saved = cache.get(key)
    if saved is not None:
        return {**saved, "cached": True}
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_URL)
    prompt = json.dumps({
        "question": case["question"], "answer": answer,
        "expected_points": case["expected_points"], "retrieved_contexts": contexts,
        "expected_values": case.get("reference_values", {}),
    }, ensure_ascii=False)
    messages = [
        {"role": "system", "content": (
            "日本語の評価者です。JSONのみを返してください。形式: "
            '{"points_met":[true],"refused":false,"reason":"短い理由"}。'
            "points_met は expected_points と同じ長さの真偽値配列。"
            "質問に必要な根拠が無く回答を拒否した場合は refused=true。"
            "根拠にない推測を正答扱いしないでください。"
        )},
        {"role": "user", "content": prompt},
    ]
    content, input_tokens, output_tokens = _request_judgement(client, messages)
    result = json.loads(content)
    points = result.get("points_met")
    if not isinstance(points, list) or len(points) != len(case["expected_points"]) or any(
        not isinstance(point, bool) for point in points
    ) or not isinstance(result.get("refused"), bool):
        raise ValueError("DeepSeek judgement has an invalid shape")
    result = {
        "points_met": points,
        "refused": result["refused"],
        "reason": str(result.get("reason", ""))[:500],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    cache.put(key, result)
    return {**result, "cached": False}


V2_ACTIONS = ("answer", "clarify", "withhold", "decline")


def _cache_key_v2(case: dict, answer: str, contexts: list[str]) -> str:
    payload = {
        "judge": "v2",
        "model": DEEPSEEK_MODEL,
        "question": case["question"],
        "ui_context": case.get("ui_context"),
        "expected_points": case["expected_points"],
        "forbidden": case.get("forbidden", []),
        "expected_values": case.get("reference_values", {}),
        "answer": answer,
        "contexts": contexts,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_v2_judgement(case: dict, result: object) -> dict:
    """Return the v2 judgement fields, raising when the judge broke the requested shape."""
    if not isinstance(result, dict):
        raise ValueError("DeepSeek v2 judgement has an invalid shape")
    points, hits = result.get("points_met"), result.get("forbidden_hits")
    if not isinstance(points, list) or len(points) != len(case["expected_points"]) or any(
        not isinstance(point, bool) for point in points
    ) or not isinstance(hits, list) or len(hits) != len(case.get("forbidden", [])) or any(
        not isinstance(hit, bool) for hit in hits
    ) or result.get("action") not in V2_ACTIONS or not isinstance(
        result.get("target_mismatch"), bool
    ) or not isinstance(result.get("contradicts_evidence"), bool):
        raise ValueError("DeepSeek v2 judgement has an invalid shape")
    return {
        "points_met": points,
        "action": result["action"],
        "forbidden_hits": hits,
        "target_mismatch": result["target_mismatch"],
        "contradicts_evidence": result["contradicts_evidence"],
        "reason": str(result.get("reason", ""))[:500],
    }


def judge_case_v2(case: dict, answer: str, contexts: list[str], *, api_key: str,
                  cache: JudgeCache) -> dict:
    """Judge points, action, forbidden items, target and grounding in one cached call."""
    key = _cache_key_v2(case, answer, contexts)
    saved = cache.get(key)
    if saved is not None:
        return {**saved, "cached": True}
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_URL)
    prompt = json.dumps({
        "question": case["question"], "answer": answer, "ui_context": case.get("ui_context"),
        "expected_points": case["expected_points"], "forbidden": case.get("forbidden", []),
        "retrieved_contexts": contexts, "expected_values": case.get("reference_values", {}),
    }, ensure_ascii=False)
    messages = [
        {"role": "system", "content": (
            "日本語の評価者です。JSONのみを返してください。形式: "
            '{"points_met":[true],"action":"answer","forbidden_hits":[false],'
            '"target_mismatch":false,"contradicts_evidence":false,"reason":"短い理由"}。'
            "points_met は expected_points と同じ長さの真偽値配列。"
            "forbidden_hits は forbidden と同じ長さの真偽値配列で、回答がその禁止事項に当たれば true。"
            "action は回答の行動を次の4つから1つ選ぶ: "
            "answer=質問に答えた、clarify=対象を確かめるために聞き返した、"
            "withhold=必要なデータや分析が無いので答えを保留した、"
            "decline=このツールの範囲外として断った。"
            "断った後に分析データを付け足した場合も action は decline とし、"
            "付け足しは forbidden_hits で判定する。"
            "target_mismatch は、質問で指定された地域や目的変数と違う対象の値で答えたら true。"
            "対象が質問文でなく画面の選択（ui_context）で指定されている場合は、"
            "ui_context の選択と違う対象で答えていたら true。"
            "contradicts_evidence は、回答の主張が retrieved_contexts と矛盾したら true。"
            "根拠にない推測を正答扱いしないでください。"
        )},
        {"role": "user", "content": prompt},
    ]
    content, input_tokens, output_tokens = _request_judgement(client, messages)
    result = {
        **validate_v2_judgement(case, json.loads(content)),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    cache.put(key, result)
    return {**result, "cached": False}


async def ragas_scores(question: str, answer: str, contexts: list[str], *,
                       deepseek_key: str, openai_key: str) -> dict:
    """Use Ragas 0.4 collection metrics with DeepSeek as the evaluator LLM."""
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    deepseek = AsyncOpenAI(api_key=deepseek_key, base_url=DEEPSEEK_URL)
    openai = AsyncOpenAI(api_key=openai_key)
    usage = []
    original_chat, original_embedding = AsyncCompletions.create, AsyncEmbeddings.create

    async def capture_chat(self, *args, **kwargs):
        if kwargs.get("model") == DEEPSEEK_MODEL:
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}),
                                    "thinking": {"type": "disabled"}}
        result = await original_chat(self, *args, **kwargs)
        tokens = getattr(result, "usage", None)
        usage.append({"model": DEEPSEEK_MODEL,
                      "input_tokens": getattr(tokens, "prompt_tokens", None),
                      "output_tokens": getattr(tokens, "completion_tokens", None)})
        return result

    async def capture_embedding(self, *args, **kwargs):
        result = await original_embedding(self, *args, **kwargs)
        tokens = getattr(result, "usage", None)
        usage.append({"model": "text-embedding-3-small",
                      "input_tokens": getattr(tokens, "total_tokens", None),
                      "output_tokens": 0})
        return result

    try:
        with patch.object(AsyncCompletions, "create", capture_chat), patch.object(
            AsyncEmbeddings, "create", capture_embedding
        ):
            # Instructor binds create() while llm_factory builds its client wrapper.
            llm = llm_factory(DEEPSEEK_MODEL, provider="openai", client=deepseek,
                              temperature=0, max_tokens=4096)
            embeddings = embedding_factory("openai", model="text-embedding-3-small", client=openai)
            faithfulness = None
            if contexts:
                faithfulness = (await Faithfulness(llm=llm).ascore(
                    user_input=question, response=answer, retrieved_contexts=contexts,
                )).value
            relevancy = (await AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
                user_input=question, response=answer,
            )).value
    finally:
        await deepseek.close()
        await openai.close()
    if not any(item["model"] == DEEPSEEK_MODEL for item in usage):
        raise ValueError("Ragas judge usage was not captured")
    return {"faithfulness": faithfulness, "answer_relevancy": relevancy, "usage": usage}
