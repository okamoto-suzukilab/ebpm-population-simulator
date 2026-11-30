"""Classify Simulation questions without asking an LLM to choose capabilities."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.chatbot.planner.simulation_change_catalog import (
    ALL_CHANGES,
    SimulationChangeCatalog,
    normalise_question_text,
    resolve_change_targets,
)


BEFORE_PREDICTED = "before_predicted"
BEFORE_ACTUAL = "before_actual"
AFTER = "after"
CHANGED_INPUTS = "changed_inputs"
TOTAL_DELTA = "total_delta"

_BEFORE_TERMS = ("変更前", "before")
_ACTUAL_TERMS = ("実測値", "実績値")
_AFTER_TERMS = ("変更後", "試算値", "after")
_ALL_CHANGES_TERMS = (
    "何を変", "何が変", "説明変数", "主成分", "入力条件", "変更条件",
    "変更内容", "内訳", "個別", "すべての変更", "全ての変更", "全部の変更",
)
_CHANGE_ROLE_TERMS = ("変更した", "どのように変更", "どう変更", "寄与", "効果")
_TOTAL_DELTA_TERMS = (
    "予測変化", "変化量", "どれだけ", "増減", "増え", "減っ", "方向", "差は",
)
_INTERPRETIVE_TERMS = (
    "説明して", "どう解釈", "どういう意味", "解釈", "概要", "注意", "限界"
)
_SCOPE_ONLY = {
    "シミュレーションについて質問したい",
    "シミュレーション結果について質問したい",
    "このシミュレーションについて質問したい",
}


@dataclass(frozen=True, slots=True)
class SimulationAnswerIntent:
    strategy: str
    change_ids: tuple[str, ...]
    requested_roles: tuple[str, ...]
    clarification_code: str | None = None
    candidate_names: tuple[str, ...] = ()

    @property
    def subject_ids(self) -> tuple[str, ...]:
        return self.change_ids


def _without_context(text: str, region: str, target: str) -> str:
    return text.replace(region, "").replace(target, "")


def _unresolved_candidate(text: str) -> tuple[str, ...]:
    match = re.search(
        r"(?:^|[、。\s])([^、。\s]{1,30}?)(?:は|を|が)(?:どのように|どう)?変更",
        text,
    )
    if match is None:
        return ()
    candidate = match.group(1).strip("「」『』")
    generic = {"何", "どれ", "入力条件", "変更条件", "説明変数", "主成分"}
    return (candidate,) if candidate and candidate not in generic else ()


def resolve_simulation_answer_intent(
    question: str,
    *,
    region: str,
    target: str,
    catalog: SimulationChangeCatalog,
) -> SimulationAnswerIntent:
    normalized = normalise_question_text(question)
    compact = normalized.replace(" ", "").rstrip("?？。!！")
    if compact in _SCOPE_ONLY:
        return SimulationAnswerIntent("clarification", (), (), "simulation_scope_only")

    text = _without_context(normalized, region, target)
    resolution = resolve_change_targets(catalog, text)
    if resolution.ambiguous_names:
        return SimulationAnswerIntent(
            "clarification", (), (), "ambiguous_change_target", resolution.ambiguous_names
        )
    if resolution.unknown_names:
        return SimulationAnswerIntent(
            "clarification", (), (), "unknown_change_target", resolution.unknown_names
        )

    roles: list[str] = []
    if any(term in text for term in _BEFORE_TERMS):
        roles.append(BEFORE_PREDICTED)
    if any(term in text for term in _ACTUAL_TERMS):
        roles.append(BEFORE_ACTUAL)
    if any(term in text for term in _AFTER_TERMS):
        roles.append(AFTER)

    generic_change = any(term in text for term in _ALL_CHANGES_TERMS)
    change_role = generic_change or any(term in text for term in _CHANGE_ROLE_TERMS)
    change_ids = resolution.change_ids
    if change_ids:
        roles.append(CHANGED_INPUTS)
    elif generic_change:
        change_ids = (ALL_CHANGES,)
        roles.append(CHANGED_INPUTS)
        roles.append(TOTAL_DELTA)
    elif change_role:
        candidates = _unresolved_candidate(text)
        return SimulationAnswerIntent(
            "clarification",
            (),
            (),
            "unknown_change_target" if candidates else "unresolved_change_target",
            candidates,
        )

    if any(term in text for term in _TOTAL_DELTA_TERMS):
        roles.append(TOTAL_DELTA)

    interpretive = any(term in text for term in _INTERPRETIVE_TERMS)
    if interpretive:
        if roles:
            return SimulationAnswerIntent(
                "interpretive",
                change_ids,
                tuple(dict.fromkeys(roles)),
            )
        return SimulationAnswerIntent(
            "interpretive",
            (ALL_CHANGES,),
            (BEFORE_PREDICTED, BEFORE_ACTUAL, AFTER, CHANGED_INPUTS, TOTAL_DELTA),
        )
    if not roles:
        return SimulationAnswerIntent("unresolved", (), ())
    return SimulationAnswerIntent(
        "factual",
        change_ids,
        tuple(dict.fromkeys(roles)),
    )
