"""Deterministic validation for answers grounded in analysis evidence."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from numbers import Real
from typing import Iterable, Sequence

from app.services.chatbot.evidence import AnalysisEvidencePack


_NUMBER_RE = re.compile(
    r"(?<![A-Za-z\d.])([+\-\u2212]?\d[\d,]*(?:\.\d+)?)(\s*%)?(?![A-Za-z\d.])"
)
_NO_EVIDENCE_MESSAGES = ("資料に記載がありません", "分析未実行")


@dataclass(frozen=True, slots=True)
class CheckerError:
    """One machine-readable validation failure."""

    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class CheckerResult:
    """Immutable checker result suitable for branching and serialisation."""

    passed: bool
    errors: tuple[CheckerError, ...]

    def __post_init__(self) -> None:
        if self.passed == bool(self.errors):
            raise ValueError("passed must be true exactly when errors is empty")

    def to_dict(self) -> dict:
        return {
            "pass": self.passed,
            "errors": [
                {"code": error.code, "detail": error.detail} for error in self.errors
            ],
        }


def evidence_citation_id(provenance: str) -> str:
    """Return the canonical citation ID for an analysis fact."""

    return f"analysis:{provenance}"


def _is_safe_no_evidence_answer(answer: str, pack: AnalysisEvidencePack) -> bool:
    return not pack.facts and any(message in answer for message in _NO_EVIDENCE_MESSAGES)


def _numeric_facts(pack: AnalysisEvidencePack) -> tuple[tuple[float, str], ...]:
    return tuple(
        (float(fact.value), fact.unit)
        for fact in pack.facts
        if isinstance(fact.value, Real) and not isinstance(fact.value, bool)
    )


def _rounding_matches(mentioned: float, evidence: float, decimals: int) -> bool:
    tolerance = 0.5 * (10 ** -decimals) + 1e-12
    return math.isclose(mentioned, evidence, rel_tol=0.0, abs_tol=tolerance)


def _number_is_grounded(token: str, percent: bool, evidence_values: Iterable[tuple[float, str]]) -> bool:
    normalised = token.replace(",", "").replace("\u2212", "-")
    mentioned = float(normalised)
    decimals = len(normalised.rsplit(".", 1)[1]) if "." in normalised else 0
    for value, unit in evidence_values:
        percent_convertible = "1.0 = 100%" in unit
        candidates = (value * 100.0, value) if percent and percent_convertible else (value,)
        if any(_rounding_matches(mentioned, candidate, decimals) for candidate in candidates):
            return True
    return False


def _has_prohibited_causal_claim(answer: str) -> bool:
    # Explicit negations and cautions are permitted; only affirmative claims fail.
    for match in re.finditer(r"が原因", answer):
        suffix = answer[match.end() : match.end() + 8]
        if not re.match(r"(?:で|と)?は?(?:ない|ありません)", suffix):
            return True
    if re.search(r"(?:すれば|すると|によって)\s*必ず(?:改善|向上|増加|減少|解決)", answer):
        return True
    if re.search(r"因果関係(?:がある|を示す|が認められる)", answer):
        return True
    return False


def check_answer(
    answer: str,
    citation_ids: Sequence[str],
    evidence_pack: AnalysisEvidencePack,
) -> CheckerResult:
    """Validate citations, numbers, and unsafe causal claims without side effects."""

    errors: list[CheckerError] = []
    known_ids = {evidence_citation_id(fact.provenance) for fact in evidence_pack.facts}
    for citation_id in dict.fromkeys(citation_ids):
        if citation_id not in known_ids:
            errors.append(CheckerError("unknown_citation", citation_id))

    safe_empty = _is_safe_no_evidence_answer(answer, evidence_pack)
    if not safe_empty:
        evidence_values = _numeric_facts(evidence_pack)
        for match in _NUMBER_RE.finditer(answer):
            token, percent_token = match.groups()
            prefix = answer[max(0, match.start() - 2) : match.start()]
            suffix_text = answer[match.end() :].lstrip()
            if prefix.endswith("第") and suffix_text.startswith(("主成分", "段階")):
                continue
            if suffix_text.startswith(("象限", "段階", "件", "つ", "位", "年")):
                continue
            if not _number_is_grounded(token, bool(percent_token), evidence_values):
                suffix = "%" if percent_token else ""
                errors.append(CheckerError("ungrounded_number", f"{token}{suffix}"))

    if _has_prohibited_causal_claim(answer):
        errors.append(CheckerError("prohibited_causal_claim", "causal claim is not supported"))

    return CheckerResult(passed=not errors, errors=tuple(errors))
