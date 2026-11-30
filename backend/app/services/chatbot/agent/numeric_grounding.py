"""Detect answer numbers not present in the question or captured evidence."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

NUMBER = re.compile(r"(?<![A-Za-z\d_.])[-+]?\d[\d,]*(?:\.\d+)?\s*%?(?![A-Za-z\d_.])")


def numbers(text: str) -> list[float]:
    normalized = unicodedata.normalize("NFKC", text)
    values = []
    for match in NUMBER.finditer(normalized):
        raw = match.group().replace(",", "").strip()
        try:
            values.append(float(raw.rstrip("%")) / (100 if raw.endswith("%") else 1))
        except ValueError:
            continue
    return values


def unsupported_numbers(answer: str, evidence: Iterable[str], question: str = "") -> list[float]:
    """Preserve S2's rounding and percentage rules for direct score comparison."""
    supported = numbers(question)
    for item in evidence:
        supported.extend(numbers(item))
    missing = []
    for value in numbers(answer):
        if not any(
            abs(value - candidate) <= max(0.0005, abs(candidate) * 0.005)
            or abs(value - candidate * 100) <= max(0.5, abs(candidate) * 0.5)
            or abs(value * 100 - candidate) <= max(0.5, abs(candidate) * 0.5)
            for candidate in supported
        ):
            missing.append(value)
    return missing
