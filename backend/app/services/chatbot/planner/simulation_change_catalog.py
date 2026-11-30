"""Resolve Simulation change mentions to stable, typed identifiers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


ALL_CHANGES = "scope:all"
_PC_RE = re.compile(r"(?i)^PC\s*([1-9]\d*)$")
_COMPONENT_MENTION_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:PC\s*([1-9]\d*)|第\s*([1-9]\d*)\s*主成分|主成分\s*([1-9]\d*))(?!\d)"
)
_WORD_CHAR_CLASS = r"一-龥ァ-ヶーA-Za-z0-9々"
_TRAILING_UNIT_RE = re.compile(r"\s*[\(（][^\(\)（）]{1,12}[\)）]\s*$")


@dataclass(frozen=True, slots=True)
class SimulationChangeTarget:
    change_id: str
    change_type: str
    canonical_name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SimulationChangeCatalog:
    targets: tuple[SimulationChangeTarget, ...]

    @property
    def change_ids(self) -> tuple[str, ...]:
        return tuple(target.change_id for target in self.targets)

    def canonical_names(self, change_ids: Sequence[str] | None = None) -> tuple[str, ...]:
        selected = set(self.change_ids if change_ids is None else change_ids)
        return tuple(
            target.canonical_name for target in self.targets if target.change_id in selected
        )


@dataclass(frozen=True, slots=True)
class ChangeTargetResolution:
    change_ids: tuple[str, ...]
    unknown_names: tuple[str, ...] = ()
    ambiguous_names: tuple[str, ...] = ()

    @property
    def is_resolved(self) -> bool:
        return not self.unknown_names and not self.ambiguous_names


def normalise_question_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip()


def _mapping_records(value: object) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, Mapping))


def build_simulation_change_catalog(
    simulation_result: Mapping[str, Any],
) -> SimulationChangeCatalog:
    targets: list[SimulationChangeTarget] = []
    for record in _mapping_records(simulation_result.get("variable_effects")):
        name = str(record.get("name") or "").strip()
        if name:
            without_unit = _TRAILING_UNIT_RE.sub("", name).strip()
            targets.append(SimulationChangeTarget(
                change_id=f"feature:{name}",
                change_type="feature",
                canonical_name=name,
                aliases=tuple(dict.fromkeys(
                    alias for alias in (name, without_unit) if alias
                )),
            ))
    for record in _mapping_records(simulation_result.get("pc_effects")):
        pc = normalise_question_text(str(record.get("pc") or ""))
        match = _PC_RE.fullmatch(pc)
        if match is None:
            continue
        number = int(match.group(1))
        label = str(record.get("label") or "").strip()
        canonical = f"PC{number}"
        aliases = tuple(dict.fromkeys(
            value for value in (
                canonical,
                f"第{number}主成分",
                f"主成分{number}",
                label,
            ) if value
        ))
        targets.append(SimulationChangeTarget(
            change_id=f"component:{number}",
            change_type="component",
            canonical_name=canonical,
            aliases=aliases,
        ))
    return SimulationChangeCatalog(tuple(targets))


def _alias_spans(text: str, alias: str) -> tuple[tuple[int, int], ...]:
    escaped = re.escape(normalise_question_text(alias))
    pattern = re.compile(
        rf"(?<![{_WORD_CHAR_CLASS}]){escaped}(?![{_WORD_CHAR_CLASS}])",
        re.IGNORECASE,
    )
    return tuple((match.start(), match.end()) for match in pattern.finditer(text))


def resolve_change_targets(
    catalog: SimulationChangeCatalog,
    normalized_question: str,
) -> ChangeTargetResolution:
    text = normalise_question_text(normalized_question)
    aliases: dict[str, list[SimulationChangeTarget]] = {}
    for target in catalog.targets:
        for alias in target.aliases:
            aliases.setdefault(normalise_question_text(alias).lower(), []).append(target)

    occupied: list[tuple[int, int]] = []
    resolved: list[str] = []
    ambiguous: list[str] = []
    unknown: list[str] = []
    for alias_key, targets in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
        for start, end in _alias_spans(text, alias_key):
            if any(start < used_end and used_start < end for used_start, used_end in occupied):
                continue
            occupied.append((start, end))
            if len({target.change_id for target in targets}) > 1:
                ambiguous.append(text[start:end])
            else:
                resolved.append(targets[0].change_id)

    # Component notation is parsed independently so PC1 never aliases PC11.
    available_components = {
        int(target.change_id.split(":", 1)[1]): target.change_id
        for target in catalog.targets
        if target.change_type == "component"
    }
    for match in _COMPONENT_MENTION_RE.finditer(text):
        number = int(next(group for group in match.groups() if group is not None))
        change_id = available_components.get(number)
        if change_id is not None:
            resolved.append(change_id)
        else:
            unknown.append(match.group(0))

    word_pattern = re.compile(rf"[{_WORD_CHAR_CLASS}]+", re.IGNORECASE)
    for alias_key in aliases:
        for match in re.finditer(re.escape(alias_key), text, re.IGNORECASE):
            containing = next(
                (
                    word.group(0)
                    for word in word_pattern.finditer(text)
                    if word.start() <= match.start() and match.end() <= word.end()
                ),
                None,
            )
            if containing is not None and containing.lower() != alias_key:
                unknown.append(containing)

    catalog_order = {change_id: index for index, change_id in enumerate(catalog.change_ids)}
    unique_ids = tuple(sorted(set(resolved), key=catalog_order.__getitem__))
    return ChangeTargetResolution(
        change_ids=unique_ids,
        unknown_names=tuple(dict.fromkeys(unknown)),
        ambiguous_names=tuple(dict.fromkeys(ambiguous)),
    )
