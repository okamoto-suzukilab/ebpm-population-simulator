"""Normalise the candidate blocks the frontend sends with a chat question."""

from __future__ import annotations

MAX_CANDIDATE_BLOCKS = 3
MAX_BLOCK_ID_LENGTH = 64
MAX_BLOCK_NAME_LENGTH = 60
MAX_CONDITIONS_PER_BLOCK = 6
MAX_CONDITION_KEY_LENGTH = 30
MAX_CONDITION_VALUE_LENGTH = 60
CANDIDATE_REASONS = frozenset({"operated", "visible"})


def _trim_text(value: object, max_length: int) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip()[:max_length] or None


def _normalize_conditions(raw_conditions: object) -> dict[str, str]:
    if not isinstance(raw_conditions, dict):
        return {}
    conditions: dict[str, str] = {}
    for key, value in raw_conditions.items():
        key = _trim_text(key, MAX_CONDITION_KEY_LENGTH)
        if key is None or not isinstance(value, str):
            continue
        conditions[key] = value.strip()[:MAX_CONDITION_VALUE_LENGTH]
        if len(conditions) == MAX_CONDITIONS_PER_BLOCK:
            break
    return conditions


def _normalize_block(raw_block: object) -> dict[str, object] | None:
    if not isinstance(raw_block, dict):
        return None
    block_id = _trim_text(raw_block.get("id"), MAX_BLOCK_ID_LENGTH)
    name = _trim_text(raw_block.get("name"), MAX_BLOCK_NAME_LENGTH)
    reason = raw_block.get("reason")
    if block_id is None or name is None or not isinstance(reason, str) or reason not in CANDIDATE_REASONS:
        return None
    return {"id": block_id, "name": name,
            "conditions": _normalize_conditions(raw_block.get("conditions")), "reason": reason}


def normalize_candidate_blocks(raw_blocks: object) -> list[dict[str, object]]:
    # 注目候補は手がかりにすぎず、壊れていても画面全体を対象に答えられるため、
    # 不正な値でリクエストを拒否しない（Issue #166）。
    if not isinstance(raw_blocks, list):
        return []
    normalized_blocks: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for raw_block in raw_blocks:
        block = _normalize_block(raw_block)
        if block is None or block["id"] in seen_ids:
            continue
        seen_ids.add(block["id"])
        normalized_blocks.append(block)
        if len(normalized_blocks) == MAX_CANDIDATE_BLOCKS:
            break
    return normalized_blocks


def normalize_candidate_blocks_tied(value: object, blocks: list[dict[str, object]]) -> bool:
    return value is True and len(blocks) >= 2


BLOCK_TOOL_HINTS: dict[str, tuple[str, ...]] = {
    'pca.component_labels': ('get_pca_screen_summary',),
    'pca.contribution_chart': ('get_pca_component_details',),
    'pca.contribution_table': ('get_pca_component_details',),
    'pca.mixing_ratio': ('get_pca_top_features',),
    'pca.deviation_comparison': ('get_pca_region_scores',),
    'impact.adjusted_r_squared': ('get_impact_target_summary',),
    'impact.gap': ('get_impact_fit_gap',),
    'impact.pc_coefficients': ('get_impact_component_coefficients',),
    'impact.pca_result': ('get_impact_target_summary',),
    'impact.scatter': ('search_manual', 'get_impact_feature_detail'),
    'impact.feature_coefficients': ('get_impact_top_coefficients',),
    'overview.cause_features': ('get_overview_cause_features',),
    'overview.deviation_radar': ('get_overview_metric_summary',),
    'overview.feature_ranking': ('get_overview_feature_ranking',),
    'overview.metric_table': ('get_overview_metric_summary',),
    'overview.population_pyramid': ('get_overview_population_pyramid',),
    'overview.prefecture_outflow': ('get_overview_migration',),
    'simulation.before_after': ('get_simulation_before_after',),
    'simulation.decomposition': ('get_simulation_changed_inputs',),
    'simulation.factor_effects': ('get_simulation_changed_inputs',),
    'simulation.variable_changes': ('get_simulation_changed_inputs',),
    'twodmap.feature_ranking': ('get_twodmap_axis_summary', 'get_twodmap_quadrant_points'),
    'twodmap.quadrant_chart': ('get_twodmap_axis_summary', 'get_twodmap_quadrant_points'),
}
