"""Recalculate numeric evaluation references from the registered public fixture."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from app.services.analysis.impact import run_impact_from_pca
from app.services.analysis.pca import run_pca
from app.services.analysis.simulation import run_simulation

HERE = Path(__file__).resolve().parent
FIXTURE_DIR = HERE / "fixture"
REQUIRED_SHEETS = frozenset({"人口関係データ", "想定される原因", "人口ピラミッド"})


def _finite(value: object) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("expected value is not finite")
    return result


def build_values(workbook: Path, *, n_components: int = 3) -> dict[str, object]:
    """Use the product's analysis functions, never hand-enter numeric answers."""
    resolved = workbook.resolve(strict=True)
    if resolved.parent != FIXTURE_DIR.resolve() or resolved.suffix.lower() != ".xlsx":
        raise ValueError("workbook must be a registered fixture/*.xlsx file")
    sheets = pd.read_excel(resolved, sheet_name=None)
    missing = REQUIRED_SHEETS - set(sheets)
    if missing:
        raise ValueError(f"required sheets are missing: {sorted(missing)}")
    pca = run_pca(sheets["想定される原因"])
    if not 1 <= n_components <= len(pca["explained_variance_ratio"]):
        raise ValueError("invalid component count")
    impact = run_impact_from_pca(
        pca, sheets["人口関係データ"], n_components, sheets["人口ピラミッド"],
    )
    values: dict[str, object] = {
        "pca.n_samples": pca["n_samples"],
        "pca.n_features": pca["n_features"],
        "impact.n_components": n_components,
    }
    for index, ratio in enumerate(pca["explained_variance_ratio"], start=1):
        values[f"pca.explained_variance_ratio.PC{index}"] = _finite(ratio)
    for region, scores in zip(pca["regions"], pca["scores"], strict=True):
        for index, score in enumerate(scores[:n_components], start=1):
            values[f"pca.region_score.{region}.PC{index}"] = _finite(score)
    for target, result in sorted(impact["targets"].items()):
        values[f"impact.{target}.adj_r_squared"] = _finite(result["adj_r_squared"])
        for component, coefficient in sorted(result["coefficients"].items()):
            values[f"impact.{target}.coefficient.{component}"] = _finite(coefficient)
    request = SimpleNamespace(
        region="水戸市", target="転入率", variable_changes=[],
        pc_changes=[SimpleNamespace(pc="PC1", mode="deviation", value=10.0)],
    )
    simulation = run_simulation(pca, impact, sheets["想定される原因"], request)
    values["simulation.転入率.水戸市.before"] = _finite(simulation["baseline"]["predicted"])
    values["simulation.転入率.水戸市.after"] = _finite(simulation["after"])
    values["simulation.転入率.水戸市.delta"] = _finite(simulation["delta"])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "expected_values.json")
    args = parser.parse_args()
    values = build_values(args.workbook, n_components=args.n_components)
    if values != build_values(args.workbook, n_components=args.n_components):
        raise ValueError("analysis output is not deterministic")
    args.output.write_text(
        json.dumps(values, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
