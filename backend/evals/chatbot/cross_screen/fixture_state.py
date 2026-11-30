"""Recreate each evaluation case's analysis stage from the registered workbook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from app.services.analysis.impact import run_impact_from_pca
from app.services.analysis.pca import run_pca
from app.services.analysis.simulation import run_simulation
from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.context import current_context_version
from app.services import data_processor as state


HERE = Path(__file__).resolve().parent
WORKBOOK = HERE / "fixture" / "読み込みデータ_最新版.xlsx"
STAGES = ("none", "data", "pca", "impact", "simulation")


@dataclass
class FixtureState:
    sheets: dict[str, pd.DataFrame]
    pca: dict
    impact: dict

    @classmethod
    def load(cls, workbook: Path = WORKBOOK) -> "FixtureState":
        if workbook.resolve(strict=True) != WORKBOOK.resolve(strict=True):
            raise ValueError("only the registered evaluation workbook may be loaded")
        sheets = pd.read_excel(workbook, sheet_name=None)
        pca = run_pca(sheets["想定される原因"])
        pca["source_sheet"] = "想定される原因"
        # 重回帰は保存済みラベルを読むので、使い捨てのセッションで計算する。
        with use_session(session_state_store.create_session()):
            impact = run_impact_from_pca(pca, sheets["人口関係データ"], 3,
                                         sheets["人口ピラミッド"])
        return cls(sheets, pca, impact)

    def apply(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown fixture stage: {stage}")
        state.clear_analysis_state()
        if stage == "none":
            return
        state.store_sheets(self.sheets)
        if stage == "data":
            return
        state.store_pca_result(self.pca)
        state.store_pca_components_count(3)
        if stage == "pca":
            return
        state.store_impact_result(self.impact)
        if stage == "impact":
            return
        request = SimpleNamespace(
            region="水戸市", target="転入率", variable_changes=[],
            pc_changes=[SimpleNamespace(pc="PC1", mode="deviation", value=10.0)],
        )
        result = run_simulation(self.pca, self.impact, self.sheets["想定される原因"], request)
        result["context_version"] = current_context_version()
        state.store_simulation_result(result)
