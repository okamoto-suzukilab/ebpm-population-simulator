"""OpenAI tool schemas and snapshot-bound capability dispatch."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from app.services.analysis.twodmap import build_twodmap_dataset
from app.services.chatbot.agent.analysis_state_tool import describe_analysis_state
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.impact_capabilities import build_impact_capability_handlers
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.pca_capabilities import build_pca_capability_handlers
from app.services.chatbot.planner.simulation_capabilities import build_simulation_capability_handlers
from app.services.chatbot.planner.summary_capabilities import build_summary_capability_handlers
from app.services.chatbot.planner.twodmap_capabilities import build_twodmap_capability_handlers
from app.services.chatbot.summary_sources import build_summary_sources

_EXCLUDED = {"get_pca_interpretation_guidance"}
_EXCLUDED.update(name for name in DEFAULT_CAPABILITY_REGISTRY.names() if name.startswith("request_") and name.endswith("_clarification"))
_ARRAY_ARGUMENTS = {"aspects", "simulation_change", "features"}
_INTEGER_ARGUMENTS = {"component", "limit"}


def build_tool_definitions() -> list[dict[str, Any]]:
    """Derive public tool schemas from the existing capability contract."""
    definitions: list[dict[str, Any]] = []
    for name in DEFAULT_CAPABILITY_REGISTRY.names():
        if name in _EXCLUDED:
            continue
        spec = DEFAULT_CAPABILITY_REGISTRY.get(name)
        assert spec is not None
        arguments = spec.required_arguments + spec.optional_arguments
        properties = {
            arg: ({"type": "integer", "minimum": 1, **({"maximum": 10} if arg == "limit" else {})} if arg in _INTEGER_ARGUMENTS else
                  {"type": "array", "items": {"type": "string"}, "maxItems": 20} if arg in _ARRAY_ARGUMENTS else
                  {"type": "string"})
            for arg in arguments
        }
        if "simulation_change" in properties:
            properties["simulation_change"]["description"] = '全変更は ["scope:all"] を指定する。空配列は不可。'
        definitions.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"{spec.description} 制約: {' '.join(spec.limitations)}",
                "parameters": {
                    "type": "object", "properties": properties,
                    "required": list(spec.required_arguments), "additionalProperties": False,
                },
            },
        })
    for name, description, properties, required in (
        ("describe_analysis_state", "現在の画面、対象、データと分析の実行状況を確認する。", {}, []),
        ("search_manual", "操作方法や分析の一般的な読み方をマニュアルから検索する。",
         {"query": {"type": "string"}}, ["query"]),
    ):
        definitions.append({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False},
        }})
    return definitions


class ToolDispatcher:
    """Bind a single captured state and build each screen's handlers on demand."""

    def __init__(
        self,
        snapshot: AnalysisSnapshot,
        ui_context: Mapping[str, Any],
        *,
        simulation_result: Mapping[str, Any] | None,
        sheet_names: tuple[str, ...] = (),
        migration_sheet: pd.DataFrame | None = None,
        pyramid_sheet: pd.DataFrame | None = None,
        manual_search: Callable[[str], list[dict[str, str]]] | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.ui_context = dict(ui_context)
        self.simulation_result = simulation_result
        self.sheet_names = sheet_names
        self.migration_sheet = migration_sheet
        self.pyramid_sheet = pyramid_sheet
        self.manual_search = manual_search
        self._handlers: dict[str, Mapping[str, Callable]] = {}

    def _for_screen(self, screen: str) -> Mapping[str, Callable]:
        if screen in self._handlers:
            return self._handlers[screen]
        state = self.snapshot
        region = self.ui_context.get("region")
        target = self.ui_context.get("target")
        if screen == "pca":
            if state.pca_result is None:
                raise ValueError("主成分分析が未実行です。")
            handlers = build_pca_capability_handlers(state.pca_result, selected_count=state.pca_components_count,
                                                     labels=state.pca_labels)
        elif screen == "impact":
            if state.impact_result is None:
                raise ValueError("重回帰分析が未実行です。")
            handlers = build_impact_capability_handlers(state.impact_result)
        elif screen == "overview":
            if state.dataframe is None:
                raise ValueError("データが未読込です。")
            handlers = build_overview_capability_handlers(
                state.dataframe, sheet_names=self.sheet_names,
                is_pca_ready=state.pca_result is not None, is_impact_ready=state.impact_result is not None,
                migration_sheet=self.migration_sheet,
                cause_dataframe=state.cause_dataframe,
                pyramid_sheet=self.pyramid_sheet,
                reject_unknown_metrics=True,
            )
        elif screen == "twodmap":
            if state.impact_result is None or state.cause_dataframe is None:
                raise ValueError("4象限分析に必要な重回帰分析または説明変数データがありません。")
            if not isinstance(region, str) or not region or not isinstance(target, str) or not target:
                raise ValueError("地域と目的変数を選択してください。")
            dataset = build_twodmap_dataset(state.impact_result, state.cause_dataframe, region,
                                            pca_result=state.pca_result, target=target)
            handlers = build_twodmap_capability_handlers(dataset)
        elif screen == "simulation":
            if self.simulation_result is None:
                raise ValueError("シミュレーションが未実行です。")
            if self.simulation_result.get("context_version") != context_version_for_snapshot(state):
                raise ValueError("シミュレーション結果が現在のデータと一致しません。再実行してください。")
            handlers = build_simulation_capability_handlers(self.simulation_result, state.impact_result)
        elif screen == "summary":
            sources = build_summary_sources(state, self.simulation_result, region=region, target=target)
            handlers = build_summary_capability_handlers(sources, state, self.simulation_result)
        else:
            raise ValueError("未対応の画面です。")
        self._handlers[screen] = handlers
        return handlers

    def dispatch(self, name: str, arguments: Mapping[str, Any] | str | None) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {"error": {"code": "invalid_arguments", "message": "引数がJSONではありません。"}}
        if not isinstance(arguments, Mapping):
            return {"error": {"code": "invalid_arguments", "message": "引数はオブジェクトで指定してください。"}}
        try:
            if name == "describe_analysis_state":
                return {"data": describe_analysis_state(self.snapshot, self.ui_context, self.simulation_result)}
            if name == "search_manual":
                if self.manual_search is None:
                    raise ValueError("マニュアル検索を利用できません。")
                query = arguments.get("query")
                if not isinstance(query, str) or not query.strip() or len(query) > 400:
                    raise ValueError("検索語を指定してください。")
                return {"data": self.manual_search(query)}
            spec = DEFAULT_CAPABILITY_REGISTRY.get(name)
            if spec is None or name in _EXCLUDED:
                return {"error": {"code": "unknown_tool", "message": "利用できないツールです。"}}
            allowed = set(spec.required_arguments + spec.optional_arguments)
            if any(arg not in arguments for arg in spec.required_arguments) or set(arguments) - allowed:
                raise ValueError("必須引数がないか、未定義の引数があります。")
            if any(isinstance(value, str) and len(value) > 400 for value in arguments.values()):
                raise ValueError("引数が長すぎます。")
            if any(isinstance(value, list) and (len(value) > 20 or any(
                not isinstance(item, str) or len(item) > 400 for item in value
            )) for value in arguments.values()):
                raise ValueError("配列の引数が長すぎるか不正です。")
            if "limit" in arguments and (not isinstance(arguments["limit"], int)
                                         or isinstance(arguments["limit"], bool)
                                         or not 1 <= arguments["limit"] <= 10):
                raise ValueError("limit は1から10までで指定してください。")
            handler = self._for_screen(spec.screen.value).get(name)
            if handler is None:
                raise ValueError("このツールの処理がありません。")
            return {"data": handler(arguments), "limitations": list(spec.limitations)}
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return {"error": {"code": "tool_unavailable", "message": str(exc)}}
        except Exception:  # noqa: BLE001 - handler bugs are returned as tool errors, never exposed to users
            return {"error": {"code": "tool_error", "message": "ツールの処理に失敗しました。"}}
