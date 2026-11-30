"""Public planning contracts for Summary goal-to-capability mapping."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from app.services.chatbot.planner.goal_planner import (
    GoalPlanningError,
    GoalStrategy,
    QuestionGoal,
    plan_question_goal,
)
from app.services.chatbot.planner.summary_question_planner import (
    build_summary_planning_context,
    plan_summary_fast_path,
    plan_summary_goal,
)
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.chatbot.summary_sources import SCREENS, ScreenSourceStatus, SummarySources


def _sources(
    *, impact: str = "ready", simulation: str = "ready", overview: str = "ready",
    target: str | None = "人口増減率", region: str | None = "水戸市",
) -> SummarySources:
    return SummarySources(region, target, "current-version", tuple(
        ScreenSourceStatus(screen, {
            "impact": impact, "simulation": simulation, "overview": overview,
        }.get(screen, "ready"), None)
        for screen in SCREENS
    ))


def _goal(
    *roles: str,
    subjects: tuple[str, ...] = (),
    strategy: GoalStrategy = GoalStrategy.FACTUAL,
) -> QuestionGoal:
    return QuestionGoal(strategy, subjects, roles)


def _invocations(goal: QuestionGoal, sources: SummarySources, features: tuple[str, ...] = ()):
    plan = plan_summary_goal(goal, sources, features)
    checked = validate_operation_plan(plan)
    assert checked.valid, checked.errors
    return plan, {item.capability_name: dict(item.arguments) for item in checked.invocations}


def test_context_uses_only_current_subjects_and_four_fixed_roles() -> None:
    sources = _sources()
    context = build_summary_planning_context(sources, ("住宅", "医療", "住宅"))
    assert context.screen == "summary"
    assert (context.region, context.target) == ("水戸市", "人口増減率")
    assert tuple(item.subject_id for item in context.subjects) == (
        "target:人口増減率", "feature:住宅", "feature:医療", "scope:all",
    )
    assert tuple(item.role_id for item in context.evidence_roles) == (
        "analysis_status", "target_crosscheck", "feature_crosscheck", "open_questions",
    )
    changed = build_summary_planning_context(_sources(impact="missing", target=None), ("住宅",))
    assert tuple(item.subject_id for item in changed.subjects) == ("scope:all",)


@pytest.mark.parametrize(("role", "capability"), (
    ("analysis_status", "get_summary_analysis_status"),
    ("target_crosscheck", "get_summary_target_crosscheck"),
    ("feature_crosscheck", "get_summary_feature_crosscheck"),
    ("open_questions", "get_summary_open_questions"),
))
def test_each_role_maps_to_one_valid_capability(role: str, capability: str) -> None:
    plan, invocations = _invocations(_goal(role), _sources(), ("住宅",))
    assert plan.region == "水戸市"
    assert set(invocations) == {capability}
    if role == "feature_crosscheck":
        assert invocations[capability] == {"region": "水戸市", "target": "人口増減率", "limit": 5}
    if role == "target_crosscheck":
        assert invocations[capability]["target"] == "人口増減率"


def test_requested_features_are_exact_current_names_and_preserve_order() -> None:
    goal = _goal("feature_crosscheck", subjects=("feature:医療", "feature:住宅"))
    plan, invocations = _invocations(goal, _sources(), ("住宅", "医療"))
    selected = [operation for operation in plan.operations if operation.object == "features"]
    assert len(selected) == 1
    assert selected[0].values == ("医療", "住宅")
    assert invocations["get_summary_feature_crosscheck"]["features"] == ("医療", "住宅")
    assert invocations["get_summary_feature_crosscheck"]["limit"] == 5


def test_single_feature_is_selected_without_adding_another_feature() -> None:
    plan, invocations = _invocations(
        _goal("feature_crosscheck", subjects=("feature:医療",)), _sources(), ("住宅", "医療")
    )
    assert next(item.values for item in plan.operations if item.object == "features") == ("医療",)
    assert invocations["get_summary_feature_crosscheck"]["features"] == "医療"


def test_multiple_roles_and_next_candidates_keep_exact_capability_set() -> None:
    goal = _goal(
        "analysis_status", "target_crosscheck", "feature_crosscheck",
        subjects=("feature:住宅",), strategy=GoalStrategy.NEXT_CANDIDATES,
    )
    plan, invocations = _invocations(goal, _sources(), ("住宅",))
    assert len(plan.operations) <= 10
    assert set(invocations) == {
        "get_summary_analysis_status", "get_summary_target_crosscheck",
        "get_summary_feature_crosscheck", "get_summary_open_questions",
    }
    assert tuple(item.object for item in plan.operations if item.object == "summary_open_questions") == (
        "summary_open_questions",
    )


def test_fake_goal_completion_uses_current_allow_list_without_runtime_ids() -> None:
    context = build_summary_planning_context(_sources(), ("住宅",))
    captured: dict[str, object] = {}

    def completion(**kwargs: object) -> str:
        captured.update(kwargs)
        return json.dumps({
            "strategy": "interpretive",
            "subject_ids": ["feature:住宅"],
            "evidence_roles": ["feature_crosscheck"],
        }, ensure_ascii=False)

    goal = plan_question_goal(
        api_key="secret", question="住宅は4象限と試算でどうなっていますか？",
        context=context, completion=completion,
    )
    _, invocations = _invocations(goal, _sources(), ("住宅",))
    payload = json.loads(str(captured["user_prompt"]))
    assert "secret" not in str(captured["user_prompt"])
    assert {item["id"] for item in payload["allow_list"]["subject_ids"]} == {
        "target:人口増減率", "feature:住宅", "scope:all",
    }
    assert set(invocations) == {"get_summary_feature_crosscheck"}


@pytest.mark.parametrize(("subjects", "roles", "message"), (
    (("feature:存在しない",), ("feature_crosscheck",), "unknown_subject"),
    (("target:別の目的変数",), ("target_crosscheck",), "unknown_subject"),
    ((), ("run_shell",), "unknown_evidence_role"),
    (("feature:住宅", "feature:住宅"), ("feature_crosscheck",), "duplicate_subject"),
    ((), ("analysis_status", "analysis_status"), "duplicate_evidence_role"),
))
def test_direct_goal_with_unlisted_or_duplicate_ids_is_rejected(
    subjects: tuple[str, ...], roles: tuple[str, ...], message: str,
) -> None:
    with pytest.raises(GoalPlanningError, match=message):
        plan_summary_goal(_goal(*roles, subjects=subjects), _sources(), ("住宅",))


@pytest.mark.parametrize("goal,sources,features", (
    (_goal("feature_crosscheck", subjects=("feature:住宅",)), _sources(), ()),
    (_goal("analysis_status", subjects=("feature:住宅",)), _sources(), ("住宅",)),
    (_goal("target_crosscheck"), _sources(target=None), ()),
    (_goal("feature_crosscheck"), _sources(impact="missing"), ()),
    (_goal("analysis_status"), _sources(region=None), ()),
    (_goal("analysis_status", strategy=GoalStrategy.CLARIFICATION), _sources(), ()),
    (_goal("analysis_status", strategy=GoalStrategy.OUT_OF_SCOPE), _sources(), ()),
    (_goal(), _sources(), ()),
))
def test_unmappable_goals_are_rejected(goal: QuestionGoal, sources: SummarySources, features: tuple[str, ...]) -> None:
    expected = "unknown_subject" if goal.subject_ids and not features else "invalid_goal_combination"
    with pytest.raises(GoalPlanningError, match=expected):
        plan_summary_goal(goal, sources, features)


def test_fake_completion_cannot_add_unknown_feature_or_role() -> None:
    context = build_summary_planning_context(_sources(), ("住宅",))
    for subject_ids, roles, error in (
        (["feature:存在しない"], ["feature_crosscheck"], "unknown_subject"),
        (["feature:住宅"], ["unknown_role"], "unknown_evidence_role"),
    ):
        with pytest.raises(GoalPlanningError, match=error):
            plan_question_goal(
                api_key="secret", question="どうなっていますか？", context=context,
                completion=lambda **_kwargs: json.dumps({
                    "strategy": "factual", "subject_ids": subject_ids, "evidence_roles": roles,
                }, ensure_ascii=False),
            )


@pytest.mark.parametrize(("question", "capability"), (
    ("どの分析が終わっている？", "get_summary_analysis_status"),
    ("未確認のことは？", "get_summary_open_questions"),
    ("住宅は重回帰でどうなった？", "get_summary_feature_crosscheck"),
    ("人口増減率は現状とシミュレーションでどう違う？", "get_summary_target_crosscheck"),
))
def test_fixed_questions_take_exactly_one_fast_path(question: str, capability: str) -> None:
    plan = plan_summary_fast_path(question, _sources(), ("住宅", "医療"))
    assert plan is not None
    validation = validate_operation_plan(plan)
    assert validation.valid
    assert tuple(item.capability_name for item in validation.invocations) == (capability,)
    assert plan.region == "水戸市"


@pytest.mark.parametrize("question", (
    "分析の結果は？",                # status phrase absent
    "確認したいことは？",            # open-questions phrase absent
    "住宅はどうなりましたか？",      # feature screen absent
    "人口増減率は現状ではどう？",    # target screen only one
))
def test_each_row_requires_its_full_condition(question: str) -> None:
    assert plan_summary_fast_path(question, _sources(), ("住宅", "医療")) is None


@pytest.mark.parametrize(("question", "capability"), (
    ("どの分析が未確認？", "get_summary_analysis_status"),
    ("未確認の住宅は重回帰で？", "get_summary_open_questions"),
    ("住宅は重回帰で、人口増減率は現状とシミュレーションで？", "get_summary_feature_crosscheck"),
))
def test_overlapping_terms_follow_issue_row_order(question: str, capability: str) -> None:
    plan = plan_summary_fast_path(question, _sources(), ("住宅", "医療"))
    assert plan is not None
    assert tuple(item.capability_name for item in validate_operation_plan(plan).invocations) == (capability,)


def test_multiple_literal_feature_names_disable_all_fast_paths() -> None:
    assert plan_summary_fast_path(
        "住宅と医療はどの分析で確認できている？", _sources(), ("住宅", "医療"),
    ) is None
    assert plan_summary_fast_path("人口と医療を現状と重回帰で比較", _sources(), ("人口", "医療")) is None


def test_nfkc_makes_fullwidth_four_quadrants_equivalent() -> None:
    fullwidth = plan_summary_fast_path("住宅は４象限でどこ？", _sources(), ("住宅",))
    halfwidth = plan_summary_fast_path("住宅は4象限でどこ？", _sources(), ("住宅",))
    assert fullwidth == halfwidth
    assert fullwidth is not None
    assert next(item.values for item in fullwidth.operations if item.object == "features") == ("住宅",)


def test_fast_path_uses_current_region_target_and_no_completion() -> None:
    with patch("app.services.llm.client.chat_completion") as completion:
        plan = plan_summary_fast_path(
            "人口増減率を現状と重回帰で確認", _sources(region="日立市"), ("住宅",),
        )
    assert plan is not None
    assert plan.region == "日立市"
    validation = validate_operation_plan(plan)
    assert validation.invocations[0].arguments["target"] == "人口増減率"
    completion.assert_not_called()


def test_unavailable_current_state_does_not_produce_unexecutable_plan() -> None:
    assert plan_summary_fast_path("どの分析が終わっている？", _sources(region=None), ()) is None
    assert plan_summary_fast_path("住宅は重回帰でどう？", _sources(impact="missing"), ("住宅",)) is None
    assert plan_summary_fast_path("人口増減率は現状と重回帰で？", _sources(target=None), ()) is None


@pytest.mark.parametrize("question,sources", (
    ("人口増減率は現状と重回帰で？", _sources(impact="missing")),
    ("人口増減率は現状とシミュレーションで？", _sources(simulation="missing")),
    ("人口増減率は重回帰とシミュレーションで？", _sources(simulation="stale")),
    ("人口増減率は現状と重回帰で？", _sources(overview="missing")),
))
def test_target_crosscheck_requires_each_mentioned_screen_ready(
    question: str, sources: SummarySources,
) -> None:
    assert plan_summary_fast_path(question, sources, ("住宅",)) is None


def test_feature_name_containing_target_is_not_routed_to_target_crosscheck() -> None:
    plan = plan_summary_fast_path(
        "人口密度は現状と重回帰でどう変わった？", _sources(target="人口"), ("人口密度",),
    )
    assert plan is not None
    assert tuple(item.capability_name for item in validate_operation_plan(plan).invocations) == (
        "get_summary_feature_crosscheck",
    )


def test_feature_name_inside_target_does_not_steal_target_question() -> None:
    plan = plan_summary_fast_path(
        "人口増減率は現状とシミュレーションでどう違う？", _sources(), ("人口",),
    )
    assert plan is not None
    assert tuple(item.capability_name for item in validate_operation_plan(plan).invocations) == (
        "get_summary_target_crosscheck",
    )
