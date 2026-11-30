# Chatbot Goal Planner redesign

## Status

- Date: 2026-09-03
- Scope: chatbot question understanding and grounded answer planning
- Migrated structured-analysis screens: PCA, Impact, TwoDMap, Simulation, and Overview

## Problem

The chatbot currently spreads Japanese keyword classification across the top-level router, screen-specific intent resolvers, and planners. The same sentence can therefore be classified more than once with different rules. Natural questions such as 「若年女性割合がこんなにきいているのはなぜ？」 fail when the stored label is `若年女性割合(%)`, while 「変更前後の理由」 is mistaken for a factual value request because `変更前後` wins over the user's request for a reason.

The previous LLM planner exposed the low-level `OperationPlan` interface. A small omission such as a missing `filter` changed the capabilities selected by the validator, so removing it was correct. The failure was the planner interface, not semantic planning itself.

## Design

`GoalPlanner` is a deep **Module**. Its small **Interface** accepts the question, recent conversation, current screen scope, an allow-listed subject catalog, and allow-listed evidence roles. It returns only:

- answer strategy: factual, interpretive, guidance, next candidates, clarification, or out of scope;
- stable subject IDs selected from the supplied catalog;
- semantic evidence roles selected from the supplied catalog.

The Module's **Implementation** uses an LLM for semantic interpretation and validates its JSON response locally. It never accepts capability names, operation actions, database paths, arbitrary regions, or numeric values from the model.

Each screen owns an **Adapter** that compiles a valid goal into the existing deterministic `OperationPlan`. The existing capability registry, execution, fact construction, structured-answer validation, and stale-context checks remain authoritative. This is the security **Seam**: language understanding is probabilistic; data access and calculations are deterministic.

This design increases **Depth** because Japanese phrasing, alias resolution, conversation context, and response validation sit behind one narrow interface. It increases **Leverage** because every screen can reuse that interface. Screen-specific compilation preserves **Locality**: changing Simulation evidence roles does not change PCA execution.

## Simulation adapter

Allowed subjects are stable change IDs such as `feature:若年女性割合(%)`, `component:1`, and `scope:all`. Allowed evidence roles are:

- `before_after`
- `changed_inputs`
- `prediction_delta`

The adapter maps these roles to the existing read-only capabilities. Interpretive questions automatically include the changed input and prediction delta needed to explain a result. A precise value request can still use the deterministic fast path and avoid a planning call.

## Overview adapter

Overview binds five read-only capabilities to the current DataFrame, selected region, comparison region, and available sheet names. A deterministic resolver handles terminology, missing selections, mismatched regions, and precise metric requests. Ambiguous questions use allow-listed metric subjects and evidence roles; the model never chooses a region or capability. Answers cite `overview:` facts and include sheet availability in their stale-context version.

## Conversation state

Recent user and assistant turns are supplied to the Goal Planner as untrusted text. They may help resolve ellipsis such as 「それはなぜ？」, but cannot introduce a subject that is absent from the current server-built catalog. The current screen, region, target, and result version always come from server state.

## Grounding additions

The Simulation changed-input capability exposes already-computed explanatory fields when present: model coefficient, standardized input change, reference mean, and share of total prediction change. These are copied from the stored simulation result and remain subject to the same finite-number checks and fact citations. They make a grounded answer to “why is this effect large?” possible without inventing causality.

## Failure handling

- Invalid JSON, an unknown strategy, an unknown subject ID, or an unknown evidence role produces a deterministic clarification plan.
- Missing or stale analysis state is handled before answer generation.
- A valid goal is compiled and revalidated against the capability registry before execution.
- A generated answer is still filtered by fact IDs and context version.
- API keys are passed only to the completion boundary and are never included in prompts, responses, state, or logs.

## Rollout

Simulation is the first vertical migration because it contains the reported defect and already has the unified answer pipeline with MLflow observation. Impact now compiles allow-listed target, ranking, and feature-detail goals instead of accepting model-authored operations. TwoDMap keeps exact axis, quadrant, and feature fast paths and sends its otherwise unresolved natural language through the same goal interface. PCA separates deterministic method knowledge from allow-listed screen, component, ranking, region-score, component-count, and next-step goals. The legacy global router remains only for screen-independent manual, troubleshooting, and out-of-scope handling; every structured analysis planner now uses the high-level goal interface rather than model-authored execution operations.

## Verification

- Interface tests validate accepted and rejected goal JSON without testing prompt internals.
- End-to-end Simulation tests cover natural Japanese variants, incomplete labels, follow-up questions, factual requests, invalid model output, and hallucinated IDs.
- Capability tests verify the added explanatory fields and immutability.
- Existing backend chatbot tests, frontend lint, and frontend build remain required.
