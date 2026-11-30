import pytest

from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks


def block(block_id="pca.mixing_ratio", **overrides):
    return {"id": block_id, "name": "混合比率", "conditions": {}, "reason": "visible", **overrides}


def test_normalize_candidate_blocks_keeps_valid_blocks_in_order():
    blocks = [block("a", reason="operated"), block("b")]
    assert normalize_candidate_blocks(blocks) == blocks


@pytest.mark.parametrize("raw", [None, "broken", {}, 1, True])
def test_normalize_candidate_blocks_returns_empty_for_non_list_input(raw):
    assert normalize_candidate_blocks(raw) == []


@pytest.mark.parametrize("field", ["id", "name"])
@pytest.mark.parametrize("value", [None, 1, [], {}, "", "   "])
def test_normalize_candidate_blocks_drops_blocks_with_missing_or_blank_id_or_name(field, value):
    assert normalize_candidate_blocks([block(**{field: value})]) == []
    missing = block()
    del missing[field]
    assert normalize_candidate_blocks([missing]) == []


@pytest.mark.parametrize("reason", [None, "unknown", [], {}, 1])
def test_normalize_candidate_blocks_drops_blocks_with_unknown_reason(reason):
    assert normalize_candidate_blocks([block(reason=reason)]) == []


def test_normalize_candidate_blocks_keeps_only_first_three_valid_blocks():
    blocks = [block(str(i)) for i in range(5)]
    assert normalize_candidate_blocks([None, "broken", {}, *blocks]) == blocks[:3]


def test_normalize_candidate_blocks_keeps_first_block_when_ids_repeat():
    assert normalize_candidate_blocks([block(" a "), block("a", name="別名"), block("b")]) == [block("a"), block("b")]


def test_normalize_candidate_blocks_truncates_long_texts():
    assert normalize_candidate_blocks([block(" " + "a" * 65, name="名" * 61,
                                             conditions={"鍵" * 31: "値" * 61})]) == [
        block("a" * 64, name="名" * 60, conditions={"鍵" * 30: "値" * 60})]
    assert len(normalize_candidate_blocks([block("a" * 64 + "x"), block("a" * 64 + "y")])) == 1


def test_normalize_candidate_blocks_keeps_only_string_condition_pairs_up_to_six():
    conditions = {1: "bad", "bad": 1, " ": "bad", " blank ": "  ",
                  **{f" k{i} ": f" v{i} " for i in range(8)}}
    assert normalize_candidate_blocks([block(conditions=conditions)])[0]["conditions"] == {
        "blank": "", **{f"k{i}": f"v{i}" for i in range(5)}}


@pytest.mark.parametrize("conditions", [None, [], "broken", 1])
def test_normalize_candidate_blocks_replaces_non_dict_conditions_with_empty_dict(conditions):
    assert normalize_candidate_blocks([block(conditions=conditions)]) == [block()]
