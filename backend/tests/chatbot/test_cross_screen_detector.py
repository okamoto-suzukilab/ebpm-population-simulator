from __future__ import annotations

import pytest

from app.services.chatbot.cross_screen_detector import (
    CrossScreenReference,
    detect_cross_screen_reference,
)


@pytest.mark.parametrize(
    ("current_screen", "question", "referenced"),
    [
        ("overview", "主成分の結果と合わせて見たい", ("pca",)),
        ("pca", "人口ピラミッドと比べると？", ("overview",)),
        ("impact", "４象限と整合する？", ("twodmap",)),
        ("twodmap", "重回帰の係数と合わせるとどう読める？", ("impact",)),
        ("simulation", "現状把握と比べると？", ("overview",)),
        ("overview", "試算とpCaを照らしたい", ("pca", "simulation")),
        ("simulation", "偏回帰と主成分を見たい", ("pca", "impact")),
        ("twodmap", "試算と偏回帰を合わせると？", ("impact", "simulation")),
    ],
)
def test_detects_other_screens_in_label_order(
    current_screen: str, question: str, referenced: tuple[str, ...]
) -> None:
    assert detect_cross_screen_reference(question, current_screen) == CrossScreenReference(
        current_screen=current_screen, referenced_screens=referenced
    )


@pytest.mark.parametrize(
    ("current_screen", "question"),
    [
        ("overview", "偏差値レーダーの結果は？"),
        ("pca", "主成分とPCAを合わせて読みたい"),
        ("impact", "偏回帰と回帰係数を合わせて読むと？"),
        ("twodmap", "4象限の見方は？"),
        ("simulation", "試算とシミュレーションを合わせたい"),
        ("twodmap", "重回帰の結果は？"),
        ("pca", "有効数字と試算値を合わせると？"),
        ("overview", "重回帰と試算値の結果は？"),
        ("pca", "重回帰分析の使い方を教えて"),
        ("overview", "PCAの操作と比較したい"),
        ("impact", "APCAと比べたい"),
        ("overview", "PCA2と重回帰の結果は？"),
        ("overview", "  "),
    ],
)
def test_does_not_detect_without_cross_screen_analysis(
    current_screen: str, question: str
) -> None:
    assert detect_cross_screen_reference(question, current_screen) is None


@pytest.mark.parametrize("current_screen", ["summary", "home", "unknown", ""])
def test_ignores_unsupported_current_screens(current_screen: str) -> None:
    assert detect_cross_screen_reference("主成分と重回帰を合わせると？", current_screen) is None


def test_same_screen_aliases_do_not_count_as_two_other_screens() -> None:
    assert detect_cross_screen_reference("主成分とPCAの結果は？", "overview") is None
