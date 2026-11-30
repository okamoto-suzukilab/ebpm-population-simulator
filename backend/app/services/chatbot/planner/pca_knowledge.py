"""Curated, bounded PCA knowledge exposed to structured answers.

This module deliberately contains interpretation knowledge rather than current
analysis values.  Keeping the catalogue explicit makes each supported question
auditable and prevents the answer model from filling gaps with unsupported
statistical claims.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class PcaKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.topic.strip() or not self.explanation.strip():
            raise ValueError("PCA knowledge topic and explanation must not be empty")
        if not self.checkpoints or any(not item.strip() for item in self.checkpoints):
            raise ValueError("PCA knowledge checkpoints must not be empty")

    def to_record(self) -> dict[str, object]:
        return {
            "topic": self.topic,
            "explanation": self.explanation,
            "checkpoints": self.checkpoints,
        }


_ENTRIES: Mapping[str, PcaKnowledgeEntry] = MappingProxyType(
    {
        "principal_component_definition": PcaKnowledgeEntry(
            topic="主成分とは何か",
            explanation=(
                "主成分は、標準化した複数の元変数を重み付きで組み合わせ、データのばらつきを"
                "効率よく表すために作られた新しい軸である。第1主成分から順に、まだ表されていない"
                "ばらつきをできるだけ多く捉える。"
            ),
            checkpoints=(
                "主成分は観測済みの列そのものではなく、複数列から作る合成指標である。",
                "後の主成分は前の主成分と直交し、同じ情報をなるべく重ねずに表す。",
                "PC1が総合的な大小、PC2が対比を表すとは限らず、意味は混合比率から確認する。",
                "主成分はデータの要約軸であり、潜在的な原因が実在すると証明するものではない。",
            ),
        ),
        "variance_ratio_definition": PcaKnowledgeEntry(
            topic="主成分分析の寄与率",
            explanation=(
                "寄与率は、元データ全体のばらつきのうち、その主成分が説明する割合である。"
                "値が大きいほど情報量の多い軸だが、政策上の重要度や予測力を直接表す指標ではない。"
            ),
            checkpoints=(
                "寄与率40%なら、全体のばらつきの40%をその主成分が要約している。",
                "寄与率は主成分の情報量を表し、ラベルの妥当性や因果関係を保証しない。",
                "寄与率が低くても、少数地域の特徴や重要な対比を表す場合がある。",
                "単独の寄与率だけでなく、累積寄与率と分析目的も併せて判断する。",
            ),
        ),
        "cumulative_variance_definition": PcaKnowledgeEntry(
            topic="累積寄与率とは何か",
            explanation=(
                "累積寄与率は、第1主成分から指定した主成分までの寄与率を足し上げ、"
                "採用した軸全体で元データのばらつきをどの程度保持しているかを示す。"
            ),
            checkpoints=(
                "主成分を何個残すか考えるための代表的な材料である。",
                "70%や80%はよく使われる目安だが、データや目的に共通する絶対基準ではない。",
                "少数の軸で高い累積寄与率なら要約効率が高い。",
                "解釈可能性、後続分析の安定性、残したい少数派の特徴も併せて判断する。",
            ),
        ),
        "mixing_ratio_definition": PcaKnowledgeEntry(
            topic="混合比率とは何か",
            explanation=(
                "このツールの混合比率は、標準化した各元変数をどの重みで組み合わせて"
                "主成分を作るかを表す成分ベクトルの係数である。絶対値は関与の強さ、符号は"
                "同じ主成分内での方向の違いを読む手掛かりになる。"
            ),
            checkpoints=(
                "絶対値が大きい変数ほど、その主成分の性格付けに強く関わる。",
                "正の変数群と負の変数群は、同じ軸の両側にある特徴として読む。",
                "主成分全体の符号は反転できるため、プラスを良い、マイナスを悪いとは決めない。",
                "変数ごとの単独効果や因果効果を表す係数ではない。",
            ),
        ),
        "loading_vs_mixing_ratio": PcaKnowledgeEntry(
            topic="混合比率と負荷量の違い",
            explanation=(
                "このツールで表示する混合比率は主成分を作る係数である。一方、文献によって"
                "負荷量という語は、元変数と主成分得点の相関を指す場合と、成分係数を広く指す場合があり、"
                "定義を確認せず数値を直接比較してはいけない。"
            ),
            checkpoints=(
                "画面の混合比率は、主成分を構成する重みとして解釈する。",
                "他ソフトや論文のloadingと比べるときは、算出式とスケーリングを確認する。",
                "どちらも絶対値が大きい変数は解釈上重要になりやすいが、数値が同一とは限らない。",
            ),
        ),
        "component_score_definition": PcaKnowledgeEntry(
            topic="主成分得点とは何か",
            explanation=(
                "主成分得点は、各地域の標準化された元変数に混合比率を掛けて合計し、"
                "その地域が主成分軸上のどこに位置するかを表した値である。"
            ),
            checkpoints=(
                "得点が高い地域ほど、その主成分の正側の変数パターンを相対的に強く持つ。",
                "得点が低い地域ほど、負側のパターンを相対的に強く持つ。",
                "高低の意味は主成分の混合比率とラベルを確認して初めて決まる。",
                "異なる主成分の生の得点は分散が異なるため、単純な大小比較に注意する。",
            ),
        ),
        "deviation_score_definition": PcaKnowledgeEntry(
            topic="主成分偏差値とは何か",
            explanation=(
                "主成分偏差値は、主成分得点を地域間で読みやすくするため、平均50、標準偏差10の"
                "尺度へ変換した相対値である。元データの単位や実数値ではない。"
            ),
            checkpoints=(
                "50付近は分析対象地域の平均的な位置を表す。",
                "60は平均より1標準偏差高い位置、40は1標準偏差低い位置に相当する。",
                "優劣ではなく、主成分が表す特徴の強弱として読む。",
                "対象地域の集合が変われば平均とばらつきも変わり、偏差値は変化し得る。",
            ),
        ),
        "standardization_definition": PcaKnowledgeEntry(
            topic="標準化する理由",
            explanation=(
                "このツールでは各数値変数を平均0、標準偏差1へ標準化してからPCAを行う。"
                "これにより、人口のように桁の大きい変数だけが単位の違いによって主成分を支配することを防ぐ。"
            ),
            checkpoints=(
                "標準化後は、各変数の平均からの相対的な離れ方を比較する。",
                "混合比率は元の単位で1増えた効果ではない。",
                "外れ値があると平均と標準偏差が影響を受け、標準化後もPCAへ強く影響し得る。",
                "標準偏差が0の列は地域差を持たず、解釈材料にならない。",
            ),
        ),
        "general_interpretation": PcaKnowledgeEntry(
            topic="PCA結果全体の読み方",
            explanation=(
                "PCA結果は、寄与率で情報量を確認し、混合比率から各軸の意味を読み、"
                "主成分得点や偏差値で地域の位置を照らし合わせる、という順序で解釈する。"
            ),
            checkpoints=(
                "最初に寄与率と累積寄与率を見て、採用した主成分の要約度を確認する。",
                "次に各主成分の混合比率を絶対値順に見て、正側と負側の変数群を整理する。",
                "ラベルは上位変数を短く要約した仮説として、元変数との整合を確かめる。",
                "地域の得点や偏差値を見て、どの地域がその特徴を相対的に持つか確認する。",
                "最後に外れ値、欠損による対象除外、標本数、因果を示さない点を確認する。",
            ),
        ),
        "labeling_guidance": PcaKnowledgeEntry(
            topic="主成分ラベルの付け方",
            explanation=(
                "主成分ラベルは、混合比率の絶対値が大きい変数の組み合わせを人が読みやすく"
                "要約した仮の名称であり、数学的に一意に決まる正解ではない。ラベルより元変数と符号が正本である。"
            ),
            checkpoints=(
                "絶対値上位の変数を、正側と負側に分けて共通テーマを探す。",
                "一つの変数名をそのまま採用せず、上位変数の組み合わせを表す名称にする。",
                "正負が対照的なら「A対B」のように軸の両側が分かる名称も検討する。",
                "寄与率が低い主成分や上位値が拮抗する主成分は、断定的な名称を避ける。",
                "データの意味と合わない自動ラベルは、分析者が修正して構わない。",
            ),
        ),
        "variable_overlap": PcaKnowledgeEntry(
            topic="同じ元変数が複数の主成分に現れる理由",
            explanation=(
                "各主成分は原則として同じ元変数全体の組み合わせから作られ、主成分ごとに"
                "混合比率と組み合わせ方が異なる。そのため同じ変数名が複数の主成分に現れることは異常ではない。"
            ),
            checkpoints=(
                "主成分同士が直交することと、使われる元変数が重複しないことは別である。",
                "変数名の重複ではなく、各主成分での混合比率の絶対値、符号、他変数との組み合わせを比較する。",
                "同じ変数が複数軸で大きくても、組み合わさる変数群が違えば別の特徴を表し得る。",
                "似た変数ばかりが上位なら、元変数間の強い相関や冗長性も確認する。",
            ),
        ),
        "sign_indeterminacy": PcaKnowledgeEntry(
            topic="主成分の符号が反転する理由",
            explanation=(
                "主成分軸は向きを反転しても同じ軸を表すため、混合比率と主成分得点をすべて"
                "同時にマイナス倍した解も数学的に等価である。再計算やソフトの違いで符号だけが逆になることがある。"
            ),
            checkpoints=(
                "符号反転しても寄与率と地域間の相対関係は変わらない。",
                "プラスを良い、マイナスを悪いと固定しない。",
                "結果比較では、符号そのものより変数同士と地域同士の相対関係を見る。",
                "ラベルを付けるときは、採用した符号方向を明記すると読み違いが減る。",
            ),
        ),
        "mixing_ratio_sign": PcaKnowledgeEntry(
            topic="正負の混合比率の読み方",
            explanation=(
                "同じ主成分内で正の混合比率を持つ変数は得点を同じ方向へ、負の変数は反対方向へ"
                "動かす。正負が分かれる主成分は、二つの変数群の対比を表している可能性がある。"
            ),
            checkpoints=(
                "絶対値が小さい符号の違いを重く解釈しない。",
                "正側と負側それぞれの絶対値上位変数をまとめて読む。",
                "主成分全体の符号は反転可能なので、方向の名称は便宜的である。",
                "符号は相関的なパターンであり、改善・悪化や因果効果を直接表さない。",
            ),
        ),
        "score_interpretation": PcaKnowledgeEntry(
            topic="主成分得点の高低の読み方",
            explanation=(
                "主成分得点の高低は、その主成分を構成する変数パターンを地域が相対的に"
                "どの程度持つかを表す。高いこと自体が良い、低いこと自体が悪いという評価ではない。"
            ),
            checkpoints=(
                "高得点地域は正の混合比率が大きい変数が高く、負の変数が低い傾向を持ちやすい。",
                "低得点地域はその逆のパターンを持ちやすい。",
                "個別地域の説明では混合比率だけでなく、元変数の実際の標準化値も確認する。",
                "地域の順位や偏差値は、分析対象に含めた地域集合の中での相対評価である。",
            ),
        ),
        "component_comparison": PcaKnowledgeEntry(
            topic="複数の主成分を比較する方法",
            explanation=(
                "主成分同士は、寄与率の大小だけでなく、絶対値上位の変数、正負の対比、"
                "地域得点の分布を同じ順序で並べて比較すると違いが分かりやすい。"
            ),
            checkpoints=(
                "まず各主成分の寄与率を比較し、情報量の違いを把握する。",
                "次に同じ変数が各軸でどの符号と大きさを持つか比較する。",
                "ラベルが似ていても、正負の組み合わせや上位変数が異なれば別の軸である。",
                "符号反転の可能性があるため、軸の向きをそろえてから別実行結果と比較する。",
            ),
        ),
        "component_count_principle": PcaKnowledgeEntry(
            topic="残す主成分数の決め方",
            explanation=(
                "残す主成分数は、累積寄与率だけで機械的に決めず、分析目的、解釈可能性、"
                "後続分析に必要な簡潔さ、重要な少数派パターンを失わないかを合わせて判断する。"
            ),
            checkpoints=(
                "累積寄与率70%や80%は候補を絞る目安として使う。",
                "寄与率が急に小さくなる位置も参考になる。",
                "追加した主成分に安定した意味を付けられるか確認する。",
                "標本数に対して多すぎる主成分を後続の回帰へ入れると、過学習や不安定化につながり得る。",
            ),
        ),
        "low_contribution_component": PcaKnowledgeEntry(
            topic="寄与率が低い主成分の扱い",
            explanation=(
                "寄与率が低い主成分は全体の情報量が少ないが、直ちに無意味とは限らない。"
                "特定の地域群や変数間の小さな対比を表す場合があるため、安定性と分析目的を確認して扱う。"
            ),
            checkpoints=(
                "ノイズや外れ値に強く左右されていないか確認する。",
                "少数地域だけで特徴が作られていないか得点分布を見る。",
                "上位変数の意味が一貫せずラベルが付けにくい場合は解釈を控えめにする。",
                "後続分析で使う場合は、結果の安定性や汎化性能を別途検証する。",
            ),
        ),
        "orthogonality_definition": PcaKnowledgeEntry(
            topic="主成分同士が無相関である意味",
            explanation=(
                "同じデータで計算した主成分得点同士は直交し、線形な相関が0になるように作られる。"
                "ただし、元変数が各主成分で重複しないことや、非線形な関係まで存在しないことを意味しない。"
            ),
            checkpoints=(
                "PC1が表した線形方向と重ならない方向をPC2以降が表す。",
                "同じ元変数は異なる重みで複数の主成分に使われ得る。",
                "別データへの適用や丸め誤差では、完全な0にならない場合がある。",
                "無相関は独立や因果的な無関係と同義ではない。",
            ),
        ),
        "causality_limitation": PcaKnowledgeEntry(
            topic="PCAと因果関係",
            explanation=(
                "PCAは変数が一緒に変動する相関構造を少数の軸へ要約する探索的手法であり、"
                "ある変数を変えれば別の変数や地域成果が変わるという因果関係は示さない。"
            ),
            checkpoints=(
                "混合比率が大きくても、その変数が結果の原因だとは言えない。",
                "主成分ラベルは共通パターンの名称であり、政策手段の名称ではない。",
                "因果判断には時系列、交絡要因、研究設計、追加の統計分析が必要である。",
                "PCA結果は仮説の整理や比較軸の作成に使う。",
            ),
        ),
        "outlier_sensitivity": PcaKnowledgeEntry(
            topic="外れ値がPCAへ与える影響",
            explanation=(
                "通常のPCAは平均と分散に基づくため、極端な値を持つ少数地域が主成分の向きや"
                "寄与率を強く動かすことがある。標準化しても外れ値の影響が自動的に消えるわけではない。"
            ),
            checkpoints=(
                "元変数の分布、散布図、地域別の極端値を確認する。",
                "入力誤り、単位違い、実在する特殊地域を区別する。",
                "外れ値を除外する場合は恣意的に行わず、除外前後の結果を比較する。",
                "特殊地域を残すなら、その地域が軸を強く規定している可能性を注記する。",
            ),
        ),
        "sample_size_stability": PcaKnowledgeEntry(
            topic="地域数とPCAの安定性",
            explanation=(
                "地域数が変数数に対して少ないと、主成分の混合比率や順位が個々の地域に左右されやすく、"
                "別データで再現しにくくなる。必要な地域数に万能な固定値はなく、安定性の確認が重要である。"
            ),
            checkpoints=(
                "地域数、変数数、強い相関の有無を一緒に確認する。",
                "一部地域を除いた再計算などで混合比率とラベルが大きく変わらないか確認する。",
                "寄与率が近い主成分は、標本の小さな変化で軸が入れ替わることがある。",
                "小標本では細かな順位やラベルを断定しすぎない。",
            ),
        ),
        "missing_data_effect": PcaKnowledgeEntry(
            topic="欠損値がPCAへ与える影響",
            explanation=(
                "このツールではPCAに使う数値列のいずれかが欠損している行を分析対象から除外する。"
                "欠損が多いと地域数が減り、欠損の偏りによって結果が元の地域集合を代表しなくなる可能性がある。"
            ),
            checkpoints=(
                "PCAに実際に使われた地域数を確認する。",
                "特定の地域群や特定列に欠損が集中していないか確認する。",
                "欠損補完を行う場合は方法と仮定を記録し、補完前後の結果を比較する。",
                "欠損による除外後の結果を、全地域にそのまま一般化しない。",
            ),
        ),
        "correlation_structure": PcaKnowledgeEntry(
            topic="相関の弱い変数でPCAを行う場合",
            explanation=(
                "PCAは相関した変数に共通する変動をまとめるときに特に有効である。変数間の相関が"
                "全体に弱い場合、少数主成分への要約が進まず、各軸のラベルも不明瞭になりやすい。"
            ),
            checkpoints=(
                "相関行列でまとまりのある変数群が存在するか確認する。",
                "累積寄与率がゆっくり上がる場合は、多くの独立した情報がある可能性を考える。",
                "要約効率が低いときは、無理に少数軸へ縮約しない選択もある。",
                "強すぎる相関は冗長な変数が重複している可能性も示す。",
            ),
        ),
        "result_stability": PcaKnowledgeEntry(
            topic="PCA結果の安定性を確かめる方法",
            explanation=(
                "PCAの解釈を信頼するには、一度の寄与率やラベルだけでなく、データの小さな変更に対して"
                "混合比率、主成分の順序、地域の相対位置が大きく崩れないかを確認する。"
            ),
            checkpoints=(
                "外れ値の扱いを変えた結果と比較する。",
                "一部地域を除いた再計算で絶対値上位の変数が保たれるか確認する。",
                "寄与率が近い主成分は順序の入れ替わりや軸の回転に注意する。",
                "別時点データと比較するときは、列定義、標準化、対象地域をそろえる。",
            ),
        ),
    }
)

_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "shared_variables": "variable_overlap",
    }
)

PCA_KNOWLEDGE_ASPECTS = frozenset((*_ENTRIES, *_ALIASES))

PCA_KNOWLEDGE_PLANNER_GUIDE = (
    "一般知識の分類は次を使います: "
    "主成分とは=principal_component_definition、寄与率=variance_ratio_definition、"
    "累積寄与率=cumulative_variance_definition、混合比率=mixing_ratio_definition、"
    "混合比率と負荷量の違い=loading_vs_mixing_ratio、主成分得点=component_score_definition、"
    "偏差値=deviation_score_definition、標準化=standardization_definition、"
    "結果全体の読み方=general_interpretation、ラベル付け=labeling_guidance、"
    "同じ変数の重複=variable_overlap、符号反転=sign_indeterminacy、"
    "正負の係数=mixing_ratio_sign、得点の高低=score_interpretation、"
    "主成分同士の比較方法=component_comparison、残す主成分数の一般原則=component_count_principle、"
    "低い寄与率=low_contribution_component、無相関・直交=orthogonality_definition、"
    "因果関係=causality_limitation、外れ値=outlier_sensitivity、"
    "地域数・標本数=sample_size_stability、欠損値=missing_data_effect、"
    "相関構造=correlation_structure、再現性・安定性=result_stability。"
)


def resolve_pca_knowledge(aspects: Sequence[object]) -> PcaKnowledgeEntry:
    """Resolve one or more validated aspects into one bounded knowledge record."""

    canonical: list[str] = []
    for raw_aspect in aspects:
        if not isinstance(raw_aspect, str):
            raise ValueError("PCA knowledge aspects must be strings")
        aspect = _ALIASES.get(raw_aspect, raw_aspect)
        if aspect not in _ENTRIES:
            raise ValueError(f"unsupported PCA knowledge aspect: {raw_aspect}")
        if aspect not in canonical:
            canonical.append(aspect)
    if not canonical:
        raise ValueError("PCA knowledge aspect is required")

    entries = tuple(_ENTRIES[aspect] for aspect in canonical)
    if len(entries) == 1:
        return entries[0]

    checkpoints = tuple(
        dict.fromkeys(
            checkpoint
            for entry in entries
            for checkpoint in entry.checkpoints
        )
    )[:12]
    return PcaKnowledgeEntry(
        topic=" / ".join(entry.topic for entry in entries),
        explanation=" ".join(entry.explanation for entry in entries),
        checkpoints=checkpoints,
    )


def classify_pca_knowledge_question(question: str) -> str | None:
    """Recognise common method questions before asking a model to plan them.

    Only high-precision wording is handled here.  Ambiguous or result-specific
    questions remain with the model planner so current component facts can be
    composed when needed.
    """

    text = re.sub(r"\s+", "", question.casefold())
    if not text:
        return None
    mentions_component = bool(re.search(r"pc\d+|第\d+主成分", text))

    if any(term in text for term in ("同じ変数", "同じ元変数", "同じ説明変数", "変数の重複", "説明変数がダブ", "変数がダブ")):
        return "variable_overlap"
    if not mentions_component and any(term in text for term in ("ラベル付", "ラベルづけ", "命名", "ラベルに違和感", "名前の付け方")):
        return "labeling_guidance"
    if "混合比率" in text and "負荷量" in text:
        return "loading_vs_mixing_ratio"
    if "符号" in text and any(term in text for term in ("反転", "逆", "変わ", "入れ替")):
        return "sign_indeterminacy"
    if any(term in text for term in ("正負", "プラスとマイナス", "マイナスの混合比率", "負の混合比率")):
        return "mixing_ratio_sign"
    if any(term in text for term in ("外れ値", "異常値")):
        return "outlier_sensitivity"
    if any(term in text for term in ("欠損値", "欠測", "空欄の影響")):
        return "missing_data_effect"
    if any(term in text for term in ("標本数", "サンプル数", "地域数が少", "自治体数が少")):
        return "sample_size_stability"
    if any(term in text for term in ("再現性", "安定性", "結果が変わ", "結果は安定")):
        return "result_stability"
    if any(term in text for term in ("因果関係", "原因と言", "原因ですか")):
        return "causality_limitation"
    if any(term in text for term in ("直交", "無相関")):
        return "orthogonality_definition"
    if any(term in text for term in ("相関が弱", "相関のない変数", "相関の低い変数")):
        return "correlation_structure"
    if "寄与率" in text and any(term in text for term in ("低い", "小さい", "少ない")):
        return "low_contribution_component"
    if not mentions_component and any(term in text for term in ("主成分数の決め方", "主成分を何個残", "主成分の数をどう", "主成分数の基準")):
        return "component_count_principle"
    if not mentions_component and any(term in text for term in ("主成分を比較する方法", "主成分同士の比較方法", "複数の主成分の見方")):
        return "component_comparison"
    if any(term in text for term in ("主成分得点が高", "主成分得点が低", "得点の高低")):
        return "score_interpretation"
    if "主成分偏差値" in text and any(term in text for term in ("とは", "意味", "何")):
        return "deviation_score_definition"
    if "主成分得点" in text and any(term in text for term in ("とは", "意味", "何")):
        return "component_score_definition"
    if "標準化" in text and any(term in text for term in ("なぜ", "理由", "とは", "意味", "必要")):
        return "standardization_definition"
    if not mentions_component and "累積寄与率" in text and any(term in text for term in ("とは", "意味", "何")):
        return "cumulative_variance_definition"
    if not mentions_component and "寄与率" in text and any(term in text for term in ("とは", "意味", "何")):
        return "variance_ratio_definition"
    if not mentions_component and "混合比率" in text and any(term in text for term in ("とは", "意味", "何", "読み方")):
        return "mixing_ratio_definition"
    if not mentions_component and any(term in text for term in ("主成分とは", "主成分って何", "主成分の意味", "主成分分析とは", "pcaとは")):
        return "principal_component_definition"
    if any(term in text for term in ("pca結果の解釈", "主成分分析の結果をどう", "主成分分析の結果をどのよう", "主成分分析の結果の見方", "pcaの読み方")):
        return "general_interpretation"
    return None
