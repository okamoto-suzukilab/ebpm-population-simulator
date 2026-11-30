const CAVEAT_LABELS: Record<string, string> = {
    stale_context: "分析結果が更新されたため、もう一度質問してください。",
    invalid_structured_answer: "回答の形式を確認できなかったため、確認済みの内容を表示しています。",
    omitted_ungrounded_claims: "根拠を確認できない記述を除外しました。",
    omitted_metrics: "一部の指標は有効な値がないため除外しました。",
    capability_failed: "分析結果を安全に取得できませんでした。",
    missing_compare_region: "比較地域を選択してください。",
}

export function translateCaveatsForDisplay(caveats: string[]): string[] {
    return caveats.flatMap((caveat) => {
        const hasTranslation = Object.prototype.hasOwnProperty.call(CAVEAT_LABELS, caveat)
        if (hasTranslation) return [CAVEAT_LABELS[caveat]]
        if (/^[a-z0-9_]+$/.test(caveat)) return []
        return [caveat]
    })
}
