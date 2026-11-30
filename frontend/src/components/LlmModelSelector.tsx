import { useAppStore } from '@/lib/store'

// Role labels are stable UI contracts; model identifiers remain replaceable deployment details.
const MODEL_OPTIONS = [
    { policy: 'fast', value: 'gpt-4o-mini', label: '高速（推奨・低コスト）' },
    { policy: 'balanced', value: 'gpt-4.1-mini', label: 'バランス（より詳細）' },
    { policy: 'deep', value: 'gpt-4.1', label: '深い分析（高コスト・時間がかかる）' },
]

export default function LlmModelSelector() {
    const llmModel = useAppStore(s => s.llmModel)
    const setLlmModel = useAppStore(s => s.setLlmModel)
    const isKnownModel = MODEL_OPTIONS.some((option) => option.value === llmModel)

    return (
        <label className="flex items-center gap-1 text-xs text-muted-foreground">
            <span>モデル</span>
            <select
                value={llmModel}
                onChange={(e) => setLlmModel(e.target.value)}
                className="rounded border border-border bg-background px-2 py-1 text-xs"
                aria-label="AI応答モード"
            >
                {!isKnownModel && <option value={llmModel}>従来の設定（{llmModel}）</option>}
                {MODEL_OPTIONS.map((opt) => (
                    <option key={opt.policy} value={opt.value}>{opt.label}</option>
                ))}
            </select>
        </label>
    )
}
