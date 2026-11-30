import { describeApiError } from '@/services/api'
import { useEffect, useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Loader2, Sparkles, Volume2, VolumeX } from 'lucide-react'
import { useAppStore } from '@/lib/store'
import api from '@/services/api'
import LlmModelSelector from '@/components/LlmModelSelector'
import type { ContributionResult, ImpactResult } from '@/services/analysisTypes'

// カード本文（リスト・段落など）のMarkdownスタイル
const bodyComponents = {
    p: ({ children }: { children?: React.ReactNode }) => (
        <p className='mb-2 text-sm leading-relaxed text-gray-700 last:mb-0'>{children}</p>
    ),
    ul: ({ children }: { children?: React.ReactNode }) => (
        <ul className='mb-2 space-y-1.5 pl-5 list-disc text-sm last:mb-0'>{children}</ul>
    ),
    ol: ({ children }: { children?: React.ReactNode }) => (
        <ol className='mb-2 space-y-1.5 pl-5 list-decimal text-sm last:mb-0'>{children}</ol>
    ),
    li: ({ children }: { children?: React.ReactNode }) => (
        <li className='leading-relaxed text-gray-700 marker:text-[#e36209]'>{children}</li>
    ),
    strong: ({ children }: { children?: React.ReactNode }) => (
        <strong className='font-semibold text-[#e36209]'>{children}</strong>
    ),
    h4: ({ children }: { children?: React.ReactNode }) => (
        <h4 className='mt-2 mb-1 text-sm font-bold text-gray-900'>{children}</h4>
    ),
    hr: () => <hr className='my-3 border-t border-border' />,
}

type SummaryCard = { title: string; body: string }
type SummarySection = { title: string; intro: string; cards: SummaryCard[] }

function selectContributions(result: ImpactResult | null): { target?: string; contributions?: ContributionResult } {
    const derived = result?.derived_contributions?.['人口増減率']
    if (derived) return { target: '人口増減率', contributions: derived }

    const firstTarget = Object.entries(result?.targets ?? {})[0]
    return firstTarget
        ? { target: firstTarget[0], contributions: firstTarget[1].contributions }
        : {}
}

// LLM出力（## セクション / ### カード）を構造化して、カード表示できる形にする
function parseSummary(md: string): SummarySection[] {
    const sections: SummarySection[] = []
    let section: SummarySection | null = null
    let card: SummaryCard | null = null

    for (const line of md.split('\n')) {
        const h2 = line.match(/^##\s+(.*)/)
        const h3 = line.match(/^###\s+(.*)/)
        if (h2) {
            section = { title: h2[1].trim(), intro: '', cards: [] }
            sections.push(section)
            card = null
        } else if (h3) {
            if (!section) {
                section = { title: '', intro: '', cards: [] }
                sections.push(section)
            }
            card = { title: h3[1].trim(), body: '' }
            section.cards.push(card)
        } else if (card) {
            card.body += line + '\n'
        } else if (section) {
            section.intro += line + '\n'
        }
    }
    return sections
}

type SectionTheme = { bar: string; cardBorder: string; cardHeader: string }

// セクションごとに配色を変える。施策＝オレンジ系 / 読み取れること＝ブルー系。
function themeFor(title: string): SectionTheme {
    if (title.includes('施策')) {
        return {
            bar: 'bg-gradient-to-b from-[#e36209] to-[#f59e0b]',
            cardBorder: 'border-orange-100',
            cardHeader: 'bg-gradient-to-r from-[#e36209] to-[#f59e0b]',
        }
    }
    // 「分析から読み取れること」など（既定）はブルー系
    return {
        bar: 'bg-gradient-to-b from-[#2563eb] to-[#3b82f6]',
        cardBorder: 'border-blue-100',
        cardHeader: 'bg-gradient-to-r from-[#2563eb] to-[#3b82f6]',
    }
}

function SummaryCards({ markdown }: { markdown: string }) {
    const sections = useMemo(() => parseSummary(markdown), [markdown])

    // 想定フォーマットでない場合はそのままMarkdown描画にフォールバック
    if (sections.length === 0) {
        return (
            <div className='text-sm'>
                <ReactMarkdown remarkPlugins={[remarkGfm]} components={bodyComponents}>{markdown}</ReactMarkdown>
            </div>
        )
    }

    return (
        <div className='space-y-7'>
            {sections.map((section, si) => {
                const theme = themeFor(section.title)
                return (
                    <section key={si} className='space-y-3'>
                        {section.title && (
                            <h2 className='flex items-center gap-2.5 text-lg font-bold text-foreground'>
                                <span className={`inline-block h-5 w-1.5 rounded-full ${theme.bar}`} />
                                {section.title}
                            </h2>
                        )}
                        {section.intro.trim() && (
                            <div className='text-sm text-muted-foreground'>
                                <ReactMarkdown remarkPlugins={[remarkGfm]} components={bodyComponents}>{section.intro}</ReactMarkdown>
                            </div>
                        )}
                        {section.cards.length > 0 && (
                            <div className='grid gap-4 md:grid-cols-2'>
                                {section.cards.map((card, ci) => (
                                    <div
                                        key={ci}
                                        className={`flex flex-col overflow-hidden rounded-xl border ${theme.cardBorder} bg-white shadow-sm transition-shadow hover:shadow-md`}
                                    >
                                        <div className={`flex items-center gap-2 px-4 py-2.5 ${theme.cardHeader}`}>
                                            <span className='inline-block h-2 w-2 rounded-full bg-white/90' />
                                            <h3 className='text-sm font-bold tracking-wide text-white'>{card.title}</h3>
                                        </div>
                                        <div className='flex-1 p-4'>
                                            <ReactMarkdown remarkPlugins={[remarkGfm]} components={bodyComponents}>{card.body}</ReactMarkdown>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        )}
                    </section>
                )
            })}
        </div>
    )
}

export default function Summary() {
    const overviewExplanation = useAppStore(s => s.overviewExplanation)
    const overviewRegion = useAppStore(s => s.overviewExplanationRegion)
    const twodmapExplanation = useAppStore(s => s.twodmapExplanation)
    const twodmapRegion = useAppStore(s => s.twodmapExplanationRegion)
    const impactResult = useAppStore(s => s.impactResult)
    const overviewZScores = useAppStore(s => s.overviewZScores)
    const contributionExplanationA = useAppStore(s => s.contributionExplanationA)
    const storedExplanation = useAppStore(s => s.summaryExplanation)
    const storedRegion = useAppStore(s => s.summaryExplanationRegion)
    const setSummaryExplanation = useAppStore(s => s.setSummaryExplanation)
    const setChatUiContext = useAppStore(s => s.setChatUiContext)

    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const [showApiKey, setShowApiKey] = useState(false)
    const [speaking, setSpeaking] = useState(false)

    const region = overviewRegion || twodmapRegion || ''
    const { target, contributions } = selectContributions(impactResult)

    useEffect(() => {
        setChatUiContext({ screen: 'summary', region: region || undefined, target })
    }, [region, target, setChatUiContext])

    // 説明変数ごとの寄与度（偏回帰係数×PCA混合比率）を整理
    const contributionSummary = (() => {
        if (!contributions?.labels || !contributions?.values) return ''
        return contributions.labels
            .map((label, i) => `${label}: ${contributions.values[i] >= 0 ? '+' : ''}${contributions.values[i].toFixed(4)}`)
            .join('\n')
    })()

    // 特徴量の可視化の標準化値を整理
    const zScoreSummary = overviewZScores.length > 0
        ? overviewZScores
            .map(f => `${f.name}[${f.variableType === 'target' ? '目的' : '説明'}]: 標準化値=${f.zScore >= 0 ? '+' : ''}${f.zScore.toFixed(3)}`)
            .join('\n')
        : ''

    const explainMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/summary/explain', {
                api_key: apiKey,
                region,
                overview_text: overviewExplanation,
                twodmap_text: twodmapExplanation,
                contribution_summary: contributionSummary,
                z_score_summary: zScoreSummary,
                contribution_explanation: contributionExplanationA,
                model: useAppStore.getState().llmModel,
            })
            return res.data as { explanation: string }
        },
        onSuccess: (data) => {
            setSummaryExplanation(data.explanation, region)
        },
    })

    const explanation = explainMutation.data?.explanation
        ?? (storedRegion === region && region ? storedExplanation : '')

    const handleSpeak = () => {
        if (!explanation) return
        if (speaking) { window.speechSynthesis.cancel(); setSpeaking(false); return }
        const utt = new SpeechSynthesisUtterance(
            explanation.replace(/#{1,6}\s*/g, '').replace(/[*_`]/g, '')
        )
        utt.lang = 'ja-JP'
        utt.onend = () => setSpeaking(false)
        utt.onerror = () => setSpeaking(false)
        window.speechSynthesis.speak(utt)
        setSpeaking(true)
    }

    const hasSource = !!(overviewExplanation || twodmapExplanation || contributionExplanationA)

    return (
        <div className='space-y-4'>
            <div className='rounded border border-border bg-card p-4 space-y-3'>
                <div className='flex items-center justify-between'>
                    <h2 className='text-lg font-semibold'>AIによる説明</h2>
                    <div className='flex items-center gap-3'>
                        <LlmModelSelector />
                        <button
                            type='button'
                            className='text-xs text-muted-foreground underline hover:text-foreground'
                            onClick={() => setShowApiKey(p => !p)}
                        >
                            {showApiKey ? 'APIキーを隠す' : 'APIキーを入力'}
                        </button>
                    </div>
                </div>

                {showApiKey && (
                    <div className='flex gap-2'>
                        <input
                            type='password'
                            autoComplete='off'
                            placeholder='OpenAI API Key'
                            value={apiKey}
                            onChange={e => {
                                setApiKey(e.target.value)
                                sessionStorage.setItem('openai_api_key', e.target.value)
                            }}
                            className='flex-1 rounded border border-border bg-background px-3 py-2 text-sm'
                        />
                        <button
                            type='button'
                            className='rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:opacity-50'
                            onClick={() => { setApiKey(''); sessionStorage.removeItem('openai_api_key') }}
                            disabled={!apiKey}
                        >クリア</button>
                    </div>
                )}

                {region && (
                    <p className='text-sm text-muted-foreground'>
                        対象地域: <span className='font-medium text-foreground'>{region}</span>
                    </p>
                )}

                {!hasSource && (
                    <p className='text-xs text-muted-foreground'>
                        「現状把握」または「4象限分析」でAI説明を生成してから利用してください。
                    </p>
                )}

                <button
                    type='button'
                    disabled={!apiKey || !hasSource || explainMutation.isPending}
                    onClick={() => explainMutation.mutate()}
                    className='inline-flex items-center gap-2 rounded bg-[#e36209] px-4 py-2 text-sm text-white transition-all hover:bg-[#c45508] disabled:opacity-50 disabled:cursor-not-allowed'
                >
                    {explainMutation.isPending ? (
                        <>
                            <Loader2 className='h-4 w-4 animate-spin' />
                            <span>解説生成中...</span>
                        </>
                    ) : (
                        <>
                            <Sparkles className='h-4 w-4' />
                            <span>LLM説明を生成</span>
                        </>
                    )}
                </button>

                {explainMutation.isError && (
                    <p className='text-sm text-red-500'>
                        {describeApiError(explainMutation.error) ?? 'エラーが発生しました'}
                    </p>
                )}

                {explanation && (
                    <>
                        <button
                            onClick={handleSpeak}
                            className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50'
                        >
                            {speaking ? <VolumeX className='h-3 w-3' /> : <Volume2 className='h-3 w-3' />}
                            {speaking ? '停止' : '読み上げ'}
                        </button>
                        <SummaryCards markdown={explanation} />
                    </>
                )}
            </div>
        </div>
    )
}
