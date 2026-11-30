import AnalysisBlock from '@/components/AnalysisBlock'
import { describeApiError } from '@/services/api'
import { useEffect, useMemo, useState } from 'react'
import { useAppStore } from '@/lib/store'
import { useQuery, useMutation } from '@tanstack/react-query'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Loader2, Sparkles, Volume2, VolumeX } from 'lucide-react'
import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    Tooltip,
    Legend,
    ResponsiveContainer,
    CartesianGrid,
    Cell,
    RadarChart,
    Radar,
    PolarGrid,
    PolarAngleAxis,
    PolarRadiusAxis,
    ScatterChart,
    Scatter,
    ZAxis,
    ReferenceLine,
} from 'recharts'
import api from '@/services/api'
import LlmModelSelector from '@/components/LlmModelSelector'
import kpiTree from '@/assets/KPI_tree.png'

type OverviewOptions = {
    region_column: string
    regions: string[]
    metrics: string[]
}

type RegionMetric = {
    metric: string
    selected_value: number | null
    compare_value: number | null
    mean: number
    diff_from_mean: number | null
    diff_vs_compare: number | null
    rank: number | null
    deviation_score: number | null
    compare_deviation_score: number | null
}

type RegionOverview = {
    region_column: string
    selected_region: string
    compare_region: string | null
    metrics: RegionMetric[]
}

type PyramidEntry = {
    age_group: number
    male: number
    female: number
}

type PyramidData = {
    region: string
    data: PyramidEntry[]
}

type CauseFeature = {
    name: string
    z_score: number
    raw_value: number
    mean: number
    std: number
    variable_type: 'target' | 'explanatory'
    rank: number | null
    n_total: number
}

type CauseFeaturesResponse = {
    region: string
    features: CauseFeature[]
}

type MigrationRecord = {
    region: string
    population: number | null
    total_migration: number | null
    young_male_migration: number | null
    young_female_migration: number | null
    young_total_migration: number | null
    total_migration_rate: number | null
    young_migration_rate: number | null
    young_male_migration_rate: number | null
    young_female_migration_rate: number | null
    male_ratio: number | null
    female_ratio: number | null
}

type MigrationSelected = {
    region: string
    total_migration_rate: number | null
    young_migration_rate: number | null
    male_ratio: number | null
    female_ratio: number | null
    total_rank: number | null
    young_rank: number | null
    total_count: number
}

type MigrationResponse = {
    region_column: string
    regions: string[]
    records: MigrationRecord[]
    selected: MigrationSelected | null
}

// 転出数の積み上げ棒グラフ用ツールチップ。
// 全年代／15-39才の2本を1つの積み上げ棒で分離するため、各行には値0のダミー系列が含まれる。
// 共有ツールチップだとダミーの「0人」が並んで15-39才がゼロに見えるため、値が0・null の項目は非表示にする。
function MigrationTooltip({ active, payload, label }: {
    active?: boolean
    label?: string
    payload?: { name?: string; value?: number | null; color?: string }[]
}) {
    if (!active || !payload?.length) return null
    const items = payload.filter((p) => p.value != null && p.value !== 0)
    if (!items.length) return null
    return (
        <div className="rounded border border-border bg-card px-3 py-2 text-sm shadow-sm">
            <p className="mb-1 font-medium text-foreground">{label}</p>
            {items.map((p) => (
                <p key={p.name} style={{ color: p.color }}>
                    {p.name}：{Number(p.value).toLocaleString('ja-JP')}人
                </p>
            ))}
        </div>
    )
}

function formatNumber(value: number | null | undefined) {
    if (value === null || value === undefined || Number.isNaN(value)) return '-'
    return value.toLocaleString('ja-JP', { maximumFractionDigits: 2 })
}

function formatPercent(value: number | null | undefined) {
    if (value === null || value === undefined || Number.isNaN(value)) return '-'
    return `${(value * 100).toLocaleString('ja-JP', { maximumFractionDigits: 2 })}%`
}

export default function Overview() {
    const selectedRegion = useAppStore(s => s.overviewSelectedRegion)
    const setSelectedRegion = useAppStore(s => s.setOverviewSelectedRegion)
    const defaultRegion = useAppStore(s => s.defaultRegion)
    const compareRegion = useAppStore(s => s.overviewCompareRegion)
    const setCompareRegion = useAppStore(s => s.setOverviewCompareRegion)
    const storedExplanation = useAppStore(s => s.overviewExplanation)
    const storedExplanationRegion = useAppStore(s => s.overviewExplanationRegion)
    const setOverviewZScores = useAppStore(s => s.setOverviewZScores)
    const setOverviewExplanation = useAppStore(s => s.setOverviewExplanation)

    const [regionMenuOpen, setRegionMenuOpen] = useState(false)
    const [compareMenuOpen, setCompareMenuOpen] = useState(false)
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const [showApiKeyInput, setShowApiKeyInput] = useState(false)


    useEffect(() => {
        if (defaultRegion) {
            setSelectedRegion(defaultRegion)
        }
    }, [defaultRegion, setSelectedRegion])

    useEffect(() => {
        const handler = (e: KeyboardEvent) => {
            if (e.key === 'Escape') {
                setRegionMenuOpen(false)
                setCompareMenuOpen(false)
            }
        }
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [])

    const handleApiKeyChange = (value: string) => {
        setApiKey(value)
        if (value) {
            sessionStorage.setItem('openai_api_key', value)
        } else {
            sessionStorage.removeItem('openai_api_key')
        }
    }

    const handleClearApiKey = () => {
        setApiKey('')
        sessionStorage.removeItem('openai_api_key')
    }


    const optionsQuery = useQuery<OverviewOptions>({
        queryKey: ['overview-options'],
        queryFn: async () => {
            const res = await api.get('/api/overview/options')
            return res.data
        },
    })

    const regions = optionsQuery.data?.regions ?? []

    const effectiveSelectedRegion = selectedRegion || defaultRegion || (regions.length > 0 ? regions[0] : '')



    const regionQuery = useQuery<RegionOverview>({
        queryKey: ['region-overview', effectiveSelectedRegion, compareRegion],
        enabled: !!effectiveSelectedRegion,
        queryFn: async () => {
            const res = await api.get('/api/overview/region', {
                params: {
                    region: effectiveSelectedRegion,
                    compare_region: compareRegion || undefined,
                },
            })
            return res.data
        },
    })

    const pyramidAvailableQuery = useQuery<{ available: boolean }>({
        queryKey: ['pyramid-available'],
        queryFn: async () => {
            const res = await api.get('/api/overview/pyramid/available')
            return res.data
        },
    })

    const pyramidQuery = useQuery<PyramidData>({
        queryKey: ['pyramid', effectiveSelectedRegion],
        enabled: !!effectiveSelectedRegion && pyramidAvailableQuery.data?.available === true,
        queryFn: async () => {
            const res = await api.get('/api/overview/pyramid', {
                params: { region: effectiveSelectedRegion },
            })
            return res.data
        },
    })

    const causesAvailableQuery = useQuery<{ available: boolean }>({
        queryKey: ['causes-available'],
        queryFn: async () => {
            const res = await api.get('/api/overview/causes/available')
            return res.data
        },
    })

    const causesQuery = useQuery<CauseFeaturesResponse>({
        queryKey: ['causes', effectiveSelectedRegion],
        enabled: !!effectiveSelectedRegion && causesAvailableQuery.data?.available === true,
        queryFn: async () => {
            const res = await api.get('/api/overview/causes', {
                params: { region: effectiveSelectedRegion },
            })
            return res.data
        },
    })

    const filteredMetrics = regionQuery.data?.metrics ?? []

    const causeChartData = useMemo(() => {
        const features = causesQuery.data?.features ?? []
        const data = features.map((feature) => ({
            name: feature.name,
            zScore: feature.z_score,
            rawValue: feature.raw_value,
            mean: feature.mean,
            std: feature.std,
            variableType: feature.variable_type,
            rank: feature.rank,
            nTotal: feature.n_total,
            fill: feature.variable_type === 'target' ? '#e36209' : '#2563eb',
        }))
        return data
    }, [causesQuery.data])

    useEffect(() => {
        if (causeChartData.length > 0) {
            setOverviewZScores(causeChartData.map(d => ({ name: d.name, zScore: d.zScore, variableType: d.variableType })))
        }
    }, [causeChartData, setOverviewZScores])


    const migrationAvailableQuery = useQuery<{ available: boolean }>({
        queryKey: ['migration-available'],
        queryFn: async () => {
            const res = await api.get('/api/overview/migration/available')
            return res.data
        },
    })

    const migrationQuery = useQuery<MigrationResponse>({
        queryKey: ['migration', effectiveSelectedRegion],
        enabled: !!effectiveSelectedRegion && migrationAvailableQuery.data?.available === true,
        queryFn: async () => {
            const res = await api.get('/api/overview/migration', {
                params: { region: effectiveSelectedRegion },
            })
            return res.data
        },
    })
    const explainMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/overview/explain', {
                api_key: apiKey,
                region: effectiveSelectedRegion,
                compare_region: compareRegion || null,
                model: useAppStore.getState().llmModel,
            })
            return res.data as { explanation: string }
        },
        onSuccess: (data) => {
            setOverviewExplanation(data.explanation, effectiveSelectedRegion)
        },
    })

    const displayedExplanation = explainMutation.data?.explanation
        ?? (storedExplanationRegion === effectiveSelectedRegion ? storedExplanation : '')

    const [rankingFeature, setRankingFeature] = useState<string | null>(null)

    const rankingQuery = useQuery<{
        feature: string
        unit: string | null
        mean: number | null
        selected_region: string
        selected_ranking: number | null
        selected_value: number | null
        items: { rank: number; region: string; value: number }[]
    }>({
        queryKey: ['overview-ranking', rankingFeature, effectiveSelectedRegion],
        enabled: !!rankingFeature && !!effectiveSelectedRegion,
        queryFn: async () => (await api.get('/api/overview/ranking', {
            params: { feature: rankingFeature, region: effectiveSelectedRegion },
        })).data,
    })

    const [speaking, setSpeaking] = useState(false)
    const handleSpeak = () => {
        const text = displayedExplanation
        if (!text) return
        if (speaking) {
            window.speechSynthesis.cancel()
            setSpeaking(false)
            return
        }
        const utt = new SpeechSynthesisUtterance(text.replace(/#{1,6}\s*/g, '').replace(/[*_`]/g, ''))
        utt.lang = 'ja-JP'
        utt.onend = () => setSpeaking(false)
        utt.onerror = () => setSpeaking(false)
        window.speechSynthesis.speak(utt)
        setSpeaking(true)
    }

    const selectedMigrationRecord = migrationQuery.data?.records.find(
        (record) => record.region === effectiveSelectedRegion,
    ) ?? null

    const selectedMigrationBarData = useMemo(() => {
        if (!selectedMigrationRecord) return []
        return [
            { name: '全年代', male: 0, female: 0, total: selectedMigrationRecord.total_migration ?? 0 },
            { name: '15-39才', male: selectedMigrationRecord.young_male_migration ?? 0, female: selectedMigrationRecord.young_female_migration ?? 0, total: 0, },
        ]
    }, [selectedMigrationRecord])

    const markdownComponents = {
        h1: ({ children}: { children?: React.ReactNode }) => (
            <h1 className="mb-3 mt-2 text-sm font-bold text-foreground">{children}</h1>
        ),
        h2: ({ children}: { children?: React.ReactNode }) => (
            <h2 className="mb-2 mt-4 text-lg font-semibold text-foreground border-b border-border pb-1">
                {children}
            </h2>
        ),
        h3: ({ children}: { children?: React.ReactNode }) => (
            <h3 className='mb-2 mt-3 text-base font-semibold text-foreground'>{children}</h3>
        ),
        p: ({ children}: { children?: React.ReactNode }) => (
            <p className="mb-2 text-sm text-foreground">{children}</p>
        ),
        ul: ({ children}: { children?: React.ReactNode }) => (
            <ul className="mb-3 ml-5 list-disc space-y-1 text-sm">{children}</ul>
        ),
        ol: ({ children}: { children?: React.ReactNode }) => (
            <ol className="mb-3 ml-5 list-decimal space-y-1 text-sm">{children}</ol>
        ),
        li: ({ children}: { children?: React.ReactNode }) => (
            <li className='leading-relaxed text-foreground'>{children}</li>
        ),
        strong: ({ children}: { children?: React.ReactNode }) => (
            <strong className="font-bold text-[#e36209]">{children}</strong>
        ),
        em : ({ children}: { children?: React.ReactNode }) => (
            <em className="italic text-muted-foreground">{children}</em>
        ),
        code: ({ children}: { children?: React.ReactNode }) => (
            <code className="rounded bg-muted px-1 py-0.5 text-xs font-mono text-[#e36209]">{children}</code>
        ),
        blockquote: ({ children}: { children?: React.ReactNode }) => (
            <blockquote className="border-l-4 border-[#e36209] bg-muted/50 px-3 py-2 text-sm italic">
                {children}
            </blockquote>
        ),
        hr: () => <hr className="my-4 border-t border-border" />,
        table: ({ children}: { children?: React.ReactNode }) => (
            <div className='overflow-x-auto my-3'>
                <table className='min-w-full border-collapse text-sm'>{children}</table>
            </div>
        ),
        th: ({ children}: { children?: React.ReactNode }) => (
            <th className='border border-border bg-muted px-3 py-2 text-left font-semibold'>
                {children}
            </th>
        ),
        td: ({ children}: { children?: React.ReactNode }) => (
            <td className="border border-border px-3 py-2">{children}</td>
        ),
    }

    if (optionsQuery.isError || !optionsQuery.data) {
        return <p className="text-red-500">Overview の初期データ取得に失敗しました。</p>
    }

    if (regionQuery.isLoading) {
        return <p className="text-muted-foreground">地域データを読み込み中...</p>
    }

    if (regionQuery.isError || !regionQuery.data) {
        return <p className="text-red-500">選択した地域データの取得に失敗しました。</p>
    }

    return (
        <div className="space-y-8">
            <div>
                <img src={kpiTree} alt="KPI ツリー" className="mx-auto w-full max-w-2xl" />
            </div>

            <div>
                <h1 className="text-2xl font-bold">Overview</h1>
                <p className="text-sm text-muted-foreground">
                    地域ごとの主要指標を一覧とグラフで確認できます。
                </p>
            </div>

            <div className="grid gap-4 md:grid-cols-2">
                <div className="relative">
                    <button
                        type="button"
                        className="w-full rounded border border-border bg-background px-3 py-2 text-left"
                        onClick={() => setRegionMenuOpen((prev) => !prev)}
                    >
                        {effectiveSelectedRegion || '地域を選択'}
                    </button>

                    {regionMenuOpen && (
                        <div className="absolute left-0 top-full z-50 mt-1 w-full rounded border border-border bg-card shadow-lg">
                            {regions.map((region) => (
                                <button
                                    key={region}
                                    type="button"
                                    className="block w-full px-3 py-2 text-left hover:bg-muted"
                                    onClick={() => {
                                        setSelectedRegion(region)
                                        setRegionMenuOpen(false)
                                    }}
                                >
                                    {region}
                                </button>
                            ))}
                        </div>
                    )}
                </div>

                <div className="relative">
                    <button
                        type="button"
                        className="w-full rounded border border-border bg-background px-3 py-2 text-left"
                        onClick={() => setCompareMenuOpen((prev) => !prev)}
                    >
                        {compareRegion || '比較なし'}
                    </button>

                    {compareMenuOpen && (
                        <div className="absolute left-0 top-full z-50 mt-1 w-full rounded border border-border bg-card shadow-lg">
                            <button
                                type="button"
                                className="block w-full px-3 py-2 text-left hover:bg-muted"
                                onClick={() => {
                                    setCompareRegion('')
                                    setCompareMenuOpen(false)
                                }}
                            >
                                比較なし
                            </button>

                            {regions
                                .filter((region) => region !== effectiveSelectedRegion)
                                .map((region) => (
                                    <button
                                        key={region}
                                        type="button"
                                        className="block w-full px-3 py-2 text-left hover:bg-muted"
                                        onClick={() => {
                                            setCompareRegion(region)
                                            setCompareMenuOpen(false)
                                        }}
                                    >
                                        {region}
                                    </button>
                                ))}
                        </div>
                    )}
                </div>
            </div>

            <div className="rounded border border-border bg-card p-4 space-y-3">
                <div className="flex items-center justify-between">
                    <h2 className="text-lg font-semibold">AIによる説明</h2>
                    <div className="flex items-center gap-3">
                        <LlmModelSelector />
                        <button
                            type="button"
                            className="text-xs text-muted-foreground underline hover:text-foreground"
                            onClick={() => setShowApiKeyInput((prev) => !prev)}
                        >
                            {showApiKeyInput ? 'APIキーを隠す' : 'APIキーを入力'}
                        </button>
                    </div>
                </div>

                {showApiKeyInput && (
                    <div className='flex gap-2'>
                        <input
                        type="password"
                        autoComplete="off"
                        value={apiKey}
                        onChange={(e) => handleApiKeyChange(e.target.value)}
                        placeholder="OpenAI API Key"
                        className="flex-1 rounded border border-border bg-background px-3 py-2 text-sm"
                    />
                    <button
                        type="button"
                        className= "rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
                        onClick={handleClearApiKey}
                        disabled={!apiKey}
                    >クリア</button>
                    </div>
                )}
                <div className='flex items-center gap-3'>
                    <button
                        type="button"
                        className="inline-flex items-center gap-2 rounded bg-[#e36209] px-4 py-2 text-sm text-white transition-all hover:bg-[#c45508] disabled:opacity-50 disabled:cursor-not-allowed"
                        onClick={() => explainMutation.mutate()}
                        disabled={!apiKey || explainMutation.isPending || !effectiveSelectedRegion}
                    >
                        {explainMutation.isPending ?(
                            <>
                                <Loader2 className="h-4 w-4 animate-spin" />
                                <span>解説生成中...</span>
                            </>
                        ) : (
                            <>
                                <Sparkles className="h-4 w-4" />
                                <span>LLM説明を生成</span>
                            </>
                        )}
                    </button>
                    {!apiKey && (
                        <p className="text-xs text-muted-foreground">
                            右上の「APIキー設定」からキーを入力してください。
                        </p>
                    )}
                </div>


                {explainMutation.isError && (
                    <p className="text-red-500">
                        {describeApiError(explainMutation.error) ??
                            '解説の生成に失敗しました。API キーを確認してください。'}
                    </p>
                )}

                {explainMutation.isPending && (
                    <div className='space-y-3 rounded border border-border bg-background p-4'>
                        <div className="flex items-center gap-2 text-sm text-muted-foreground">
                            <div className='flex gap-1'>
                                <span className='h-2 w-2 animate-bounce rounded-full bg-[#e36209] [animation-delay:-0.3s]'></span>
                                <span className='h-2 w-2 animate-bounce rounded-full bg-[#e36209] [animation-delay:-0.15s]'></span>
                                <span className='h-2 w-2 animate-bounce rounded-full bg-[#e36209]'></span>
                            </div>
                            <span>AIが地域の特徴を分析しています...</span>
                        </div>

                        <div className='space-y-2'>
                            <div className='skeleton-shimmer h-4 w-3/4 rounded'/>
                            <div className='skeleton-shimmer h-4 w-full rounded'/>
                            <div className='skeleton-shimmer h-4 w-5/6 rounded'/>
                            <div className='skeleton-shimmer h-4 w-2/3 rounded'/>
                            <div className='h-2'/>
                            <div className="skeleton-shimmer h-4 w-4/5 rounded" />
                            <div className="skeleton-shimmer h-4 w-full rounded" />
                            <div className="skeleton-shimmer h-4 w-3/5 rounded" />
                        </div>
                    </div>
                )}

                {displayedExplanation && (
                    <>
                        <button
                            onClick={handleSpeak}
                            className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50'
                        >
                            {speaking ? <VolumeX className='h-3 w-3' /> : <Volume2 className='h-3 w-3' />}
                            {speaking ? '停止' : '読み上げ'}
                        </button>
                        <div className="animate-in fade-in slide-in-from-bottom-2 duration-500 rounded border border-border bg-background p-4">
                            <ReactMarkdown
                                remarkPlugins={[remarkGfm]}
                                components={markdownComponents}
                            >
                                {displayedExplanation}
                            </ReactMarkdown>
                        </div>
                    </>
                )}

            </div>



            <AnalysisBlock className="overflow-x-auto" id="overview.metric_table" name={'指標表'} conditions={{ ...(effectiveSelectedRegion ? { 地域: effectiveSelectedRegion } : {}), ...(compareRegion ? { 比較地域: compareRegion } : {}) }}>
                <table className="min-w-full border-collapse text-sm">
                    <thead>
                        <tr className="bg-muted">
                            <th className="border border-border px-3 py-2 text-left">指標</th>
                            <th className="border border-border px-3 py-2 text-right">
                                {regionQuery.data.selected_region}
                            </th>
                            {regionQuery.data.compare_region && (
                                <th className="border border-border px-3 py-2 text-right">
                                    {regionQuery.data.compare_region}
                                </th>
                            )}
                            <th className="border border-border px-3 py-2 text-right">平均</th>
                            <th className="border border-border px-3 py-2 text-right">平均との差</th>
                            {regionQuery.data.compare_region && (
                                <th className="border border-border px-3 py-2 text-right">比較差</th>
                            )}
                            <th className="border border-border px-3 py-2 text-right">順位</th>
                            <th className="border border-border px-3 py-2 text-right">偏差値</th>
                        </tr>
                    </thead>
                    <tbody>
                        {filteredMetrics.map((metric) => (
                            <tr key={metric.metric} className="hover:bg-muted">
                                <td className="border border-border px-3 py-2 text-left font-medium">
                                    {metric.metric}
                                </td>
                                <td className="border border-border px-3 py-2 text-right">
                                    {formatPercent(metric.selected_value)}
                                </td>
                                {regionQuery.data.compare_region && (
                                    <td className="border border-border px-3 py-2 text-right">
                                        {formatPercent(metric.compare_value)}
                                    </td>
                                )}
                                <td className="border border-border px-3 py-2 text-right">
                                    {formatPercent(metric.mean)}
                                </td>
                                <td className="border border-border px-3 py-2 text-right">
                                    {formatPercent(metric.diff_from_mean)}
                                </td>
                                {regionQuery.data.compare_region && (
                                    <td className="border border-border px-3 py-2 text-right">
                                        {formatPercent(metric.diff_vs_compare)}
                                    </td>
                                )}
                                <td className="border border-border px-3 py-2 text-right">
                                    {metric.rank ?? '-'}
                                </td>
                                <td className="border border-border px-3 py-2 text-right">
                                    {metric.deviation_score != null ? metric.deviation_score.toFixed(1) : '-'}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </AnalysisBlock>

            <AnalysisBlock id="overview.deviation_radar" name={'偏差値レーダー'} conditions={{ ...(effectiveSelectedRegion ? { 地域: effectiveSelectedRegion } : {}), ...(compareRegion ? { 比較地域: compareRegion } : {}) }}>
                <p className="mb-3 text-sm text-muted-foreground">指標ごとの比較グラフ（レーダーチャート）</p>
                <div className="rounded border border-border bg-card p-4">
                    <ResponsiveContainer width="100%" height={460}>
                        <RadarChart
                            data={filteredMetrics.map((metric) => ({
                                metric: metric.metric,
                                selected: metric.deviation_score != null
                                    ? +metric.deviation_score.toFixed(1)
                                    : 50,
                                compare: metric.compare_deviation_score != null
                                    ? +metric.compare_deviation_score.toFixed(1)
                                    : 50,
                                mean: 50,
                            }))}
                            outerRadius="75%"
                        >
                            <PolarGrid />
                            <PolarAngleAxis dataKey="metric" tick={{ fontSize: 12 }} />
                            <PolarRadiusAxis tick={{ fontSize: 10 }} domain={[20, 80]} />
                            <Tooltip formatter={(value) => `${Number(value).toFixed(1)}`} />
                            <Legend />
                            <Radar
                                name={regionQuery.data.selected_region}
                                dataKey="selected"
                                stroke="#e36209"
                                fill="#e36209"
                                fillOpacity={0.35}
                            />
                            {regionQuery.data.compare_region && (
                                <Radar
                                    name={regionQuery.data.compare_region}
                                    dataKey="compare"
                                    stroke="#2563eb"
                                    fill="#2563eb"
                                    fillOpacity={0.25}
                                />
                            )}
                            <Radar
                                name="平均 (50)"
                                dataKey="mean"
                                stroke="#64748b"
                                fill="#64748b"
                                fillOpacity={0.15}
                            />
                        </RadarChart>
                    </ResponsiveContainer>
                </div>
            </AnalysisBlock>

            {pyramidAvailableQuery.data?.available && pyramidQuery.isError && (
                <p className="text-red-500">人口ピラミッドの取得に失敗しました。</p>
            )}

            {pyramidAvailableQuery.data?.available && pyramidQuery.data && (
                <AnalysisBlock id="overview.population_pyramid" name={'人口ピラミッド'} conditions={{ ...(effectiveSelectedRegion ? { 地域: effectiveSelectedRegion } : {}) }}>
                    <h2 className="mb-3 text-lg font-semibold">
                        人口ピラミッド - {effectiveSelectedRegion}
                    </h2>
                    <div className="rounded border border-border bg-card p-4">
                        <ResponsiveContainer
                            width="100%"
                            height={Math.max(
                                300,
                                pyramidQuery.data.data.filter((d) => d.age_group >= 1).length * 10
                            )}
                        >
                            <BarChart
                                data={[...pyramidQuery.data.data]
                                    .filter((d) => d.age_group >= 1)
                                    .sort((a, b) => b.age_group - a.age_group)}
                                layout="vertical"
                                margin={{ top: 16, right: 30, left: 30, bottom: 16 }}
                            >
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis
                                    type="number"
                                    tickFormatter={(value) => Math.abs(Number(value)).toLocaleString()}
                                />
                                <YAxis
                                    type="category"
                                    dataKey="age_group"
                                    tick={{ fontSize: 11 }}
                                    tickFormatter={(value) => Math.abs(Number(value)).toLocaleString()}
                                />
                                <Tooltip
                                    formatter={(value) =>
                                        [`${Math.abs(Number(value)).toLocaleString()} 名`]
                                    }
                                    labelFormatter={(label) => `${label} 歳`}
                                />
                                <Bar dataKey="male" fill="#2563eb" name="男性" barSize={8} />
                                <Bar dataKey="female" fill="#e36209" name="女性" barSize={8} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </AnalysisBlock>
            )}

            {causesAvailableQuery.data?.available && causesQuery.isError && (
                <p className="text-red-500">原因と考えられる指標の取得に失敗しました。</p>
            )}

            {causesAvailableQuery.data?.available && causesQuery.data && (
                <AnalysisBlock id="overview.cause_features" name={'特徴量の可視化'} conditions={{ ...(effectiveSelectedRegion ? { 地域: effectiveSelectedRegion } : {}) }}>
                    <h2 className="mb-3 text-lg font-semibold">
                        特徴量の可視化 - {effectiveSelectedRegion}
                    </h2>

                    <div className="rounded border border-border bg-card p-4">
                        <ResponsiveContainer
                            width="100%"
                            height={Math.max(500, causeChartData.length * 30)}
                        >
                            <BarChart
                                data={causeChartData}
                                layout="vertical"
                                margin={{ top: 16, right: 30, left: 80, bottom: 16 }}
                            >
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis type="number" />
                                <YAxis
                                    type="category"
                                    dataKey="name"
                                    width={220}
                                    tick={{ fontSize: 11 }}
                                />
                                <Tooltip
                                    content={({ payload, label }) => {
                                        if (!payload || payload.length === 0) return null
                                        const d = payload[0].payload
                                        return (
                                            <div className='rounded bg-white border border-border px-3 py-2 text-xs shadow'>
                                                <p className='mb-1 font-semibold'>{label}</p>
                                                <p>標準化値：{formatNumber(d.zScore)}</p>
                                                <p>実測値：{formatNumber(d.rawValue)}</p>
                                                <p>平均値：{formatNumber(d.mean)}</p>
                                                {d.rank != null && (
                                                    <p>順位：{d.rank} / {d.nTotal}</p>
                                                )}
                                            </div>
                                        )
                                    }}
                                />
                                <Bar dataKey="zScore" cursor="pointer" onClick={(_entry, index) => {
                                    const feature = causeChartData[index]?.name
                                    if (feature) setRankingFeature(feature)
                                }}>
                                    {causeChartData.map((entry) => (
                                        <Cell key={entry.name} fill={entry.fill} />
                                    ))}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </AnalysisBlock>
            )}

            {/* ===== ランキングモーダル ===== */}
            {rankingFeature && (
                <FeatureRankingModal
                    feature={rankingFeature}
                    ranking={rankingQuery.data}
                    loading={rankingQuery.isLoading}
                    selectedRegion={effectiveSelectedRegion}
                    defaultRegion={defaultRegion}
                    onClose={() => setRankingFeature(null)}
                />
            )}

            {/* ===== 県外転出状況 ===== */}
            {migrationAvailableQuery.data?.available && migrationQuery.isError && (
                <p className="text-red-500">県外転出状況の取得に失敗しました。</p>
            )}

            {migrationAvailableQuery.data?.available && migrationQuery.data && (
                <AnalysisBlock className="space-y-8" id="overview.prefecture_outflow" name={'県外転出状況'} conditions={{ ...(effectiveSelectedRegion ? { 地域: effectiveSelectedRegion } : {}) }}>
                    <h2 className="text-lg font-semibold">
                        県外転出状況 - {effectiveSelectedRegion}
                    </h2>

                    {/* サマリーカード */}
                    {migrationQuery.data.selected && (
                        <div className="grid gap-4 md:grid-cols-4">
                            {[
                                {
                                    label: '全年代転出率',
                                    value: migrationQuery.data.selected.total_migration_rate,
                                    rank: migrationQuery.data.selected.total_rank,
                                },
                                {
                                    label: '15-39才転出率',
                                    value: migrationQuery.data.selected.young_migration_rate,
                                    rank: migrationQuery.data.selected.young_rank,
                                },
                                {
                                    label: 'うち男性比率',
                                    value: migrationQuery.data.selected.male_ratio,
                                    rank: null,
                                },
                                {
                                    label: 'うち女性比率',
                                    value: migrationQuery.data.selected.female_ratio,
                                    rank: null,
                                },
                            ].map((card) => (
                                <div
                                    key={card.label}
                                    className="rounded border border-border bg-card p-4 text-center"
                                >
                                    <p className="text-xs text-muted-foreground">{card.label}</p>
                                    <p className="text-2xl font-bold">
                                        {card.value != null
                                            ? `${(card.value * 100).toFixed(2)}%`
                                            : '-'}
                                    </p>
                                    {card.rank != null && (
                                        <p className="text-xs text-muted-foreground">
                                            {card.rank} / {migrationQuery.data.selected!.total_count} 位
                                        </p>
                                    )}
                                </div>
                            ))}
                        </div>
                    )}

                    {/* 転出数（選択市町村のみ） */}
                    {selectedMigrationRecord && (
                        <div className="rounded border border-border bg-card p-4">
                            <p className="mb-3 text-sm font-medium">
                                転出数 - {effectiveSelectedRegion}
                            </p>
                            <ResponsiveContainer width="100%" height={280}>
                                <BarChart
                                    data={selectedMigrationBarData}
                                    layout="vertical"
                                    margin={{ top: 16, right: 30, left: 40, bottom: 16 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" />
                                    <XAxis
                                        type="number"
                                        tickFormatter={(v) => Number(v).toLocaleString()}
                                    />
                                    <YAxis
                                        type="category"
                                        dataKey="name"
                                        width={120}
                                        tick={{ fontSize: 12 }}
                                    />
                                    <Tooltip content={<MigrationTooltip />} />
                                    <Bar dataKey="total" stackId="m" fill='#64748b'  name="全年代" barSize={20}/>
                                    <Bar dataKey="male" stackId="m" fill="#2563eb" name="15-39才 男性" barSize={20} />
                                    <Bar dataKey="female" stackId="m" fill="#e36209" name="15-39才 女性" barSize={20} />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    )}
                </AnalysisBlock>
            )}
        </div>
    )
}

function FeatureRankingModal({ feature, ranking, loading, selectedRegion, defaultRegion, onClose }: {
    feature: string
    ranking: { feature: string; mean: number | null; selected_region: string; selected_ranking: number | null; selected_value: number | null; items: { rank: number; region: string; value: number }[] } | undefined
    loading: boolean
    selectedRegion: string
    defaultRegion: string
    onClose: () => void
}) {
    useEffect(() => {
        const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [onClose])

    return (
        <div className='fixed inset-0 z-40 flex items-center justify-center bg-black/40' onClick={onClose}>
            <AnalysisBlock className='bg-white rounded-lg shadow-xl p-6 w-[700px] max-w-[95vw] space-y-3' onClick={e => e.stopPropagation()} id="overview.feature_ranking" name={`${feature} の市町村ランキング`} conditions={{ ...(feature ? { 指標: feature } : {}), ...(selectedRegion ? { 地域: selectedRegion } : {}) }} isModal>
                <div className='flex items-start justify-between'>
                    <div>
                        <h2 className='text-lg font-semibold'>{feature} の市町村ランキング</h2>
                        {ranking && (
                            <p className='text-sm text-muted-foreground'>
                                {ranking.selected_region}：{
                                    ranking.selected_ranking != null
                                        ? `全${ranking.items.length}地域中${ranking.selected_ranking}位`
                                        : '順位不明'
                                }
                                {ranking.selected_value != null && ` （値 ${ranking.selected_value.toFixed(2)} / 平均 ${ranking.mean?.toFixed(2)}）`}
                            </p>
                        )}
                    </div>
                    <button type='button' onClick={onClose} className='text-gray-400 hover:text-gray-700 text-xl leading-none'>✕</button>
                </div>

                {loading && <div className='text-muted-foreground'>読み込み中...</div>}

                {ranking && ranking.items.length > 0 && (
                    <ResponsiveContainer width='100%' height={320}>
                        <ScatterChart margin={{ top: 20, right: 30, bottom: 40, left: 60 }}>
                            <CartesianGrid strokeDasharray='3 3' />
                            <XAxis type='number' dataKey='rank' name='順位'
                                domain={[1, ranking.items.length]} allowDecimals={false}
                                tick={{ fontSize: 12 }}
                                label={{ value: '順位', position: 'insideBottom', offset: -10, style: { fontSize: 14, fontWeight: 600 } }}
                            />
                            <YAxis type='number' dataKey='value' name='値'
                                tick={{ fontSize: 12 }}
                                label={{ value: feature, angle: -90, position: 'insideLeft', offset: -5, style: { fontSize: 14, fontWeight: 600, textAnchor: 'middle' } }}
                            />
                            <ZAxis range={[60, 60]} />
                            {ranking.mean != null && (
                                <ReferenceLine y={ranking.mean} stroke='#64748b' strokeDasharray='4 4'
                                    label={{ value: `平均 ${ranking.mean.toFixed(2)}`, position: 'right', fill: '#64748b', fontSize: 11 }} />
                            )}
                            <Tooltip isAnimationActive={false} cursor={{ strokeDasharray: '3 3' }}
                                content={({ payload }) => {
                                    const p = payload?.[0]?.payload as { rank: number; region: string; value: number } | undefined
                                    if (!p) return null
                                    return (
                                        <div className='rounded bg-white border border-border p-2 text-xs shadow'>
                                            <div className='font-semibold'>{p.region}</div>
                                            <div>順位: {p.rank}位</div>
                                            <div>値: {p.value.toFixed(3)}</div>
                                        </div>
                                    )
                                }}
                            />
                            <Scatter data={ranking.items.filter(i => i.region !== selectedRegion && i.region !== defaultRegion)} fill='#94a3b8' />
                            {defaultRegion && defaultRegion !== selectedRegion && (
                                <Scatter data={ranking.items.filter(i => i.region === defaultRegion)} fill='#2563eb'>
                                    {ranking.items.filter(i => i.region === defaultRegion).map((_, i) => (
                                        <Cell key={i} fill='#2563eb' stroke='#111827' strokeWidth={2} />
                                    ))}
                                </Scatter>
                            )}
                            <Scatter data={ranking.items.filter(i => i.region === selectedRegion)} fill='#e36209'>
                                {ranking.items.filter(i => i.region === selectedRegion).map((_, i) => (
                                    <Cell key={i} fill='#e36209' stroke='#111827' strokeWidth={2} />
                                ))}
                            </Scatter>
                        </ScatterChart>
                    </ResponsiveContainer>
                )}
            </AnalysisBlock>
        </div>
    )
}
