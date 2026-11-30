import AnalysisBlock from '@/components/AnalysisBlock'
import { describeApiError, isMissingApiResource } from '@/services/api'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useAppStore } from '@/lib/store'
import { useMutation, useQuery, useQueryClient, keepPreviousData } from '@tanstack/react-query'
import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    Tooltip,
    ResponsiveContainer,
    CartesianGrid,
    LineChart,
    Line,
    Legend,
    ReferenceLine,
    RadarChart,
    Radar,
    PolarGrid,
    PolarAngleAxis,
    PolarRadiusAxis,
    Cell,
} from 'recharts'
import api from '@/services/api'

type PcaResult = {
    region_column: string
    regions: string[]
    columns: string[]
    scores: number[][]
    components: number[][]
    explained_variance_ratio: number[]
    explained_variance: number[]
    cumulative_explained_variance: number[]
    n_samples: number
    n_features: number
    standardized_means: number[]
    standardized_scales: number[]
}
type DeviationResult = {
    region: string
    n_components: number
    labels: Record<string, string>
    selected: number[]
    others: { region: string; deviation: number[] }[]
}

function formatPercent(value: number) {
    return `${(value * 100).toFixed(2)}%`
}

function formatNumber(value: number | null | undefined) {
    if (value === null || value === undefined || Number.isNaN(value)) return '-'
    return value.toLocaleString('ja-JP', { maximumFractionDigits: 4 })
}

function WrappedTick({ x, y, payload }: { x?: number; y?: number; payload?: { value: string } }){
    const text = payload?.value ?? ''
    const perLine = 12
    const lines: string[] = []
    for (let i = 0; i < text.length; i += perLine) lines.push(text.slice(i, i + perLine))
    const lineH = 11
    const startDy = -((lines.length - 1) * lineH) / 2
    return (
        <text x={x} y={y} textAnchor='end' fill="#374151" fontSize={10}>
            {lines.map((ln, i) => (
                <tspan key={i} x={x} dy={i === 0 ? startDy : lineH}>
                    {ln}
                </tspan>
            ))}
        </text>
        )
}

// ─── 混合比率×標準化値 重ね合わせグラフ ─────────────────────────────────────

type BreakdownEntry = {
    variable: string
    label: string
    loading: number
    std_value: number
    rank: number
    n_total: number
}
type PcBreakdownResult = {
    pc_name: string
    region: string
    entries: BreakdownEntry[]
}

function PcBreakdownChart({
    region,
    nComponents,
    resolvePcLabels,
}: {
    region: string
    nComponents: number
    resolvePcLabels: (key: string) => string
}) {
    const [selectedPcIndex, setSelectedPcIndex] = useState(0)


    const breakdownQuery = useQuery<PcBreakdownResult>({
        queryKey: ['pca-pc-breakdown', region, selectedPcIndex],
        queryFn: async () => {
            const res = await api.get('/api/pca/pc-breakdown', {
                params: { region, pc_index: selectedPcIndex, loading_threshold: 0 },
            })
            return res.data
        },
        retry: false,
        enabled: !!region,
        placeholderData: keepPreviousData,
    })

    const pcOptions = useMemo(
        () =>
            Array.from({ length: nComponents }, (_, i) => {
                const key = `PC${i + 1}`
                const label = resolvePcLabels(key)
                return { value: i, label: label === key ? key : `${key}：${label}` }
            }),
        [nComponents, resolvePcLabels],
    )

    const chartData = breakdownQuery.data?.entries ?? []
    const chartHeight = Math.max(240, chartData.length * 28 + 80)

    const loadingMax = chartData.length ? Math.max(...chartData.map((e) => Math.abs(e.loading))) * 1.1 : 1
    const stdMax = chartData.length ? Math.max(...chartData.map((e) => Math.abs(e.std_value))) * 1.1 : 1

    return (
        <div className='space-y-4 border-t border-border pt-6 mt-4'>
            <h3 className='text-base font-semibold'>主成分の内訳（混合比率 × 標準化値）</h3>

            <div className='space-y-1 text-xs text-muted-foreground bg-muted/40 rounded p-3'>
                <p>以下に表示される棒グラフを見て、主成分の偏差値が算出された要因を可視化できます。</p>
                <p>内訳を見たい主成分を選択してください。</p>
                <p>混合比率と特徴量の値が一致しているほど主成分のスコアが高くなります。また、変数名の横に混合比率の符号を付与しています。</p>
            </div>

            <div className='flex items-center gap-3'>
                <label className='text-sm font-medium'>主成分</label>
                <select
                    className='rounded border border-border bg-background px-3 py-2 text-sm'
                    value={selectedPcIndex}
                    onChange={(e) => setSelectedPcIndex(Number(e.target.value))}
                >
                    {pcOptions.map((opt) => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                </select>
            </div>

            {breakdownQuery.isLoading && <p className='text-sm text-muted-foreground'>読み込み中...</p>}
            {breakdownQuery.isError && (
                <p className='text-sm text-red-500'>データの読み込みに失敗しました。</p>
            )}

            {breakdownQuery.data && chartData.length === 0 && (
                <p className='text-sm text-muted-foreground'>
                    表示できる変数がありません。
                </p>
            )}

            {breakdownQuery.data && chartData.length > 0 && (
                <div className='rounded border border-border p-4 bg-card'>
                    <ResponsiveContainer width='100%' height={chartHeight} style={{ opacity: breakdownQuery.isFetching ? 0.5 : 1, transition: 'opacity 0.15s' }}>
                        <BarChart
                            data={chartData}
                            layout='vertical'
                            margin={{ top: 16, right: 60, left: 8, bottom: 32 }}
                        >
                            <CartesianGrid strokeDasharray='3 3' />

                            {/* 下軸：混合比率 */}
                            <XAxis
                                xAxisId='loading'
                                type='number'
                                orientation='bottom'
                                domain={[-loadingMax, loadingMax]}
                                label={{ value: '混合比率（橙プラス+ or 青マイナス）', position: 'insideBottom', offset: -10, style: { fontSize: 12, fontWeight: 700, fill: '#111827' } }}
                                tick={{ fontSize: 10 }}
                                tickFormatter={(v) => Number(v).toFixed(2)}
                            />
                            {/* 上軸：標準化値 */}
                            <XAxis
                                xAxisId='std'
                                type='number'
                                orientation='top'
                                domain={[-stdMax, stdMax]}
                                label={{ value: '特徴量の標準化値（灰色）', position: 'insideTop', offset: 10, style: { fontSize: 12, fontWeight: 700, fill: '#111827' } }}
                                tick={{ fontSize: 10 }}
                                tickFormatter={(v) => Number(v).toFixed(1)}
                            />

                            <YAxis
                                type='category'
                                dataKey='label'
                                width={240}
                                tick={<WrappedTick />}
                            />

                            <Tooltip
                                content={({ payload, label }) => {
                                    if (!payload || payload.length === 0) return null
                                    const entry = chartData.find((e) => e.label === label)
                                    return (
                                        <div className='rounded bg-white border border-border p-2 text-xs shadow'>
                                            <p className='font-semibold mb-1'>{label}</p>
                                            {payload.map((p) => (
                                                <p key={p.name}>
                                                    {p.name === '混合比率'
                                                        ? `混合比率: ${Number(p.value).toFixed(3)}`
                                                        : `標準化値: ${Number(p.value).toFixed(2)}（順位 ${entry?.rank} / ${entry?.n_total}）`}
                                                </p>
                                            ))}
                                        </div>
                                    )
                                }}
                            />
                            <ReferenceLine xAxisId='loading' x={0} stroke='#94a3b8' />
                            <ReferenceLine xAxisId='std' x={0} stroke='#94a3b8' />

                            {/* 混合比率：橙（+）/ 青（−） */}
                            <Bar
                                xAxisId='loading'
                                dataKey='loading'
                                name='混合比率'
                                opacity={0.7}
                                isAnimationActive={false}
                            >
                                {chartData.map((entry, i) => (
                                    <Cell
                                        key={i}
                                        fill={entry.loading >= 0 ? '#ffa600' : '#1f77b4'}
                                    />
                                ))}
                            </Bar>

                            {/* 標準化値：薄いグレーで重ね表示 */}
                            <Bar
                                xAxisId='std'
                                dataKey='std_value'
                                name='標準化値'
                                fill='#94a3b8'
                                opacity={0.35}
                                isAnimationActive={false}
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            )}
        </div>
    )
}

export default function PCA() {
    const queryClient = useQueryClient()

    const resultQuery = useQuery<PcaResult>({
        queryKey: ['pca-result'],
        queryFn: async () => {
            const res = await api.get('/api/pca/result')
            return res.data
        },
        retry: false,
    })

    const runMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/pca/run')
            return res.data as PcaResult
        },
        onSuccess: (data) => {
            queryClient.setQueryData(['pca-result'], data)
        },
    })
    const nComponents = useAppStore(s => s.pcaNComponents)
    const setNComponents = useAppStore(s => s.setPcaNComponents)
    const loadingThreshold = useAppStore(s => s.pcaLoadingThreshold)
    const setLoadingThreshold = useAppStore(s => s.setPcaLoadingThreshold)
    const showVarianceTable = useAppStore(s => s.pcaShowVarianceTable)
    const setShowVarianceTable = useAppStore(s => s.setPcaShowVarianceTable)

    const componentsCountQuery = useQuery<{ n_components: number | null }>({
        queryKey: ['pca-components-count'],
        queryFn: async () => {
            const res = await api.get('/api/pca/components')
            return res.data
        },
        retry: false,
    })

    const saveComponentsCountMutation = useMutation({
        mutationFn: async (count: number) => {
            const res = await api.post('/api/pca/components', { n_components: count })
            return res.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: ['pca-components-count'] })
        },
    })

    // --- OpenAI API キー (sessionStorage 同期) ---
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')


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

    // --- 既存ラベル取得 ---
    const labelsQuery = useQuery<{ labels: Record<string, string> }>({
        queryKey: ['pca-labels'],
        queryFn: async () => {
            const res = await api.get('/api/pca/labels')
            return res.data
        },
        retry: false,
    })

    // --- インライン編集用ローカルコピー ---
    const [editableLabels, setEditableLabels] = useState<Record<string, string>>(() => labelsQuery.data?.labels ?? {})

    const [labelSource, setLabelSource] = useState(labelsQuery.data)
    if (labelsQuery.data !== labelSource) {
        setLabelSource(labelsQuery.data)
        if (labelsQuery.data?.labels) setEditableLabels(labelsQuery.data.labels)
    }

    // --- LLM 自動生成 ---
    const autoLabelMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/pca/labels/auto', {
                api_key: apiKey,
                n_components: nComponents,
                model: useAppStore.getState().llmModel,
            })
            return res.data as { labels: Record<string, string> }
        },
        onSuccess: (data) => {
            queryClient.setQueryData(['pca-labels'], data)
        },
    })

    // --- 手動保存 ---
    const saveLabelsMutation = useMutation({
        mutationFn: async (labels: Record<string, string>) => {
            const res = await api.post('/api/pca/labels', { labels })
            return res.data as { labels: Record<string, string> }
        },
        onSuccess: (data) => {
            queryClient.setQueryData(['pca-labels'], data)
        },
    })

    const selectedRegion = useAppStore(s => s.pcaSelectedRegion)
    const setSelectedRegion = useAppStore(s => s.setPcaSelectedRegion)
    const showLabelSection = useAppStore(s => s.pcaShowLabelSection)
    const setShowLabelSection = useAppStore(s => s.setPcaShowLabelSection)
    const showDeviationSection = useAppStore(s => s.pcaShowDeviationSection)
    const setShowDeviationSection = useAppStore(s => s.setPcaShowDeviationSection)

    const regionsQuery = useQuery<{ regions: string[] }>({
        queryKey: ['pca-regions'],
        queryFn: async () => {
            const res = await api.get('/api/pca/regions')
            return res.data
        },
        retry: false,
        enabled: !!resultQuery.data,
    })



    useEffect(() => {
        const saved = componentsCountQuery.data?.n_components
        if (typeof saved === 'number' && saved > 0) {
            setNComponents(saved)
        }
    }, [componentsCountQuery.data?.n_components, setNComponents])

    const componentsLength = resultQuery.data?.components.length

    useEffect(() => {
        if (componentsLength !== undefined && nComponents > componentsLength) {
            setNComponents(componentsLength)
        }
    }, [componentsLength, nComponents, setNComponents])

    useEffect(() => {
        const list = regionsQuery.data?.regions
        if (!list || list.length === 0) return
        const defaultRegion = useAppStore.getState().defaultRegion
        if (defaultRegion && list.includes(defaultRegion)) {
            setSelectedRegion(defaultRegion)
        } else if (!useAppStore.getState().pcaSelectedRegion) {
            setSelectedRegion(list.includes('水戸市') ? '水戸市' : list[0])
        }
    }, [regionsQuery.data?.regions, setSelectedRegion])

    const deviationQuery = useQuery<DeviationResult>({
        queryKey: ['pca-deviation', selectedRegion, nComponents],
        queryFn: async () => {
            const res = await api.get('/api/pca/deviation', {
                params: { region: selectedRegion, n_components: nComponents },
            })
            return res.data
        },
        retry: false,
        enabled: !!selectedRegion && !!resultQuery.data,
    })


    const varianceChartData = useMemo(() => {
        const result = resultQuery.data
        if (!result) return []

        return result.explained_variance_ratio.map((ratio, index) => ({
            name: `PC${index + 1}`,
            explainedVarianceRatio: ratio,
            cumulativeExplainedVariance: result.cumulative_explained_variance[index],
        }))
    }, [resultQuery.data])

    const loadingChartData = useMemo(() => {
        const result = resultQuery.data
        if (!result) return []

        return result.columns.map((column, columnIndex) => {
            const row: Record<string, string | number> = { column }

            result.components.forEach((componentValues, componentIndex) => {
                row[`PC${componentIndex + 1}`] = componentValues[columnIndex]
            })

            return row
        })
    }, [resultQuery.data])

    const topComponents = useMemo(() => {
        const result = resultQuery.data
        if (!result) return []

        const n = Math.min(nComponents, result.components.length)
        return Array.from({ length: n }, (_, i) => `PC${i + 1}`)
    }, [resultQuery.data, nComponents])
    const isInitialNotFound =
        resultQuery.isError &&
        isMissingApiResource(resultQuery.error)

    const resolvePcLabels = useCallback((pcKey: string) => {
        return editableLabels[pcKey] || labelsQuery.data?.labels?.[pcKey] || pcKey
    }, [editableLabels, labelsQuery.data])

    const radarChartData = useMemo(() => {
        const dev = deviationQuery.data
        if (!dev) return []

        return dev.selected.map((value, i) => ({
            axis: resolvePcLabels(`PC${i + 1}`),
            selected: value,
            reference: 50,
        }))
    }, [deviationQuery.data, resolvePcLabels])

    const comparisonRows = useMemo(() => {
        const dev = deviationQuery.data
        if (!dev) return []

        return dev.selected.map((selectedValue, i) => {
            const allValues = [selectedValue, ...dev.others.map((o) => o.deviation[i])]
            const min = Math.min(...allValues)
            const max = Math.max(...allValues)
            const sorted = [...allValues].sort((a, b) => b - a)
            const rank = sorted.indexOf(selectedValue) + 1
            const pcKey = `PC${i + 1}`
            return {
                pcKey,
                label: resolvePcLabels(pcKey),
                selected: selectedValue,
                mean: 50,
                min,
                max,
                rank,
                total: allValues.length,
            }
        })
    }, [deviationQuery.data, resolvePcLabels])

    return (
        <div className='space-y-8'>
            <div>
                <h1 className='text-2xl font-bold'>PCA</h1>
                <p className='text-sm text-muted-foreground'>
                    主成分分析を実行し、寄与率と混合比率を確認します。
                </p>
            </div>

            <div className='rounded border border-border p-4 bg-card'>
                <div className='flex flex-wrap items-center justify-between gap-4 '>
                    <div>
                        <p className='text-sm font-medium'>PCA 実行</p>
                        <p className='text-sm text-muted-foreground'>
                            保存済みデータに対して主成分分析を実行します。
                        </p>
                    </div>

                    <button
                        type='button'
                        className="rounded bg-[#e36209] px-4 py-2 text-white hover:bg-[#c45508] disabled:opacity-50"
                        onClick={() => runMutation.mutate()}
                        disabled={runMutation.isPending}
                    >
                        {runMutation.isPending ? '実行中...' : 'PCAを実行'}
                    </button>
                </div>

                {runMutation.isError && (
                    <p className='mt-4 text-sm text-red-500'>
                        {describeApiError(runMutation.error) ?? 'PCAの実行中にエラーが発生しました。'}
                    </p>
                )}

                {isInitialNotFound && (
                    <p className='mt-4 text-sm text-yellow-500'>
                        PCAの結果が見つかりません。PCAを実行してください。
                    </p>
                )}
            </div>

            {resultQuery.data && (
                <div className='rounded border border-border p-4 bg-card'>
                    <div className='flex flex-wrap items-center justify-between gap-4 '>
                        <div>
                            <p className='text-sm font-medium'>主成分の数</p>
                            <p className='text-sm text-muted-foreground'>
                                 混合比率グラフと偏差値比較に使う主成分の本数を選びます（1 〜 {resultQuery.data.components.length}）。
                            </p>
                        </div>
                        <div className='flex items-center gap-3'>
                            <input
                            type='range'
                            min={1}
                            max={resultQuery.data.components.length}
                            step={1}
                            value={nComponents}
                            onChange={(e) => setNComponents(Number(e.target.value))}
                            onMouseUp={() => saveComponentsCountMutation.mutate(nComponents)}
                            onTouchEnd={() => saveComponentsCountMutation.mutate(nComponents)}
                            className="w-64 accent-[#e36209]"
                            />
                            <span className='w-10 text-right text-sm font-semibold tabular-nums'>
                            {nComponents}
                            </span>
                        </div>
                     </div>
                     {saveComponentsCountMutation.isError && (
                        <p className='mt-4 text-sm text-red-500'>主成分数の保存に失敗しました。</p>
                    )}
                </div>
            )}



            {resultQuery.data && (
                <>
                    <div className='grid gap-4 md:grid-cols-3'>
                        <div className='rounded border border-border p-4 bg-card text-center'>
                            <p className='text-sm text-muted-foreground'>サンプル数</p>
                            <p className="text-3xl font-bold">{resultQuery.data.n_samples}</p>
                        </div>

                        <div className='rounded border border-border p-4 bg-card text-center'>
                            <p className='text-sm text-muted-foreground'>特徴量数</p>
                            <p className="text-3xl font-bold">{resultQuery.data.n_features}</p>
                        </div>

                        <div className='rounded border border-border p-4 bg-card text-center'>
                            <p className='text-sm text-muted-foreground'>地域列</p>
                            <p className="text-3xl font-bold">{resultQuery.data.region_column}</p>
                        </div>
                    </div>

                    <AnalysisBlock id="pca.contribution_chart" name="寄与率と累積寄与率" conditions={{ 主成分数: String(nComponents) }}>
                        <h2 className='mb-3 text-lg font-semibold'>寄与率と累積寄与率</h2>
                        <div className='rounded border border-border p-4 bg-card'>
                            <ResponsiveContainer width="100%" height={500}>
                                <LineChart data={varianceChartData} margin={{ top: 16, right: 56, left: 28, bottom: 16 }}>
                                    <CartesianGrid strokeDasharray="3 3" />
                                    <XAxis dataKey="name" padding={{ left: 50, right: 20 }} />
                                    {/* 左軸：累積寄与率 */}
                                    <YAxis yAxisId="left" width={56} tickFormatter={(value) => `${(value * 100).toFixed(0)}%`} />
                                    {/* 右軸：寄与率 */}
                                    <YAxis yAxisId="right" orientation="right" width={56} tickFormatter={(value) => `${(value * 100).toFixed(0)}%`} />
                                    <Tooltip formatter={(value) => formatPercent(Number(value))} />
                                    <Legend />
                                    {/* 70% 横線 */}
                                    <ReferenceLine yAxisId="left" y={0.7} stroke="#f59e0b" strokeDasharray="5 3" strokeWidth={1.5} label={{ value: '70%', position: 'insideTopLeft', fontSize: 11, fill: '#f59e0b' }} />
                                    {/* 80% 横線 */}
                                    <ReferenceLine yAxisId="left" y={0.8} stroke="#10b981" strokeDasharray="5 3" strokeWidth={1.5} label={{ value: '80%', position: 'insideTopLeft', fontSize: 11, fill: '#10b981' }} />
                                    <Bar
                                        yAxisId="right"
                                        dataKey="explainedVarianceRatio"
                                        name="寄与率（右軸）"
                                        fill="#e36209"
                                        barSize={50}
                                    />
                                    <Line
                                        yAxisId="left"
                                        type="monotone"
                                        dataKey="cumulativeExplainedVariance"
                                        name="累積寄与率（左軸）"
                                        stroke="#2563eb"
                                        strokeWidth={2}
                                        dot={(props) => {
                                            const { cx, cy, index } = props
                                            const selected = index !== undefined && index < nComponents
                                            return (
                                                <circle
                                                    key={index}
                                                    cx={cx}
                                                    cy={cy}
                                                    r={selected ? 7 : 5}
                                                    fill={selected ? '#2563eb' : '#ffffff'}
                                                    stroke="#2563eb"
                                                    strokeWidth={2}
                                                />
                                            )
                                        }}
                                        activeDot={{ r: 8 }}
                                    />
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                    </AnalysisBlock>

                    <AnalysisBlock id="pca.contribution_table" name="寄与率テーブル" isOpen={showVarianceTable}>
                        <div className='mb-3 flex items-center justify-between'>
                            <h2 className='mb-3 text-lg font-semibold'>寄与率テーブル</h2>
                            <button
                                type='button'
                                onClick={() => setShowVarianceTable(!showVarianceTable)}
                                className='rounded border border-border px-3 py-1 text-sm hover:bg-muted'
                            >
                                {showVarianceTable ? '非表示' : '表示'}
                            </button>
                        </div>

                        {showVarianceTable && (
                            <div className="overflow-x-auto">
                                <table className="min-w-full border-collapse text-sm">
                                    <thead>
                                        <tr className="bg-muted">
                                       <th className="border border-border px-3 py-2 text-left">主成分</th>
                                       <th className="border border-border px-3 py-2 text-right">寄与率</th>
                                       <th className="border border-border px-3 py-2 text-right">累積寄与率</th>
                                       <th className="border border-border px-3 py-2 text-right">標準偏差</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {varianceChartData.map((row) => {
                                        const index = Number(row.name.replace('PC', '')) - 1
                                        return (
                                            <tr key={row.name} className="hover:bg-muted">
                                                <td className="border border-border px-3 py-2 font-medium">{row.name}</td>
                                                <td className="border border-border px-3 py-2 text-right">{formatPercent(row.explainedVarianceRatio)}</td>
                                                <td className="border border-border px-3 py-2 text-right">{formatPercent(row.cumulativeExplainedVariance)}</td>
                                                <td className="border border-border px-3 py-2 text-right">{formatNumber(resultQuery.data?.explained_variance[index])}</td>
                                            </tr>
                                        )
                                    })}
                                </tbody>
                            </table>
                        </div>
                        )}
                    </AnalysisBlock>

                    <AnalysisBlock id="pca.mixing_ratio" name="混合比率" conditions={{ 主成分数: String(nComponents), 表示範囲: `${loadingThreshold.toFixed(2)} 以上` }}>
                        <div className='mb-3 flex flex-wrap items-center justify-between gap-4'>
                            <h2 className='text-lg font-semibold'>混合比率</h2>
                            <div className='flex items-center gap-3'>
                                <span className='text-sm text-muted-foreground'>表示範囲の設定</span>
                                <input
                                    type='range'
                                    min={0}
                                    max={0.5}
                                    step={0.05}
                                    value={loadingThreshold}
                                    onChange={(e) => setLoadingThreshold(Number(e.target.value))}
                                    className='w-56 accent-[#e36209]'
                                />
                                <span className='w-12 text-right text-sm font-semibold tabular-nums'>
                                    {loadingThreshold.toFixed(2)}
                                </span>
                            </div>
                        </div>

                        <div className='grid gap-4 grid-cols-[repeat(auto-fit,minmax(420px,1fr))]'>
                            {topComponents.map((componentKey) => {
                                const filtered = loadingChartData
                                    .filter((row: Record<string, string | number>) => Math.abs(Number(row[componentKey])) >= loadingThreshold)
                                    .sort((a: Record<string, string | number>, b: Record<string, string | number>) => Number(b[componentKey]) - Number(a[componentKey]))
                                const total = loadingChartData.length
                                const chartHeight = Math.max(280, filtered.length * 28 + 80)

                                return (
                                    <div key={componentKey} className='rounded border border-border p-4 bg-card'>

                                        <div className='mb-3 flex items-center justify-between'>
                                            <p className='text-md font-medium '>{componentKey}</p>
                                            <p className='text-xs text-muted-foreground'>
                                                表示 {filtered.length} / 全 {total} 変数
                                            </p>
                                        </div>

                                        {filtered.length === 0 ? (
                                            <p className='text-center text-sm text-muted-foreground py-8'>
                                                表示範囲 {loadingThreshold.toFixed(2)} 以上の変数がありません。
                                            </p>
                                        ) : (
                                            <ResponsiveContainer width="100%" height={chartHeight}>
                                                <BarChart
                                                    data={filtered}
                                                    layout="vertical"
                                                    margin={{ top: 16, right: 20, left: 80, bottom: 16 }}
                                                >
                                                    <CartesianGrid strokeDasharray="3 3" />
                                                    <XAxis type="number" />
                                                    <YAxis type="category" dataKey="column" width={250} tick={{ fontSize: 12 }} />
                                                    <Tooltip formatter={(value) => formatNumber(Number(value))} />
                                                    <Bar dataKey={componentKey} fill="#e36209" />
                                                </BarChart>
                                            </ResponsiveContainer>
                                        )}
                                    </div>
                                )
                            })}
                        </div>
                    </AnalysisBlock>

                    <AnalysisBlock id="pca.component_labels" name="主成分ラベル" isOpen={showLabelSection}>
                        <div className='flex items-center gap-3 mb-3'>
                            <h2 className='text-lg font-semibold'>主成分ラベル</h2>
                            <button
                                type='button'
                                className='rounded border border-border px-3 py-1 text-xs hover:bg-muted'
                                onClick={() => setShowLabelSection(!showLabelSection)}
                            >
                                {showLabelSection ? '非表示' : '表示'}
                            </button>
                        </div>
                        {showLabelSection && <div className='rounded border border-border p-4 bg-card space-y-4'>
                            <div className='flex flex-wrap items-end gap-3'>
                                <div className='min-w-[280px] flex-1'>
                                    <label className='mb-1 block text-sm font-medium'>OpenAI API キー</label>
                                    <input
                                        type='password'
                                        autoComplete='off'
                                        value={apiKey}
                                        onChange={(e) => handleApiKeyChange(e.target.value)}
                                        placeholder='タブを閉じるまでブラウザに保持されます'
                                        className='w-full rounded border border-border bg-background px-3 py-2 text-sm'
                                    />
                                </div>
                                <button
                                    type='button'
                                    className='rounded bg-[#e36209] px-4 py-2 text-sm text-white hover:bg-[#c45508] disabled:opacity-50'
                                    onClick={() => autoLabelMutation.mutate()}
                                    disabled={!apiKey || autoLabelMutation.isPending || !resultQuery.data}
                                >
                                    {autoLabelMutation.isPending ? '生成中...' : 'LLMでラベル自動生成'}
                                </button>
                                <button
                                    type='button'
                                    className='rounded border border-border px-4 py-2 text-sm hover:bg-muted disabled:opacity-50'
                                    onClick={handleClearApiKey}
                                    disabled={!apiKey}
                                >
                                    キーをクリア
                                </button>
                            </div>


                            {autoLabelMutation.isError && (
                                <p className='text-sm text-red-500'>
                                    {describeApiError(autoLabelMutation.error) ??
                                        'ラベル生成に失敗しました。API キーを確認してください。'}
                                </p>
                            )}

                            {topComponents.length > 0 && (
                                <div className='overflow-x-auto'>
                                    <table className='min-w-full border-collapse text-sm'>
                                        <thead>
                                            <tr className='bg-muted'>
                                                <th className='w-24 border border-border px-3 py-2 text-left'>主成分</th>
                                                <th className='border border-border px-3 py-2 text-left'>ラベル</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {topComponents.map((key) => (
                                                <tr key={key} className='hover:bg-muted'>
                                                    <td className='border border-border px-3 py-2 font-medium'>{key}</td>
                                                    <td className='border border-border px-3 py-2'>
                                                        <input
                                                            type='text'
                                                            value={editableLabels[key] ?? ''}
                                                            onChange={(e) =>
                                                                setEditableLabels((prev) => ({
                                                                    ...prev,
                                                                    [key]: e.target.value,
                                                                }))
                                                            }
                                                            placeholder='未設定'
                                                            className='w-full rounded border border-border bg-background px-2 py-1'
                                                        />
                                                    </td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>

                                    <div className='mt-3 flex justify-end'>
                                        <button
                                            type='button'
                                            className='rounded border border-border px-4 py-2 text-sm hover:bg-muted disabled:opacity-50'
                                            onClick={() => saveLabelsMutation.mutate(editableLabels)}
                                            disabled={saveLabelsMutation.isPending}
                                        >
                                            {saveLabelsMutation.isPending ? '保存中...' : '手動ラベルを保存'}
                                        </button>
                                    </div>

                                    {saveLabelsMutation.isError && (
                                        <p className='mt-2 text-sm text-red-500'>ラベル保存に失敗しました。</p>
                                    )}
                                </div>
                            )}
                        </div>}
                    </AnalysisBlock>

                    <AnalysisBlock id="pca.deviation_comparison" name="他自治体の偏差値比較" isOpen={showDeviationSection} conditions={selectedRegion ? { 地域: selectedRegion } : {}}>
                        <div className='flex items-center gap-3 mb-3'>
                            <h2 className='text-lg font-semibold'>他自治体の偏差値比較</h2>
                            <button
                                type='button'
                                className='rounded border border-border px-3 py-1 text-xs hover:bg-muted'
                                onClick={() => setShowDeviationSection(!showDeviationSection)}
                            >
                                {showDeviationSection ? '非表示' : '表示'}
                            </button>
                        </div>
                        {showDeviationSection && <div className='rounded border border-border p-4 bg-card space-y-4'>
                            <div className='flex flex-wrap items-center gap-3'>
                                <label className='text-sm font-medium'>地域</label>
                                <select
                                    value={selectedRegion}
                                    onChange={(e) => setSelectedRegion(e.target.value)}
                                    className="rounded border border-border bg-background px-3 py-2 text-sm"
                                    disabled={!regionsQuery.data}
                                >
                                    {regionsQuery.data?.regions?.map((r) => (
                                        <option key={r} value={r}>
                                            {r}
                                        </option>
                                    ))}
                                </select>
                                <span className='text-xs text-muted-foreground'>
                                    基準は全{regionsQuery.data?.regions?.length ?? '?'}市町村平均（偏差値 50）
                                </span>
                            </div>

                            {deviationQuery.isLoading && (
                                <p className='text-sm text-muted-foreground'>読み込み中...</p>
                            )}
                            {deviationQuery.isError && (
                                <p className='text-sm text-red-500'>偏差値の読み込み中にエラーが発生しました。</p>
                            )}

                            {deviationQuery.data && radarChartData.length > 0 && (
                                <>
                                    <ResponsiveContainer width="100%" height={400}>
                                        <RadarChart data={radarChartData}>
                                            <PolarGrid />
                                            <PolarAngleAxis dataKey="axis" />
                                            <PolarRadiusAxis angle={90} domain={[20, 80]} tickCount={4} />
                                            <Radar
                                                name={selectedRegion}
                                                dataKey="selected"
                                                fill="#e36209"
                                                stroke="#e36209"
                                                fillOpacity={0.4}
                                            />
                                            <Radar
                                                name="全市町村平均(50)"
                                                dataKey="reference"
                                                stroke='#64748b'
                                                fill='#64748b'
                                                fillOpacity={0}
                                            />
                                            <Tooltip formatter={(v) => Number(v).toFixed(1)} />
                                            <Legend />
                                        </RadarChart>
                                    </ResponsiveContainer>

                                    <div className='overflow-x-auto'>
                                        <table className="min-w-full border-collapse text-sm">
                                            <thead>
                                                <tr className="bg-muted">
                                                    <th className='border border-border px-3 py-2 text-left'>主成分</th>
                                                    <th className='border border-border px-3 py-2 text-left'>ラベル</th>
                                                    <th className='border border-border px-3 py-2 text-right'>{selectedRegion}</th>
                                                    <th className='border border-border px-3 py-2 text-right'>平均</th>
                                                    <th className='border border-border px-3 py-2 text-left'>最小</th>
                                                    <th className='border border-border px-3 py-2 text-left'>最大</th>
                                                    <th className='border border-border px-3 py-2 text-right'>順位</th>
                                                </tr>
                                            </thead>
                                            <tbody>
                                                {comparisonRows.map((row) => (
                                                    <tr key={row.pcKey} className="hover:bg-muted">
                                                        <td className='border border-border px-3 py-2 font-medium'>{row.pcKey}</td>
                                                        <td className='border border-border px-3 py-2'>{row.label}</td>
                                                        <td
                                                            className='border border-border px-3 py-2 text-right font-semibold'
                                                            style={{ color: row.selected >= 50 ? '#e36209' : '#64748b' }}
                                                        >
                                                            {row.selected.toFixed(1)}
                                                        </td>
                                                        <td className='border border-border px-3 py-2 text-right'>{row.mean.toFixed(1)}</td>
                                                        <td className='border border-border px-3 py-2 text-right'>{row.min.toFixed(1)}</td>
                                                        <td className='border border-border px-3 py-2 text-right'>{row.max.toFixed(1)}</td>
                                                        <td className='border border-border px-3 py-2 text-right'>{row.rank} / {row.total}</td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>

                                    {selectedRegion && (
                                        <PcBreakdownChart
                                            key={nComponents}
                                            region={selectedRegion}
                                            nComponents={nComponents}
                                            resolvePcLabels={resolvePcLabels}
                                        />
                                    )}
                                </>
                            )}
                        </div>}
                    </AnalysisBlock>
                </>
            )}

            {resultQuery.isLoading && (
                <p className='text-center text-sm text-muted-foreground'>PCAの結果を読み込み中...</p>
            )}

            {resultQuery.isError && !isInitialNotFound && (
                <p className='text-center text-sm text-red-500'>
                    PCAの結果の読み込み中にエラーが発生しました。
                </p>
            )}
        </div>
    )
}
