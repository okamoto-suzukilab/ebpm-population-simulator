import AnalysisBlock from '@/components/AnalysisBlock'
import type { ComponentProps } from 'react'
import type { Components, ExtraProps } from 'react-markdown'
import type { ImpactResult, ContributionResult, FitPoint } from '@/services/analysisTypes'
import { describeApiError } from '@/services/api'
import { useMemo, useState, useCallback, useEffect } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
    BarChart,
    Bar,
    ScatterChart,
    Scatter,
    XAxis,
    YAxis,
    Tooltip,
    ResponsiveContainer,
    CartesianGrid,
    ReferenceLine,
    Cell,
    Label,
} from 'recharts'
import api from '@/services/api'
import LlmModelSelector from '@/components/LlmModelSelector'
import { useAppStore } from '@/lib/store'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Loader2, Sparkles, Sparkle, Volume2, VolumeX } from 'lucide-react'

type ScatterPoint = { x: number; y: number; region: string; color?: string }
type BarScatterModal = { colX: string; colY: string; endpoint: 'impact/pc-scatter' | 'data/target-scatter' } | null

// LLM解説（Markdown）をカード形式で読みやすく描画する（昔のコードを踏襲）。
// 見出しはオレンジのドット付きセクションヘッダー＋区切り線、本文は行間・余白を確保。
function ExplanationHeading({ children, ...props }: ComponentProps<'h4'>) {
    return (
        <h4
            className='mt-4 flex items-center gap-2 border-t border-border pt-3 text-sm font-bold text-[#e36209] first:mt-0 first:border-t-0 first:pt-0'
            {...props}
        >
            <span className='inline-block h-2 w-2 shrink-0 rounded-full bg-[#e36209]' />
            <span>{children}</span>
        </h4>
    )
}

function omitMarkdownNode<T extends ExtraProps>({ node, ...props }: T) {
    void node
    return props
}

const explanationMarkdownComponents: Components = {
    h1: (props) => <ExplanationHeading {...omitMarkdownNode(props)} />,
    h2: (props) => <ExplanationHeading {...omitMarkdownNode(props)} />,
    h3: (props) => <ExplanationHeading {...omitMarkdownNode(props)} />,
    p: (props) => <p className='mt-1.5 text-sm leading-relaxed text-gray-700' {...omitMarkdownNode(props)} />,
    ul: (props) => <ul className='mt-1.5 list-disc space-y-1 pl-5 text-sm leading-relaxed text-gray-700' {...omitMarkdownNode(props)} />,
    ol: (props) => <ol className='mt-1.5 list-decimal space-y-1 pl-5 text-sm leading-relaxed text-gray-700' {...omitMarkdownNode(props)} />,
    li: (props) => <li className='marker:text-[#e36209]' {...omitMarkdownNode(props)} />,
    strong: (props) => <strong className='font-semibold text-gray-900' {...omitMarkdownNode(props)} />,
}

function calcCorr(data: ScatterPoint[]): number | null {
    if (data.length < 2) return null
    const n = data.length
    const mx = data.reduce((s, d) => s + d.x, 0) / n
    const my = data.reduce((s, d) => s + d.y, 0) / n
    let num = 0, dx2 = 0, dy2 = 0
    for (const d of data) {
        num += (d.x - mx) * (d.y - my)
        dx2 += (d.x - mx) ** 2
        dy2 += (d.y - my) ** 2
    }
    const denom = Math.sqrt(dx2 * dy2)
    return denom === 0 ? null : num / denom
}

// 散布図モーダル。説明変数 → 目的変数の散布図（相関）に加えて、
// data/target-scatter の場合は「因果をLLMで解説」機能（据え置き）を表示する。
function BarScatterPanel({ modal, onClose }: { modal: NonNullable<BarScatterModal>; onClose: () => void }) {
    useEffect(() => {
        const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [onClose])

    const query = useQuery<{ col_x: string; col_y: string; data: ScatterPoint[] }>({
        queryKey: ['bar-scatter', modal.endpoint, modal.colX, modal.colY],
        queryFn: async () => {
            const res = await api.get(`/api/${modal.endpoint}`, {
                params: { [modal.endpoint === 'impact/pc-scatter' ? 'pc' : 'col_x']: modal.colX, [modal.endpoint === 'impact/pc-scatter' ? 'target' : 'col_y']: modal.colY },
            })
            return res.data
        },
    })

    const corr = query.data ? calcCorr(query.data.data) : null

    // ── 強調表示する市町村（既定はデータ読み込み時の地域）。散布図上で目立たせる ──
    const defaultRegion = useAppStore((s) => s.defaultRegion)
    const [highlightRegion, setHighlightRegion] = useState(defaultRegion)
    const regionOptions = useMemo(
        () => (query.data?.data ?? []).map((d) => d.region).sort((a, b) => a.localeCompare(b, 'ja')),
        [query.data],
    )
    const highlightPoint = query.data?.data.find((d) => d.region === highlightRegion) ?? null

    // ── 因果LLM解説（説明変数→目的変数）。target-scatter のときのみ ──
    const showCausal = modal.endpoint === 'data/target-scatter'
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const explainMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/impact/explain-variable', {
                api_key: apiKey,
                target: modal.colY,
                feature: modal.colX,
                model: useAppStore.getState().llmModel,
            })
            return res.data as { explanation: string }
        },
    })

    return (
        <div className='fixed inset-0 z-50 flex items-center justify-center bg-black/40' onClick={onClose}>
            <AnalysisBlock className='bg-white rounded-lg shadow-xl p-6 w-[560px] max-w-[95vw] max-h-[90vh] overflow-y-auto' onClick={e => e.stopPropagation()} id="impact.scatter" name={`${modal.colX} と ${modal.colY} の散布図`} conditions={{ ...(modal.colX ? { 横軸: modal.colX } : {}), ...(modal.colY ? { 縦軸: modal.colY } : {}), ...(highlightRegion ? { 強調地域: highlightRegion } : {}) }} isModal>
                <div className='flex justify-between items-start mb-4'>
                    <div>
                        <p className='text-sm font-semibold'>{modal.colX}</p>
                        <p className='text-xs text-muted-foreground'>× {modal.colY}</p>
                        {corr !== null && (
                            <p className='text-xs text-muted-foreground mt-0.5'>r = {corr.toFixed(3)}</p>
                        )}
                    </div>
                    <button className='text-gray-400 hover:text-gray-700 text-xl leading-none' onClick={onClose}>✕</button>
                </div>
                {query.isLoading && <p className='text-sm text-muted-foreground'>読み込み中...</p>}
                {query.isError && <p className='text-sm text-red-500'>データの取得に失敗しました。</p>}
                {query.data && (
                    <div className='mb-2 flex items-center justify-end gap-2'>
                        <label className='text-xs text-muted-foreground'>強調表示</label>
                        <select
                            className='rounded border border-border bg-background px-2 py-1 text-xs'
                            value={highlightRegion}
                            onChange={(e) => setHighlightRegion(e.target.value)}
                        >
                            <option value=''>（なし）</option>
                            {regionOptions.map((r) => (
                                <option key={r} value={r}>{r}</option>
                            ))}
                        </select>
                    </div>
                )}
                {query.data && (
                    <ResponsiveContainer width='100%' height={340}>
                        <ScatterChart margin={{ top: 10, right: 20, bottom: 40, left: 20 }}>
                            <CartesianGrid strokeDasharray='3 3' />
                            <XAxis type='number' dataKey='x' tick={{ fontSize: 10 }}>
                                <Label value={modal.colX} position='insideBottom' offset={-28} fontSize={10} />
                            </XAxis>
                            <YAxis type='number' dataKey='y' tick={{ fontSize: 10 }} width={55}>
                                <Label value={modal.colY} angle={-90} position='insideLeft' offset={10} fontSize={10} style={{ textAnchor: 'middle' }} />
                            </YAxis>
                            <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ payload }) => {
                                if (!payload?.length) return null
                                const d = payload[0].payload as ScatterPoint
                                return (
                                    <div className='bg-white border border-gray-200 rounded px-2 py-1 text-xs shadow'>
                                        <p className='font-semibold'>{d.region}</p>
                                        <p>{modal.colX}: {d.x}</p>
                                        <p>{modal.colY}: {d.y}</p>
                                    </div>
                                )
                            }} />
                            <Scatter data={query.data.data} isAnimationActive={false}>
                                {query.data.data.map((p, i) => (
                                    <Cell key={i} fill={p.color ?? '#64748b'} fillOpacity={highlightPoint ? 0.28 : 0.55} />
                                ))}
                            </Scatter>
                            {highlightPoint && (
                                <Scatter
                                    data={[highlightPoint]}
                                    isAnimationActive={false}
                                    shape={(props) => (
                                        <g>
                                            <circle cx={props.cx} cy={props.cy} r={7} fill='#dc2626' stroke='#fff' strokeWidth={2} />
                                            <text x={props.cx} y={(props.cy ?? 0) - 11} textAnchor='middle' fontSize={10} fontWeight={700} fill='#dc2626'>
                                                {highlightPoint.region}
                                            </text>
                                        </g>
                                    )}
                                />
                            )}
                        </ScatterChart>
                    </ResponsiveContainer>
                )}

                {showCausal && (
                    <div data-analysis-block-excluded='' className='mt-4 space-y-2 border-t border-border pt-4'>
                        <div className='flex items-center gap-2'>
                            <Sparkle className='h-4 w-4' />
                            <h3 className='text-sm font-semibold'>「{modal.colX}」→「{modal.colY}」の因果解説</h3>
                        </div>
                        {!apiKey && (
                            <input
                                type='password'
                                placeholder='OpenAI API Key'
                                value={apiKey}
                                onChange={(e) => { setApiKey(e.target.value); if (e.target.value) sessionStorage.setItem('openai_api_key', e.target.value) }}
                                className='w-full rounded border px-2 py-1 text-sm'
                            />
                        )}
                        <div className='flex items-center gap-3'>
                            <button
                                disabled={!apiKey || explainMutation.isPending}
                                onClick={() => explainMutation.mutate()}
                                className='inline-flex items-center gap-2 rounded bg-[#e36209] px-3 py-1.5 text-sm text-white disabled:opacity-50'
                            >
                                {explainMutation.isPending ? <><Loader2 className='h-4 w-4 animate-spin' /><span>解説生成中...</span></> : <><Sparkles className='h-4 w-4' /><span>因果をLLMで解説</span></>}
                            </button>
                            <LlmModelSelector />
                        </div>
                        {explainMutation.isError && (
                            <p className='text-sm text-red-500'>{describeApiError(explainMutation.error) ?? '解説の生成に失敗しました'}</p>
                        )}
                        {explainMutation.data?.explanation && (
                            <div className='rounded-md border border-border bg-orange-50/40 p-3'>
                                <ReactMarkdown remarkPlugins={[remarkGfm]} components={explanationMarkdownComponents}>
                                    {explainMutation.data.explanation}
                                </ReactMarkdown>
                            </div>
                        )}
                    </div>
                )}
            </AnalysisBlock>
        </div>
    )
}

type ImpactOptions =
    | { pca_executed: false }
    | {
          pca_executed: true
          n_components: number
          max_components: number
          available_targets: string[]
          region_column?: string
      }


const DERIVED_TARGETS = ['社会増減率', '自然増減率', '人口増減率']
const TARGET_ORDER = ['人口増減率', '社会増減率', '自然増減率', '転入率', '転出率', '出生率', '死亡率']

function formatNumber(value: number | null | undefined, digits = 3) {
    if (value === null || value === undefined || Number.isNaN(value)) return '-'
    return value.toLocaleString('ja-JP', {
        maximumFractionDigits: digits,
        minimumFractionDigits: digits,
    })
}

function colorFor(value: number) {
    return value >= 0 ? '#e36209' : '#64748b'
}

// 理想と現実MAPの残差色（据え置き）: 緑=現実>理想 / 赤=現実<理想 / 灰=ほぼ一致
function residualColor(residual: number, eps: number): string {
    if (Math.abs(residual) < eps) return '#94a3b8'
    return residual > 0 ? '#16a34a' : '#dc2626'
}

export default function Impact() {
    const queryClient = useQueryClient()

    const optionsQuery = useQuery<ImpactOptions>({
        queryKey: ['impact-options'],
        queryFn: async () => {
            const res = await api.get('/api/impact/options')
            return res.data
        },
    })

    const storedResult = useAppStore(s => s.impactResult)
    const setImpactResult = useAppStore(s => s.setImpactResult)

    const impactMutation = useMutation({
        mutationFn: async (n_components: number) => {
            const res = await api.post('/api/impact/analyze', { n_components })
            return res.data as ImpactResult
        },
        onSuccess: (data) => {
            queryClient.setQueryData(['impact-result'], data)
            setImpactResult(data)
        },
    })

    const options = optionsQuery.data
    const result: ImpactResult | undefined = impactMutation.data ?? storedResult ?? undefined

    if (optionsQuery.isLoading) {
        return <div className='text-muted-foreground'>Impactの設定を読み込んでいます...</div>
    }

    if (optionsQuery.isError || !options) {
        return <div className='text-red-500'>Impactの設定の読み込みに失敗しました</div>
    }

    return (
        <div className='space-y-8'>
            <div>
                <h1 className='text-2xl font-bold'>重回帰分析</h1>
                <p className='text-sm text-muted-foreground'>
                    PCAで得られた主成分スコアを説明変数とし，KPI-IIの目的変数に対して重回帰分析を行います．
                </p>
            </div>

            <AnalysisBlock className='space-y-3 rounded border border-border p-4 bg-card' id="impact.pca_result" name={'主成分分析の結果'} conditions={options.pca_executed ? { 主成分数: String(options.n_components) } : {}}>
                <h2 className='text-lg font-semibold'>主成分分析の結果</h2>

                {options.pca_executed ? (
                    <>
                        <p className='text-sm'>
                            主成分数：{''}
                            <span className='text-xl font-bold'> {options.n_components}</span>
                        </p>
                        <button
                            type='button'
                            onClick={() => impactMutation.mutate(options.n_components)}
                            disabled={impactMutation.isPending}
                            className='rounded bg-[#e36209] px-4 py-2 text-white hover:bg-[#c45508] disabled:opacity-50'
                        >
                            {impactMutation.isPending ? '分析中...' : '重回帰分析を実行'}
                        </button>
                        {impactMutation.isError && (
                            <p className='text-sm text-red-500'>
                                {describeApiError(impactMutation.error) ??
                                    '重回帰分析の実行に失敗しました'}
                            </p>
                        )}
                    </>
                ) : (
                    <p className='text-sm text-red-500'>先にPCA分析を実行してください</p>
                )}
            </AnalysisBlock>

            {options.pca_executed && result && (
                <>
                    <AdjR2Table result={result} />
                    <PCCoefficientsToggle result={result} />
                    <ContributionsGrid result={result} />
                    <ActualVsPredictedGrid result={result} />
                </>
            )}
        </div>
    )
}

function AdjR2Table({ result }: { result: ImpactResult }) {
    const rows = TARGET_ORDER.map((col) => {
        const value = result.targets[col]?.adj_r_squared ?? result.aggregate_metrics[col]
        const isDerived = DERIVED_TARGETS.includes(col)
        const isPopulation = col === '人口増減率'
        return { label: col, value, isDerived, isPopulation }
    })

    return (
        <AnalysisBlock className='space-y-3' id="impact.adjusted_r_squared" name={'決定係数'}>
            <h2 className='text-lg font-semibold'>自由度調整済み決定係数 (Adj R²)</h2>
            <div className='overflow-x-auto rounded border border-border bg-card'>
                <table className='min-w-full border-collapse text-center text-sm'>
                    <thead>
                        <tr className='bg-muted'>
                            {rows.map((cell) => (
                                <th key={cell.label} className={`border border-border px-3 py-2 ${cell.isPopulation ? 'bg-red-100' : cell.isDerived ? 'bg-orange-50' : ''}`}>
                                    {cell.label}
                                </th>
                            ))}
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            {rows.map((cell) => (
                                <td key={cell.label} className={`border border-border px-3 py-2 font-bold ${cell.isPopulation ? 'bg-red-100' : cell.isDerived ? 'bg-orange-50/50' : ''}`}>
                                    {formatNumber(cell.value)}
                                </td>
                            ))}
                        </tr>
                    </tbody>
                </table>
            </div>
        </AnalysisBlock>
    )
}


function PCCoefficientChart({ title, coefficients, pcLabels, onBarClick }: {
    title: string
    coefficients: Record<string, number>
    pcLabels: Record<string, string>
    onBarClick?: (pcName: string) => void
}) {
    const data = useMemo(() => {
        return Object.entries(coefficients)
            .filter(([k]) => k !== 'const')
            .map(([k, v]) => ({
                pcKey: k,
                name: pcLabels[k] ? `${k}: ${pcLabels[k]}` : k,
                value: v,
                fill: colorFor(v),
            }))
    }, [coefficients, pcLabels])

    const height = Math.max(160, data.length * 24 + 48)
    const yWidth = Math.min(220, Math.max(80, Math.max(...data.map(d => d.name.length)) * 7))

    return (
        <div className='rounded border border-border bg-card p-4'>
            <h3 className='mb-2 text-sm font-semibold'>{title}</h3>
            <ResponsiveContainer width='100%' height={height}>
                <BarChart
                    data={data}
                    layout='vertical'
                    margin={{ top: 8, right: 16, left: 8, bottom: 8 }}
                >
                    <CartesianGrid strokeDasharray='3 3' />
                    <XAxis type='number' />
                    <YAxis dataKey='name' type='category' width={yWidth} tick={{ fontSize: 10 }} />
                    <Tooltip formatter={(v) => formatNumber(Number(v))} />
                    <Bar
                        dataKey='value'
                        onClick={onBarClick ? (_entry, index) => { const entry = data[index]; if (entry) onBarClick(entry.pcKey) } : undefined}
                        style={{ cursor: onBarClick ? 'pointer' : undefined }}
                    >
                        {data.map((entry) => (
                            <Cell key={entry.name} fill={entry.fill} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>
        </div>
    )
}

function PCCoefficientsToggle({ result }: { result: ImpactResult }) {
    const show = useAppStore(s => s.impactShowPCCoefficients)
    const setShow = useAppStore(s => s.setImpactShowPCCoefficients)
    const [modal, setModal] = useState<BarScatterModal>(null)

    const handleBarClick = useCallback((targetTitle: string, pcName: string) => {
        setModal({ colX: pcName, colY: targetTitle, endpoint: 'impact/pc-scatter' })
    }, [])

    return (
        <AnalysisBlock className='space-y-3' id="impact.pc_coefficients" name={'主成分の偏回帰係数'} isOpen={show}>
            <div className='flex items-center gap-3'>
                <h2 className='text-lg font-semibold'>主成分の偏回帰係数</h2>
                <button
                    type='button'
                    className='rounded border border-border px-3 py-1 text-xs hover:bg-muted'
                    onClick={() => setShow(!show)}
                >
                    {show ? '非表示' : '表示'}
                </button>
            </div>
            {show && <PCCoefficientsGrid result={result} onBarClick={handleBarClick} />}
            {modal && <BarScatterPanel modal={modal} onClose={() => setModal(null)} />}
        </AnalysisBlock>
    )
}

function PCCoefficientsGrid({ result, onBarClick }: { result: ImpactResult; onBarClick?: (title: string, pc: string) => void }) {
    const derivedCoefficients: Record<string, Record<string, number>> = {
        '社会増減率': {},
        '自然増減率': {},
        '人口増減率': {},
    }
    const compositeMap: Record<string, [string[], number[]]> = {
        '社会増減率': [['転入率', '転出率'], [1, -1]],
        '自然増減率': [['出生率', '死亡率'], [1, -1]],
        '人口増減率': [['転入率', '転出率', '出生率', '死亡率'], [1, -1, 1, -1]],
    }
    for (const [label, [keys, signs]] of Object.entries(compositeMap)) {
        if (keys.every(k => result.targets[k])) {
            for (const [k, sign] of keys.map((k, i) => [k, signs[i]] as [string, number])) {
                for (const [pc, v] of Object.entries(result.targets[k]!.coefficients)) {
                    derivedCoefficients[label][pc] = (derivedCoefficients[label][pc] || 0) + v * sign
                }
            }
        }
    }

    return (
        <div className='grid gap-4 md:grid-cols-3'>
            {TARGET_ORDER.map((col) => {
                if (result.targets[col]) {
                    return <PCCoefficientChart key={col} title={col} coefficients={result.targets[col]!.coefficients} pcLabels={result.pc_labels ?? {}} onBarClick={onBarClick ? (pc) => onBarClick(col, pc) : undefined} />
                }
                if (derivedCoefficients[col] && Object.keys(derivedCoefficients[col]).length > 0) {
                    return <PCCoefficientChart key={col} title={col} coefficients={derivedCoefficients[col]} pcLabels={result.pc_labels ?? {}} onBarClick={onBarClick ? (pc) => onBarClick(col, pc) : undefined} />
                }
                return null
            })}
        </div>
    )
}

function ContributionsGrid({ result }: { result: ImpactResult }) {
    const [modal, setModal] = useState<BarScatterModal>(null)
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const [showApiKey, setShowApiKey] = useState(false)
    const [speaking, setSpeaking] = useState(false)
    const storedExplanationA = useAppStore(s => s.contributionExplanationA)
    const setContributionExplanationA = useAppStore(s => s.setContributionExplanationA)

    const handleBarClick = useCallback((targetTitle: string, explVar: string) => {
        setModal({ colX: explVar, colY: targetTitle, endpoint: 'data/target-scatter' })
    }, [])

    const explainMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/impact/contribution-explain', { api_key: apiKey, model: useAppStore.getState().llmModel })
            return res.data as { explanation_a: string; explanation_b: string }
        },
        onSuccess: (data) => {
            setContributionExplanationA(data.explanation_a)
        },
    })

    const explanation = explainMutation.data?.explanation_a ?? storedExplanationA

    const handleSpeak = () => {
        if (!explanation) return
        if (speaking) { window.speechSynthesis.cancel(); setSpeaking(false); return }
        const utt = new SpeechSynthesisUtterance(explanation.replace(/#{1,6}\s*/g, '').replace(/[*_`]/g, ''))
        utt.lang = 'ja-JP'
        utt.onend = () => setSpeaking(false)
        utt.onerror = () => setSpeaking(false)
        window.speechSynthesis.speak(utt)
        setSpeaking(true)
    }

    return (
        <AnalysisBlock className='space-y-3' id="impact.feature_coefficients" name={'説明変数の偏回帰係数'}>
            <h2 className='text-lg font-semibold'>説明変数の偏回帰係数</h2>
            <p className='text-sm text-muted-foreground'>
                グラフの棒（説明変数）をクリックすると散布図（相関）を表示し，その場で因果をLLMに解説させることもできます．
            </p>
            <div className='grid gap-4 md:grid-cols-3 items-stretch'>
                {TARGET_ORDER.map((col) => {
                    if (result.targets[col]) {
                        return <ContributionChart key={col} title={col} contributions={result.targets[col]!.contributions} onBarClick={(v) => handleBarClick(col, v)} />
                    }
                    if (result.derived_contributions?.[col]) {
                        return <ContributionChart key={col} title={col} contributions={result.derived_contributions![col]} onBarClick={(v) => handleBarClick(col, v)} />
                    }
                    return null
                })}

                {/* AIによる説明（転入率・転出率・出生率・死亡率） */}
                <div data-analysis-block-excluded='' className='md:col-span-2 h-full rounded border border-border bg-card p-4 space-y-3'>
                    <div className='flex items-center justify-between'>
                        <h3 className='text-base font-semibold'>AIによる説明</h3>
                        <div className='flex items-center gap-3'>
                            <LlmModelSelector />
                            <button type='button' className='text-xs text-muted-foreground underline hover:text-foreground' onClick={() => setShowApiKey(p => !p)}>
                                {showApiKey ? 'APIキーを隠す' : 'APIキーを入力'}
                            </button>
                        </div>
                    </div>
                    {showApiKey && (
                        <div className='flex gap-2'>
                            <input type='password' autoComplete='off' placeholder='OpenAI API Key' value={apiKey}
                                onChange={e => { setApiKey(e.target.value); sessionStorage.setItem('openai_api_key', e.target.value) }}
                                className='flex-1 rounded border border-border bg-background px-3 py-2 text-sm' />
                            <button type='button' className='rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:opacity-50'
                                onClick={() => { setApiKey(''); sessionStorage.removeItem('openai_api_key') }} disabled={!apiKey}>クリア</button>
                        </div>
                    )}
                    <button type='button' disabled={!apiKey || explainMutation.isPending}
                        onClick={() => explainMutation.mutate()}
                        className='inline-flex items-center gap-2 rounded bg-[#e36209] px-4 py-2 text-sm text-white transition-all hover:bg-[#c45508] disabled:opacity-50 disabled:cursor-not-allowed'>
                        {explainMutation.isPending ? <><Loader2 className='h-4 w-4 animate-spin' /><span>解説生成中...</span></>
                            : <><Sparkles className='h-4 w-4' /><span>LLM説明を生成</span></>}
                    </button>
                    {explainMutation.isError && (
                        <p className='text-sm text-red-500'>{describeApiError(explainMutation.error) ?? 'エラーが発生しました'}</p>
                    )}
                    {explainMutation.isSuccess && !explanation && (
                        <p className='text-sm text-amber-600'>説明文が空です。バックエンドのログを確認してください。</p>
                    )}
                    {explanation && (
                        <>
                            <button onClick={handleSpeak} className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50'>
                                {speaking ? <VolumeX className='h-3 w-3' /> : <Volume2 className='h-3 w-3' />}
                                {speaking ? '停止' : '読み上げ'}
                            </button>
                            <div className='rounded-md border border-border bg-orange-50/40 p-4 text-sm'>
                                <ReactMarkdown remarkPlugins={[remarkGfm]} components={explanationMarkdownComponents}>{explanation}</ReactMarkdown>
                            </div>
                        </>
                    )}
                </div>
            </div>

            {modal && <BarScatterPanel modal={modal} onClose={() => setModal(null)} />}
        </AnalysisBlock>
    )
}

function ContributionChart({ title, contributions, onBarClick }: {
    title: string
    contributions: ContributionResult
    onBarClick?: (explVar: string) => void
}) {
    const data = useMemo(() => {
        return contributions.labels.map((label, i) => ({
            name: label,
            value: contributions.values[i],
            fill: colorFor(contributions.values[i]),
        }))
        .sort((a, b) => b.value - a.value)
    }, [contributions])

    const height = Math.max(360, data.length * 24 + 60)

    return (
        <div className='rounded border border-border p-4'>
            <h3 className='mb-2 text-sm font-semibold'>{title}</h3>
            <ResponsiveContainer width='100%' height={height}>
                <BarChart
                    data={data}
                    layout='vertical'
                    margin={{ top: 8, right: 16, left: 8, bottom: 8 }}
                >
                    <CartesianGrid strokeDasharray='3 3' />
                    <XAxis type='number' />
                    <YAxis dataKey='name' type='category' width={250} tick={{ fontSize: 10 }} />
                    <Tooltip formatter={(v) => formatNumber(Number(v))} />
                    <Bar
                        dataKey='value'
                        onClick={onBarClick ? (_entry, index) => { const entry = data[index]; if (entry) onBarClick(entry.name) } : undefined}
                        style={{ cursor: onBarClick ? 'pointer' : undefined }}
                    >
                        {data.map((entry) => (
                            <Cell key={entry.name} fill={entry.fill} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>
        </div>
    )
}

// 理想と現実MAPの点（残差色 + 複数地域ハイライト：据え置き）
function FitDot(props: { cx?: number; cy?: number; payload?: FitPoint; eps: number; selectedRegions: Set<string>; hasSelection: boolean }) {
    const { cx, cy, payload, eps, selectedRegions, hasSelection } = props
    if (cx === undefined || cy === undefined || !payload) return null
    const residual = payload.actual - payload.predicted
    const color = residualColor(residual, eps)
    const selected = selectedRegions.has(payload.region)

    if (hasSelection && !selected) {
        return <circle cx={cx} cy={cy} r={4} fill={color} fillOpacity={0.18} />
    }

    const r = selected ? 9 : 6
    return (
        <g>
            <circle
                cx={cx}
                cy={cy}
                r={r}
                fill={color}
                fillOpacity={0.9}
                stroke={selected ? '#1e293b' : 'none'}
                strokeWidth={selected ? 1.5 : 0}
            />
            {selected && (
                <text x={cx} y={cy - r - 3} textAnchor='middle' fontSize={11} fill='#111827' fontWeight={600}>
                    {payload.region}
                </text>
            )}
        </g>
    )
}

function RegionMultiSelect({
    regions,
    selected,
    onChange,
}: {
    regions: string[]
    selected: Set<string>
    onChange: (next: Set<string>) => void
}) {
    const [open, setOpen] = useState(false)
    const [query, setQuery] = useState('')
    const filtered = useMemo(
        () => regions.filter((r) => r.toLowerCase().includes(query.toLowerCase())),
        [regions, query],
    )
    const toggle = (r: string) => {
        const next = new Set(selected)
        if (selected.has(r)) next.delete(r)
        else next.add(r)
        onChange(next)
    }
    return (
        <div className='relative inline-block'>
            <button
                type='button'
                onClick={() => setOpen((o) => !o)}
                className='rounded border border-border bg-card px-3 py-1.5 text-sm hover:bg-accent'
            >
                地域を選択{selected.size > 0 ? `（${selected.size}）` : ''} ▾
            </button>
            {open && (
                <div className='absolute right-0 z-20 mt-1 w-64 rounded border border-border bg-white shadow-lg p-2'>
                    <input
                        autoFocus
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder='地域を検索・・・'
                        className='w-full rounded border border-border px-2 py-1 text-sm mb-2'
                    />
                    <div className='max-h-60 overflow-auto space-y-0.5'>
                        {filtered.map((r) => (
                            <label
                                key={r}
                                className='flex items-center gap-2 px-1 py-0.5 text-sm cursor-pointer hover:bg-accent rounded'
                            >
                                <input
                                    type='checkbox'
                                    checked={selected.has(r)}
                                    onChange={() => toggle(r)}
                                />
                                <span>{r}</span>
                            </label>
                        ))}
                        {filtered.length === 0 && (
                            <div className='px-1 py-2 text-xs text-muted-foreground'>該当なし</div>
                        )}
                    </div>
                    {selected.size > 0 && (
                        <button
                            type='button'
                            onClick={() => onChange(new Set())}
                            className='mt-2 w-full rounded px-2 py-1 text-xs hover:bg-accent'
                        >
                            選択をクリア
                        </button>
                    )}
                </div>
            )}
        </div>
    )
}

function ActualVsPredictedChart({
    title,
    points,
    selectedRegions,
}: {
    title: string
    points: FitPoint[]
    selectedRegions: Set<string>
}) {
    const domain = useMemo(() => {
        if (points.length === 0) return [0, 1]
        const allValues = points.flatMap((p) => [p.actual, p.predicted])
        const min = Math.min(...allValues)
        const max = Math.max(...allValues)
        const padding = (max - min) * 0.1 || 1
        return [min - padding, max + padding]
    }, [points])

    const eps = (domain[1] - domain[0]) * 0.05
    const hasSelection = selectedRegions.size > 0

    return (
        <div className='rounded border border-border p-4 bg-card'>
            <h3 className='mb-2 text-sm font-semibold'>{title}</h3>
            <ResponsiveContainer width='100%' height={420}>
                <ScatterChart margin={{ top: 16, right: 24, left: 50, bottom: 40 }}>
                    <CartesianGrid strokeDasharray='3 3' />
                    <XAxis
                        type='number'
                        dataKey='actual'
                        name='現実（実現値）'
                        domain={domain}
                        tick={{ fontSize: 11, fill: '#374151' }}
                        tickFormatter={(v: number) => v.toFixed(1)}
                        label={{
                            value: '現実（実現値）',
                            position: 'insideBottom',
                            offset: -10,
                            style: { fontSize: 13, fontWeight: 600, fill: '#111827' },
                        }}
                    />
                    <YAxis
                        type='number'
                        dataKey='predicted'
                        name='理想（推定値）'
                        domain={domain}
                        tick={{ fontSize: 11, fill: '#374151' }}
                        tickFormatter={(v: number) => v.toFixed(1)}
                        label={{
                            value: '理想（推定値）',
                            angle: -90,
                            position: 'insideLeft',
                            offset: 0,
                            style: { fontSize: 13, fontWeight: 600, fill: '#111827', textAnchor: 'middle' },
                        }}
                    />
                    <ReferenceLine
                        segment={[
                            { x: domain[0], y: domain[0] },
                            { x: domain[1], y: domain[1] },
                        ]}
                        stroke='#94a3b8'
                        strokeDasharray='4 4'
                    />
                    <Tooltip
                        cursor={{ strokeDasharray: '3 3' }}
                        content={({ payload }) => {
                            const p = payload?.[0]?.payload as FitPoint | undefined
                            if (!p) return null
                            const residual = p.actual - p.predicted
                            const sign = residual >= 0 ? '+' : ''
                            const label = residual >= 0 ? '固有の努力によって右にシフトしている' : '右にシフトできるポテンシャルを有している'
                            return (
                                <div className='rounded bg-white border border-border p-2 text-xs shadow'>
                                    <div className='font-semibold'>{p.region}</div>
                                    <div>理想（推定値）: {p.predicted.toFixed(3)}</div>
                                    <div>現実（実現値）: {p.actual.toFixed(3)}</div>
                                    <div>差（残差 現実−理想）: {sign}{residual.toFixed(3)}</div>
                                    <div>{label}</div>
                                </div>
                            )
                        }}
                    />
                    <Scatter data={points} isAnimationActive={false} shape={(props) => (
                        <FitDot {...props} eps={eps} selectedRegions={selectedRegions} hasSelection={hasSelection} />
                    )} />
                </ScatterChart>
            </ResponsiveContainer>
        </div>
    )
}

function ActualVsPredictedGrid({ result }: { result: ImpactResult }) {
    const fitData = result.fit_data

    const visibleTargets = useMemo(() => {
        if (!fitData) return []
        return TARGET_ORDER.filter((t) => fitData[t]?.length)
    }, [fitData])

    const allRegions = useMemo(() => {
        if (!fitData) return []
        const s = new Set<string>()
        visibleTargets.forEach((t) => fitData[t].forEach((p) => s.add(p.region)))
        return Array.from(s)
    }, [visibleTargets, fitData])

    const [selectedRegions, setSelectedRegions] = useState<Set<string>>(new Set())

    const defaultRegion = useAppStore(s => s.defaultRegion)
    const [llmRegion, setLlmRegion] = useState(() => defaultRegion)
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const [showApiKeyInput, setShowApiKeyInput] = useState(false)
    const [speaking, setSpeaking] = useState(false)
    const storedGapExplanation = useAppStore(s => s.gapExplanation)
    const storedGapRegion = useAppStore(s => s.gapExplanationRegion)
    const setGapExplanation = useAppStore(s => s.setGapExplanation)

    const explainMutation = useMutation({
        mutationFn: async () => {
            const res = await api.post('/api/impact/gap-explain', {
                api_key: apiKey,
                region: llmRegion,
                model: useAppStore.getState().llmModel,
            })
            return res.data as { explanation: string }
        },
        onSuccess: (data) => {
            setGapExplanation(data.explanation, llmRegion)
        },
    })

    const gapExplanation = explainMutation.data?.explanation
        ?? (storedGapRegion === llmRegion && llmRegion ? storedGapExplanation : '')

    const handleSpeak = () => {
        const text = gapExplanation
        if (!text) return
        if (speaking) { window.speechSynthesis.cancel(); setSpeaking(false); return }
        const utt = new SpeechSynthesisUtterance(text.replace(/#{1,6}\s*/g, '').replace(/[*_`]/g, ''))
        utt.lang = 'ja-JP'
        utt.onend = () => setSpeaking(false)
        utt.onerror = () => setSpeaking(false)
        window.speechSynthesis.speak(utt)
        setSpeaking(true)
    }

    if (!fitData || visibleTargets.length === 0) return null

    return (
        <AnalysisBlock className='space-y-3' id="impact.gap" name={'理想と現実のギャップ'} conditions={selectedRegions.size > 0 ? { 強調地域: Array.from(selectedRegions).join('、') } : {}}>
            <div className='flex items-center justify-between gap-4'>
                <h2 className='text-lg font-semibold'>理想と現実のギャップ</h2>
                <RegionMultiSelect regions={allRegions} selected={selectedRegions} onChange={setSelectedRegions} />
            </div>
            <div className='rounded border border-border p-3 bg-amber-50 text-xs text-amber-900'>
                <p className='font-semibold mb-1'>図の見方</p>
                <p>y軸：理想（平均的な重回帰式による推定値）／x軸：現実（データによる実現値）</p>
                <p>点線 <code>y=x</code> は「理想＝現実」を表す。</p>
                <p>
                    <span className='text-green-600 font-semibold'>緑</span>：現実&gt;理想（固有の努力で右にシフト）／
                    <span className='text-red-600 font-semibold'>赤</span>：現実&lt;理想（右にシフトできるポテンシャル）／
                    <span className='text-slate-400 font-semibold'>灰色</span>：ほぼ一致
                </p>
            </div>

            <div className='grid gap-4 md:grid-cols-3'>
                {visibleTargets.map((target) => (
                    <ActualVsPredictedChart
                        key={target}
                        title={target}
                        points={fitData[target]}
                        selectedRegions={selectedRegions}
                    />
                ))}

                {/* AIによる説明（単一地域） */}
                <div data-analysis-block-excluded='' className='md:col-span-2 rounded border border-border bg-card p-4 space-y-3'>
                    <div className='flex items-center justify-between'>
                        <div className='flex items-center gap-3'>
                            <h3 className='text-base font-semibold'>AIによる説明</h3>
                            <label className='text-sm'>
                                地域
                                <select
                                    className='ml-2 rounded border px-2 py-1 text-sm'
                                    value={llmRegion}
                                    onChange={e => { setLlmRegion(e.target.value); explainMutation.reset() }}
                                >
                                    <option value=''>（選択なし）</option>
                                    {allRegions.map(r => (
                                        <option key={r} value={r}>{r}</option>
                                    ))}
                                </select>
                            </label>
                        </div>
                        <div className='flex items-center gap-3'>
                            <LlmModelSelector />
                            <button
                                type='button'
                                className='text-xs text-muted-foreground underline hover:text-foreground'
                                onClick={() => setShowApiKeyInput(prev => !prev)}
                            >
                                {showApiKeyInput ? 'APIキーを隠す' : 'APIキーを入力'}
                            </button>
                        </div>
                    </div>
                    {showApiKeyInput && (
                        <div className='flex gap-2'>
                            <input
                                type='password'
                                autoComplete='off'
                                placeholder='OpenAI API Key'
                                value={apiKey}
                                onChange={e => { setApiKey(e.target.value); sessionStorage.setItem('openai_api_key', e.target.value) }}
                                className='flex-1 rounded border border-border bg-background px-3 py-2 text-sm'
                            />
                            <button
                                type='button'
                                className='rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50'
                                onClick={() => { setApiKey(''); sessionStorage.removeItem('openai_api_key') }}
                                disabled={!apiKey}
                            >クリア</button>
                        </div>
                    )}
                    <button
                        type='button'
                        disabled={!apiKey || !llmRegion || explainMutation.isPending}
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
                    {!llmRegion && <p className='text-xs text-muted-foreground'>地域を選択してください</p>}
                    {explainMutation.isError && (
                        <p className='text-sm text-red-500'>
                            {describeApiError(explainMutation.error) ?? 'エラーが発生しました'}
                        </p>
                    )}
                    {gapExplanation && (
                        <>
                            <button
                                onClick={handleSpeak}
                                className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50'
                            >
                                {speaking ? <VolumeX className='h-3 w-3' /> : <Volume2 className='h-3 w-3' />}
                                {speaking ? '停止' : '読み上げ'}
                            </button>
                            <div className='rounded-md border border-border bg-orange-50/40 p-4 text-sm overflow-y-auto max-h-96'>
                                <ReactMarkdown remarkPlugins={[remarkGfm]} components={explanationMarkdownComponents}>
                                    {gapExplanation}
                                </ReactMarkdown>
                            </div>
                        </>
                    )}
                </div>
            </div>
        </AnalysisBlock>
    )
}
