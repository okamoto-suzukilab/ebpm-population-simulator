import AnalysisBlock from '@/components/AnalysisBlock'
import { describeApiError } from '@/services/api'
import {useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Download, Loader2, Sparkles, Volume2, VolumeX } from 'lucide-react'
import { toPng } from 'html-to-image'
import {
    ScatterChart, Scatter, XAxis, YAxis, ZAxis,
    CartesianGrid, Tooltip, ResponsiveContainer,
    ReferenceLine, ReferenceArea, Cell, Legend,
} from 'recharts'
import api from '@/services/api'
import LlmModelSelector from '@/components/LlmModelSelector'
import { useAppStore } from '@/lib/store'

type Options =
  | {available: false}
  | {available: true; region_column: string; regions: string[]}

type Point = {
  name: string
  x: number | null
  y: number
  cluster: number
  dominant_pc: number
  quadrant: '強み×機会' | '弱み×機会' | '弱み×脅威' | '強み×脅威' | null
}

type Dataset = {
  region: string
  cluster_count: number
  n_components?: number
  pc_labels?: Record<string, string>
  points: Point[]
}

type RankingItem = {
  rank: number
  region: string
  value: number
}

type Ranking = {
  feature: string
  unit: string | null
  mean: number | null
  selected_region: string
  selected_ranking: number | null
  selected_value: number | null
  items: RankingItem[]
}

const PC_COLORS = ['#e36209', '#2563eb', '#16a34a', '#db2777', '#9333ea', '#0891b2', '#ca8a04', '#475569']

async function saveChartAsPng(
  container: HTMLElement | null,
  filename: string,
  title: string,
): Promise<void> {
  if (!container) return

  const pixelRatio = 2
  const fontStack = 'system-ui, "Segoe UI", "Hiragino Sans", "Yu Gothic", sans-serif'

  let chartDataUrl: string
  try {
    // html-to-image はチャート(凡例含む)を DOM ごとそのまま画像化する。
    // 自前で SVG をシリアライズするより堅牢で、外部 CSS や HTML 凡例も正しく描画される。
    chartDataUrl = await toPng(container, {
      pixelRatio,
      backgroundColor: '#ffffff',
      cacheBust: true,
    })
  } catch (e) {
    console.error('toPng failed:', e)
    alert('画像の生成に失敗しました。')
    return
  }

  const img = new Image()
  img.onload = () => {
    const titleH = title ? 44 * pixelRatio : 0
    const canvas = document.createElement('canvas')
    canvas.width = img.width
    canvas.height = img.height + titleH
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, canvas.width, canvas.height)

    if (title) {
      ctx.fillStyle = '#111827'
      ctx.font = `bold ${18 * pixelRatio}px ${fontStack}`
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillText(title, canvas.width / 2, titleH / 2)
    }

    ctx.drawImage(img, 0, titleH)

    canvas.toBlob((pngBlob) => {
      if (!pngBlob) return
      const pngUrl = URL.createObjectURL(pngBlob)
      const a = document.createElement('a')
      a.href = pngUrl
      a.download = filename
      document.body.appendChild(a)
      a.click()
      a.remove()
      setTimeout(() => URL.revokeObjectURL(pngUrl), 0)
    }, 'image/png')
  }
  img.onerror = () => {
    alert('画像の合成に失敗しました。')
  }
  img.src = chartDataUrl
}

export default function TwoDMap() {
    const defaultRegion = useAppStore(s => s.defaultRegion)
    const [region, setRegion] = useState(() => useAppStore.getState().defaultRegion)
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('openai_api_key') ?? '')
    const storedExplanation = useAppStore(s => s.twodmapExplanation)
    const storedRegion = useAppStore(s => s.twodmapExplanationRegion)
    const setTwodmapExplanation = useAppStore(s => s.setTwodmapExplanation)
    const setChatUiContext = useAppStore(s => s.setChatUiContext)


    const optionsQuery = useQuery<Options>({
        queryKey: ['twodmap-options'],
        queryFn: async () => (await api.get('/api/twodmap/options')).data,
    })

    const options = optionsQuery.data
    const regions = options?.available ? options.regions : []
    const effectiveRegion = region || regions[0] || ''
    const [selectedFeature, setSelectedFeature] = useState<string | null>(null)
    const [target, setTarget] = useState('人口増減率')

    useEffect(() => {
      setChatUiContext({ screen: 'twodmap', region: effectiveRegion, target })
    }, [effectiveRegion, target, setChatUiContext])

    const dataQuery = useQuery<Dataset>({
        queryKey: ['twodmap-data', effectiveRegion, target],
        enabled: !!effectiveRegion && options?.available === true,
        queryFn: async () => (await api.get('/api/twodmap/data', {
          params: { region: effectiveRegion, target } })).data,
    })

    const rankingQuery = useQuery<Ranking>({
      queryKey: ['twodmap-ranking', selectedFeature, effectiveRegion],
      enabled: !!selectedFeature && !!effectiveRegion && options?.available === true,
      queryFn: async () => (await api.get('/api/twodmap/ranking', {
        params: { feature: selectedFeature, region: effectiveRegion },
      })).data,
    })

    const explanationMutation = useMutation({
        mutationFn: async () => {
            const response = await api.post('/api/twodmap/explain',
               { api_key: apiKey, region: effectiveRegion, target, model: useAppStore.getState().llmModel }
            )
            return response.data as { explanation: string }
        },
        onSuccess: (data) => {
            setTwodmapExplanation(data.explanation, effectiveRegion)
        },
    })

    const grouped = useMemo(() => {
      const points = dataQuery.data?.points || []
      const map = new Map<number, Point[]>()
      for (const point of points) {
        if (point.x === null) continue
        const key = point.dominant_pc || 0
        if (!map.has(key)) map.set(key, [])
        map.get(key)!.push(point)
      }
      return Array.from(map.entries()).sort(([a], [b]) => a - b)
    }, [dataQuery.data])

    if (optionsQuery.isLoading) return <div className='text-muted-foreground'>読み込み中...</div>
    if (!options?.available) {
      return (
          <div className='rounded border border-border bg-card p-4 text-sm text-red-500'>
              先に PCA → Impact 分析を実行し、「想定される原因」シートをアップロードしてください。
          </div>
      )
    }



    return (
        <div className='space-y-4'>
            <div className='flex items-end gap-4 flex-wrap'>
              <label className="text-sm">
                地域
                <select
                  className="ml-2 rounded border px-2 py-1"
                  value={effectiveRegion}
                  onChange={(e) => setRegion(e.target.value)}
                >
                  {regions.map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </label>
              <label className="text-sm">
                対象指標
                <select
                  className="ml-2 rounded border px-2 py-1"
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                >
                  <option value="人口増減率">人口増減率</option>
                  <option value="社会増減率">社会増減率</option>
                  <option value="自然増減率">自然増減率</option>
                </select>
              </label>
            </div>

            <div className='text-sm text-muted-foreground space-y-0.5'>
              <p>横軸：各説明変数の標準化値（平均0），縦軸：{target}への寄与度，色：混合比率が最も大きい主成分．</p>
              <p>① 右上（標準化値&gt;0 &amp; 寄与度&gt;0）→ 人口増に寄与する変数が強い（現状維持を目指す・強み）</p>
              <p>② 左上（標準化値&lt;0 &amp; 寄与度&gt;0）→ 人口増に寄与する変数が弱い（改善を目指す・伸びしろ）</p>
              <p>③ 左下（標準化値&lt;0 &amp; 寄与度&lt;0）→ 人口減に寄与する変数が弱い（現状維持を目指す・強み）</p>
              <p>④ 右下（標準化値&gt;0 &amp; 寄与度&lt;0）→ 人口減に寄与する変数が強い（改善を目指す・伸びしろ）</p>
            </div>

            <div className='grid grid-cols-1 gap-6 lg:grid-cols-[2fr_1fr]'>
              <ChartPanel
                grouped={grouped}
                loading={dataQuery.isLoading}
                pcLabels={dataQuery.data?.pc_labels || {}}
                region={effectiveRegion}
                onPointClick={(name) =>
                  setSelectedFeature((prev) => (prev === name ? null : name))
                }
                selectedFeature={selectedFeature}
                target={target}
              />
              <ExplanationPanel
                apiKey={apiKey}
                setApiKey={(v) => {
                  setApiKey(v)
                  if (v) sessionStorage.setItem('openai_api_key', v)
                  else sessionStorage.removeItem('openai_api_key')
                }}
                onExplain={() => explanationMutation.mutate()}
                pending={explanationMutation.isPending}
                explanation={explanationMutation.data?.explanation ?? (storedRegion === effectiveRegion ? storedExplanation : '')}
                error = {describeApiError(explanationMutation.error)}
              />
            </div>


            {selectedFeature && (
              <RankingPanel
                ranking={rankingQuery.data}
                loading={rankingQuery.isLoading}
                error={describeApiError(rankingQuery.error)}
                onClose={() => setSelectedFeature(null)}
                defaultRegion={defaultRegion}
              />
            )}
        </div>
    )
}

function ChartPanel({grouped, loading, pcLabels, region, onPointClick, selectedFeature, target}: {
  grouped: [number, Point[]][]
  loading: boolean
  pcLabels: Record<string, string>
  region: string
  onPointClick: (name: string) => void
  selectedFeature: string | null
  target: string
}) {
  const chartRef = useRef<HTMLDivElement | null>(null)

  const axisDomain = useMemo(() => {
    const allPoints = grouped.flatMap(([, pts]) => pts)
    const xs = allPoints.map(p => p.x).filter((v): v is number => v !== null)
    const ys = allPoints.map(p => p.y)
    if (xs.length === 0 || ys.length === 0) return { x: [-3, 3] as [number, number], y: [-0.1, 0.1] as [number, number] }
    const xPad = Math.max((Math.max(...xs) - Math.min(...xs)) * 0.15, 0.3)
    const yPad = Math.max((Math.max(...ys) - Math.min(...ys)) * 0.15, 0.005)
    return {
      x: [Math.floor((Math.min(...xs) - xPad) * 10) / 10, Math.ceil((Math.max(...xs) + xPad) * 10) / 10] as [number, number],
      y: [Math.floor((Math.min(...ys) - yPad) * 1000) / 1000, Math.ceil((Math.max(...ys) + yPad) * 1000) / 1000] as [number, number],
    }
  }, [grouped])

  const handleSave = () => {
    const safeRegion = (region || 'region').replace(/[\\/:*?"<>|]/g, '_')
    void saveChartAsPng(
      chartRef.current,
      `2dmap_${safeRegion}.png`,
      `${region}の2次元マップ`,
    )
  }

  return (
    <AnalysisBlock className='rounded border border-border bg-card p-4 space-y-2' id="twodmap.quadrant_chart" name={'4象限の散布図'} conditions={{ ...(region ? { 地域: region } : {}), ...(target ? { 対象指標: target } : {}), ...(selectedFeature ? { 選択中の変数: selectedFeature } : {}) }}>
      <div className='flex justify-end'>
        <button
          type='button'
          onClick={handleSave}
          disabled={loading || grouped.length === 0}
          className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50 disabled:opacity-50'
        >
          <Download className='h-3 w-3' />
          画像として保存
        </button>
      </div>
      {loading && <div className='text-muted-foreground'>計算中...</div>}
      <div ref={chartRef}>
      <ResponsiveContainer width="100%" height={650}>
        <ScatterChart margin={{ top: 30, right: 40, bottom: 60, left: 80 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            type="number" dataKey="x" name="標準化値"
            domain={axisDomain.x}
            allowDataOverflow={false}
            tickFormatter={(v: number) => v.toFixed(1)}
            tick={{ fontSize: 12, fill: '#374151' }}
            tickMargin={8}
            label={{
              value: '標準化値',
              position: 'insideBottom',
              offset: -25,
              style: { fontSize: 16, fontWeight: 700, fill: '#111827', textAnchor: 'middle' },
            }}
          />
          <YAxis
            type="number" dataKey="y" name="寄与度"
            domain={axisDomain.y}
            allowDataOverflow={false}
            tickFormatter={(v: number) => v.toFixed(3)}
            tick={{ fontSize: 12, fill: '#374151' }}
            tickMargin={8}
            label={{
              value: `${target}への寄与度`,
              angle: -90,
              position: 'insideLeft',
              offset: -15,
              style: { fontSize: 16, fontWeight: 700, fill: '#111827', textAnchor: 'middle' },
            }}
          />
          <ZAxis range={[160, 160]} />
          {/* 右上・左下: 薄いピンク */}
          <ReferenceArea x1={0} x2={axisDomain.x[1]} y1={0} y2={axisDomain.y[1]} fill="#fce4ec" fillOpacity={0.4} />
          <ReferenceArea x1={axisDomain.x[0]} x2={0} y1={axisDomain.y[0]} y2={0} fill="#fce4ec" fillOpacity={0.4} />
          {/* 右下・左上: 薄いブルー */}
          <ReferenceArea x1={0} x2={axisDomain.x[1]} y1={axisDomain.y[0]} y2={0} fill="#e3f2fd" fillOpacity={0.4} />
          <ReferenceArea x1={axisDomain.x[0]} x2={0} y1={0} y2={axisDomain.y[1]} fill="#e3f2fd" fillOpacity={0.4} />
          <ReferenceLine x={0} stroke='#64748b' strokeDasharray="3 3" />
          <ReferenceLine y={0} stroke='#64748b' strokeDasharray="3 3" />
          <Tooltip
            cursor={{ strokeDasharray: '3 3' }}
            isAnimationActive={false}
            content={({payload}) => {
              const p = payload?.[0]?.payload as Point | undefined
              if (!p) return null
              const pcKey = `PC${p.dominant_pc}`
              const pcLabel = pcLabels[pcKey]
              return (
                <div className="rounded bg-white border border-border p-2 text-xs shadow">
                  <div className="font-semibold">{p.name}</div>
                  <div>標準化値: {p.x?.toFixed(2)}</div>
                  <div>寄与度: {p.y.toFixed(4)}</div>
                  <div>象限: {p.quadrant ?? '不明'}</div>
                  <div>最寄与主成分: {pcKey}{pcLabel ? `（${pcLabel}）` : ''}</div>
                </div>
              )
            }}
          />
          <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 12 }} />
          {grouped.map(([pcId, points]) => {
            const color = PC_COLORS[(Math.max(pcId, 1) - 1) % PC_COLORS.length]
            const key = `PC${pcId}`
            const label = pcLabels[key] ? `${key}: ${pcLabels[key]}` : key
            return (
              <Scatter
              key={pcId}
              name={label}
              data={points}
              fill={color}
              onClick={(data) => {
                const point = data as unknown as Point
                if (point?.name)  onPointClick(point.name)
              }}
              cursor="pointer"
              >
                {points.map((p, i) => (
                  <Cell
                  key={i}
                  fill={color}
                  stroke={selectedFeature === p.name ? '#111827' : 'none'}
                  strokeWidth={selectedFeature === p.name ? 2 : 0}
                  />
                ))}
              </Scatter>
            )
          })}
        </ScatterChart>
      </ResponsiveContainer>
      </div>
    </AnalysisBlock>
  )
}


function ExplanationPanel({
  apiKey, setApiKey, onExplain, pending, explanation, error
}: {
  apiKey: string
  setApiKey: (v: string) => void
  onExplain: () => void
  pending: boolean
  explanation?: string
  error?: string
}) {
  const [speaking, setSpeaking] = useState(false)
  const [showApiKey, setShowApiKey] = useState(false)

  const handleSpeak = () => {
    if (!explanation) return
    if (speaking) {
      window.speechSynthesis.cancel()
      setSpeaking(false)
      return
    }
    const text = explanation.replace(/#{1,6}\s*/g, '').replace(/[*_`]/g, '')
    const utt = new SpeechSynthesisUtterance(text)
    utt.lang = 'ja-JP'
    utt.onend = () => setSpeaking(false)
    utt.onerror = () => setSpeaking(false)
    window.speechSynthesis.speak(utt)
    setSpeaking(true)
  }

  return (
    <div className='rounded border border-border bg-card p-4 space-y-3'>
      <div className='flex items-center justify-between'>
        <h2 className='text-lg font-semibold'>AIによる説明</h2>
        <div className='flex items-center gap-3'>
          <LlmModelSelector />
          <button
            type='button'
            className='text-xs text-muted-foreground underline hover:text-foreground'
            onClick={() => setShowApiKey(prev => !prev)}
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
            onChange={(e) => {
              setApiKey(e.target.value)
              if (e.target.value) sessionStorage.setItem('openai_api_key', e.target.value)
              else sessionStorage.removeItem('openai_api_key')
            }}
            className='flex-1 rounded border border-border bg-background px-3 py-2 text-sm'
          />
          <button
            type='button'
            className='rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:opacity-50 disabled:cursor-not-allowed'
            onClick={() => { setApiKey(''); sessionStorage.removeItem('openai_api_key') }}
            disabled={!apiKey}
          >クリア</button>
        </div>
      )}
      <button
        type='button'
        disabled={!apiKey || pending}
        onClick={onExplain}
        className='inline-flex items-center gap-2 rounded bg-[#e36209] px-4 py-2 text-sm text-white transition-all hover:bg-[#c45508] disabled:opacity-50 disabled:cursor-not-allowed'
      >
        {pending ? (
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
      {error && <div className='text-sm text-red-500'>{error}</div>}
      {explanation && (
        <>
          <button
            onClick={handleSpeak}
            className='inline-flex items-center gap-1 rounded border border-border bg-white px-2 py-1 text-xs hover:bg-gray-50'
          >
            {speaking ? <VolumeX className='h-3 w-3' /> : <Volume2 className='h-3 w-3' />}
            {speaking ? '停止' : '読み上げ'}
          </button>
          <div className='text-sm'>
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                h2: ({ children }) => <h2 className="mb-2 mt-4 text-lg font-semibold text-foreground border-b border-border pb-1">{children}</h2>,
                h3: ({ children }) => <h3 className="mb-2 mt-3 text-base font-semibold text-foreground">{children}</h3>,
                p:  ({ children }) => <p className="mb-2 text-sm text-foreground">{children}</p>,
                ul: ({ children }) => <ul className="mb-3 ml-5 list-disc space-y-1 text-sm">{children}</ul>,
                ol: ({ children }) => <ol className="mb-3 ml-5 list-decimal space-y-1 text-sm">{children}</ol>,
                li: ({ children }) => <li className="leading-relaxed text-foreground">{children}</li>,
                strong: ({ children }) => <strong className="font-bold text-[#e36209]">{children}</strong>,
                hr: () => <hr className="my-4 border-t border-border" />,
              }}
            >
              {explanation}
            </ReactMarkdown>
          </div>
        </>
      )}
    </div>
  )
}

function RankingPanel({
  ranking, loading, error, onClose, defaultRegion,
}: {
  ranking: Ranking | undefined
  loading: boolean
  error?: string
  onClose: () => void
  defaultRegion?: string
}) {
  useEffect(() => {
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [onClose])

  return (
    <div
      className='fixed inset-0 z-40 flex items-center justify-center bg-black/40'
      onClick={onClose}
    >
      <AnalysisBlock
        className='bg-white rounded-lg shadow-xl p-6 w-[700px] max-w-[95vw] space-y-3'
        onClick={e => e.stopPropagation()}
        id='twodmap.feature_ranking'
        name={`${ranking?.feature ?? '変数'}の市町村ランキング`}
        conditions={ranking?.feature ? { 指標: ranking.feature } : {}}
        isModal
      >
        <div className='flex items-start justify-between'>
          <div>
            <h2 className='text-lg font-semibold'>{ranking?.feature ?? '...'}の市町村ランキング</h2>
            {ranking && (
              <p className='text-sm text-muted-foreground'>
                {ranking.selected_region}：{
                  ranking.selected_ranking != null
                    ? `全${ranking.items.length}地域中${ranking.selected_ranking}位`
                    : '順位不明'
                }
                {ranking.selected_value !== null &&
                  ` （値 ${ranking.selected_value.toFixed(2)} / 平均 ${ranking.mean?.toFixed(2)}）`
                }
              </p>
            )}
          </div>
          <button
            type='button'
            onClick={onClose}
            className='text-gray-400 hover:text-gray-700 text-xl leading-none'
          >✕</button>
        </div>

        {loading && <div className='text-muted-foreground'>読み込み中...</div>}
        {error && <div className='text-sm text-red-500'>{error}</div>}

        {ranking && ranking.items.length > 0 && (
          <ResponsiveContainer width='100%' height={320}>
            <ScatterChart margin={{ top: 20, right: 30, bottom: 40, left: 60 }}>
              <CartesianGrid strokeDasharray='3 3' />
              <XAxis
                type='number' dataKey='rank' name='順位'
                domain={[1, ranking.items.length]}
                allowDecimals={false}
                tick={{ fontSize: 12, fill: '#374151' }}
                label={{
                  value: '順位',
                  position: 'insideBottom',
                  offset: -10,
                  style: { fontSize: 14, fontWeight: 600, fill: '#111827' },
                }}
              />
              <YAxis
                type='number' dataKey='value' name='値'
                tick={{ fontSize: 12, fill: '#374151' }}
                label={{
                  value: ranking.feature,
                  angle: -90,
                  position: 'insideLeft',
                  offset: -5,
                  style: { fontSize: 14, fontWeight: 600, fill: '#111827', textAnchor: 'middle' },
                }}
              />
              <ZAxis range={[60, 60]} />
              {ranking.mean !== null && (
                <ReferenceLine
                  y={ranking.mean}
                  stroke='#64748b'
                  strokeDasharray='4 4'
                  label={{ value: `平均 ${ranking.mean.toFixed(2)}`, position: 'right', fill: '#64748b', fontSize: 11 }}
                />
              )}
              <Tooltip
                cursor={{ strokeDasharray: '3 3' }}
                isAnimationActive={false}
                content={({ payload }) => {
                  const p = payload?.[0]?.payload as RankingItem | undefined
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
              <Scatter
                data={ranking.items.filter(i => i.region !== ranking.selected_region && i.region !== defaultRegion)}
                fill='#94a3b8'
              />
              {defaultRegion && defaultRegion !== ranking.selected_region && (
                <Scatter
                  data={ranking.items.filter(i => i.region === defaultRegion)}
                  fill='#2563eb'
                >
                  {ranking.items.filter(i => i.region === defaultRegion).map((_, i) => (
                    <Cell key={i} fill='#2563eb' stroke='#111827' strokeWidth={2} />
                  ))}
                </Scatter>
              )}
              <Scatter
                data={ranking.items.filter(i => i.region === ranking.selected_region)}
                fill='#e36209'
              >
                {ranking.items
                  .filter(i => i.region === ranking.selected_region)
                  .map((_, i) => (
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
