import AnalysisBlock from '@/components/AnalysisBlock'
import type { SimResult } from '@/services/analysisTypes'
import { describeApiError } from '@/services/api'
import { useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import api from "@/services/api";
import { useAppStore } from '@/lib/store'

import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Cell, Legend, LabelList,
} from 'recharts';

// --- options のレスポンス型（build_simulation_options の返り値に対応） ---
type VariableOption = { name: string; scale: number; mean: number }

// 要因分解（積み上げ棒グラフ用）。複合指標はサブ指標ごとに符号付き寄与の系列を持つ。
type DecompSeries = { name: string; values: number[] }
type Decomposition = Record<string, { labels: string[]; series: DecompSeries[] }>

type Options =
  | { available: false }
  | {
      available: true
      region_column: string
      regions: string[]
      targets: string[]
      variables: VariableOption[]
      // 地域 -> { 変数名: 現状の実数値 }
      current_values: Record<string, Record<string, number>>
      pc_labels: Record<string, string>
      n_components: number | null
      // 地域 -> 指標 -> 要因分解（市町村ごとに異なる）
      decomposition: Record<string, Decomposition>
    }

type VariableChange = { name: string; mode: "percent" | "absolute"; value: number }
type PcChange = { pc: string; mode: "deviation" | "percent"; value: number }
type Correlation = { 
    columns: string[]
    matrix: (number | null)[][]
}

export default function Simulation() {
  const setChatUiContext = useAppStore(s => s.setChatUiContext)
  const [region, setRegion] = useState('')
  const [target, setTarget] = useState('')
  const [panelMode, setPanelMode] = useState<'variable' | 'pc'>('variable')

  const [variableChanges, setVariableChanges] = useState<VariableChange[]>([])
  const [pcChanges, setPcChanges] = useState<PcChange[]>([])

  const [draftVar, setDraftVar] = useState("")
  const [draftMode, setDraftMode] = useState<"percent" | "absolute">("percent")
  const [draftValue, setDraftValue] = useState("")

  const [draftPc, setDraftPc] = useState("")
  const [draftPcMode, setDraftPcMode] = useState<"deviation" | "percent">("deviation")
  const [draftDev, setDraftDev] = useState("")

  const optionsQuery = useQuery<Options>({
    queryKey: ['simulation-options'],
    queryFn: async () => (await api.get('/api/simulation/options')).data,
  })

  const options = optionsQuery.data

  // フックは早期returnより前にすべて呼ぶ（Rules of Hooks）。
  // body は mutate() の引数で渡し、effectiveRegion 等の参照を早期return後に閉じ込めない。
  const runMutation = useMutation({
    mutationFn: async (body: {
      region: string
      target: string
      variable_changes: VariableChange[]
      pc_changes: PcChange[]
    }) => (await api.post('/api/simulation/run', body)).data as SimResult,
    onSuccess: (result) => {
      setChatUiContext({ screen: 'simulation', region: result.region, target: result.target })
    },
  })

  const correlationQuery = useQuery<Correlation>({
    queryKey: ['data-correlation'],
    queryFn: async () => (await api.get('/api/data/correlation')).data,
  })

  // --- 早期return① 読み込み中 ---
  if (optionsQuery.isLoading) {
    return <div className='text-muted-foreground'>読み込み中...</div>
  }

  // --- 早期return② 未準備（available:false）→ 案内パネル ---
  if (!options?.available) {
    return (
      <div className='rounded border border-border bg-card p-4 text-sm text-red-500'>
        先に PCA →（4）重回帰分析 を実行し、「想定される原因」シートをアップロードしてください。
      </div>
    )
  }

  // ここから options は available:true 確定
  const regions = options.regions
  const targets = options.targets
  const effectiveRegion = region || regions[0] || ''
  const effectiveTarget = target || targets[0] || ''

  // 選択中の地域の現状実数値（B-2 の操作パネルで使う）
  const currentValues = options.current_values[effectiveRegion] || {}
  const pcNames = Array.from({ length: options.n_components || 0 }, (_, i) => `PC${i + 1}`)

  const correlation = correlationQuery.data
  const topCorrelated = (() => {
    if (!correlation || !draftVar) return []
    const idx = correlation.columns.indexOf(draftVar)
    if (idx < 0) return []
    return correlation.columns
        .map((name, j) => ({ name, corr: correlation.matrix[idx][j] }))
        .filter((d) => d.name !== draftVar && d.corr != null)
        .sort((a, b) => Math.abs(b.corr as number) - Math.abs(a.corr as number))
        .slice(0, 3)
  })()

  const addVariableChange = () => {
    if (!draftVar || !draftValue) return
    setVariableChanges((prev) => [
        ...prev.filter((c) => c.name !== draftVar),
        { name: draftVar, mode: draftMode, value: parseFloat(draftValue) },
    ])
    setDraftValue("")
  }
  const removeVariableChange = (name: string) => {
    setVariableChanges((prev) => prev.filter((c) => c.name !== name))
  }

  const addPcChange = () => {
    if (!draftPc || !draftDev) return
    setPcChanges((prev) => [
        ...prev.filter((c) => c.pc !== draftPc),
      { pc: draftPc, mode: draftPcMode, value: Number(draftDev) },
    ])
    setDraftDev("")
  }

  const removePcChange = (pc: string) =>
        setPcChanges((prev) => prev.filter((c) => c.pc !== pc))

  // モード切替時は追加済みの変数・主成分・入力中ドラフトをすべてクリアする。
  // （変数モードとPCモードの変更が混在したまま実行されるのを防ぐ）
  const switchPanelMode = (mode: 'variable' | 'pc') => {
    if (mode === panelMode) return
    setPanelMode(mode)
    setVariableChanges([])
    setPcChanges([])
    setDraftVar("")
    setDraftValue("")
    setDraftPc("")
    setDraftDev("")
  }

const hasChanges = variableChanges.length > 0 || pcChanges.length > 0

  return (
    <div className='space-y-4'>
      <div>
        <h1 className='text-2xl font-bold'>{effectiveRegion} のシミュレーション</h1>
        <p className='text-sm text-muted-foreground'>
          変数（実際の施設数・人数など）や主成分を動かしたとき、
          {effectiveTarget} がどう変化するかを試算します。
        </p>
      </div>

      <div className='flex flex-wrap items-end gap-4'>
        <label className='text-sm'>
          地域
          <select
            className='ml-2 rounded border px-2 py-1'
            value={effectiveRegion}
            onChange={(e) => setRegion(e.target.value)}
          >
            {regions.map((r) => (
              <option key={r} value={r}>{r}</option>
            ))}
          </select>
        </label>

        <label className='text-sm'>
          シミュレーションしたい指標
          <select
            className='ml-2 rounded border px-2 py-1'
            value={effectiveTarget}
            onChange={(e) => setTarget(e.target.value)}
          >
            {targets.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </label>
      </div>

      {/* 選択中の市町村・指標の要因分解（参考・常時表示） */}
      <DecompositionChart
        region={effectiveRegion}
        target={effectiveTarget}
        decomp={options.decomposition[effectiveRegion]?.[effectiveTarget]}
      />

      {/* モード切替 */}
      <div className='flex gap-4 text-sm'>
        <label className='flex items-center gap-1'>
            <input
                type="radio"
                checked={panelMode === 'variable'}
                onChange={() => switchPanelMode('variable')}
            />
            属性-IIのシミュレーション
        </label>
        <label className='flex items-center gap-1'>
            <input
                type="radio"
                checked={panelMode === 'pc'}
                onChange={() => switchPanelMode('pc')}
            />
            属性-Iのシミュレーション
        </label>
      </div>

      {panelMode === 'variable' && (
        <div className='rounded border border-border p-4 bg-card space-y-3'>
            <div className='flex flex-wrap gap-2 items-end text-sm'>
                <label>
                    変数
                    <select
                        className='ml-2 rounded border px-2 py-1'
                        value={draftVar}
                        onChange={(e) => setDraftVar(e.target.value)}
                    >
                        <option value="">選択してください</option>
                        {options.variables.map((v) => (
                            <option key={v.name} value={v.name}>
                                {v.name}
                            </option>
                        ))}
                    </select>
                </label>

                <span className='text-muted-foreground'>現状: {draftVar && draftVar in currentValues 
                ? currentValues[draftVar].toLocaleString() : '-'}</span>

                <select
                    className='rounded border px-2 py-1'
                    value={draftMode}
                    onChange={(e) => setDraftMode(e.target.value as "percent" | "absolute")}
                >
                    <option value="percent">変化率(%)</option>
                    <option value="absolute">絶対値変化</option>
                </select>

                <input
                    type="number"
                    className='w-24 rounded border px-2 py-1'
                    placeholder={draftMode === "percent" ? "+10" : "+100"}
                    value={draftValue}
                    onChange={(e) => setDraftValue(e.target.value)}
                />
                <button
                    type="button"
                    onClick={addVariableChange}
                    disabled={!draftVar || !draftValue || draftValue === ""}
                    className="rounded-md bg-sky-600 px-4 py-1.5 font-semibold text-white shadow-sm transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-gray-300 disabled:text-gray-500 disabled:shadow-none"
                >
                    ＋ 追加
                </button>
            </div>
            {draftVar && topCorrelated.length > 0 && (
                <div className='rounded bg-sky-50 px-3 py-2 text-sm text-gray-700'>
                    <span className='font-semibold'>{draftVar} と相関が高い説明変数Top3:</span>
                    <ul className='space-y-0.5 mt-1'>
                        {topCorrelated.map((d) => (
                            <li key={d.name} className='flex justify-between'>
                                <span>{d.name}</span>
                                <span className={'font-mono ${(d.corr as number) >= 0 ? "text-green-600" : "text-red-600"}'}>
                                    相関係数 = {(d.corr as number).toFixed(2)}
                                </span>
                            </li>
                        ))}
                    </ul>
                </div>
             )}

            {variableChanges.length > 0 && (
                <ul className='space-y-1 text-sm'>
                    {variableChanges.map((c) => (
                        <li key={c.name} className='flex items-center justify-between rounded bg-gray-50 px-2 py-1'>
                            <span>{c.name}を{c.mode === "percent" ? `${c.value}%` : `${c.value}`}変更</span>
                            <button 
                                type="button"
                                onClick={() => removeVariableChange(c.name)}
                                className='text-red-500 hover:underline text-sm'
                            >
                                削除
                            </button>
                        </li>
                    ))}
                </ul>

            )}
        </div>
      )}

        {panelMode === 'pc' && (
        <div className='rounded border border-border p-4 bg-card space-y-3'>
            <div className='flex flex-wrap gap-2 items-end text-sm'>
                <label>
                    主成分
                    <select
                        className='ml-2 rounded border px-2 py-1'
                        value={draftPc}
                        onChange={(e) => setDraftPc(e.target.value)}
                    >
                        <option value="">選択してください</option>
                        {pcNames.map((pc) => (
                            <option key={pc} value={pc}>
                                {options.pc_labels[pc] ? `${pc}: ${options.pc_labels[pc]}` : pc}
                            </option>
                        ))}
                    </select>
                </label>

                <select
                    className='rounded border px-2 py-1'
                    value={draftPcMode}
                    onChange={(e) => setDraftPcMode(e.target.value as "deviation" | "percent")}
                >
                    <option value="deviation">偏差値</option>
                    <option value="percent">変化率(%)</option>
                </select>

                <label>
                    {draftPcMode === "deviation" ? "偏差値の増減" : "標準偏差比(%)"}
                    <input
                        type="number"
                        className='w-24 rounded border px-2 py-1 ml-2'
                        placeholder={draftPcMode === "deviation" ? "+5" : "+20"}
                        value={draftDev}
                        onChange={(e) => setDraftDev(e.target.value)}
                    />
                </label>

                <button
                    type="button"
                    onClick={addPcChange}
                    disabled={!draftPc || !draftDev || draftDev === ""}
                    className="rounded-md bg-sky-600 px-4 py-1.5 font-semibold text-white shadow-sm transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-gray-300 disabled:text-gray-500 disabled:shadow-none"
                >
                    ＋ 追加
                </button>
            </div>

            {pcChanges.length > 0 && (
                <ul className='space-y-1 text-sm'>
                    {pcChanges.map((c) => (
                        <li key={c.pc} className='flex items-center justify-between rounded bg-gray-50 px-2 py-1'>
                            <span>{c.pc}の{c.mode === "deviation" ? `偏差値を${c.value}` : `${c.value}%`}変更</span>
                            <button
                                type="button"
                                onClick={() => removePcChange(c.pc)}
                                className='text-red-500 hover:underline text-sm'
                            >
                                削除
                            </button>
                        </li>
                    ))}
                </ul>
            )}
        </div>
      )}

      <div className='flex items-center gap-3'>
        <button
          type="button"
          onClick={() => runMutation.mutate({
            region: effectiveRegion,
            target: effectiveTarget,
            variable_changes: variableChanges,
            pc_changes: pcChanges,
          })}
          disabled={!hasChanges || runMutation.isPending}
          className="rounded bg-[#e36209] px-4 py-2 text-white disabled:opacity-50"
        >
          {runMutation.isPending ? "実行中..." : "シミュレーションを実行"}
        </button>
        {!hasChanges && (
            <span className='text-sm text-muted-foreground'>変数または主成分を1つ以上追加してください。</span>
        )}
      </div>

      {runMutation.error != null && (
        <div className='text-sm text-red-500'>
            {describeApiError(runMutation.error) ?? 'シミュレーションの実行に失敗しました'}
        </div>
      )}

      {runMutation.data && <ResultSummary result={runMutation.data} />}
    </div>
  );
};

function ResultSummary({ result }: { result: SimResult }) {

    const improved = result.delta > 0 
    const fmt = (v: number) => v.toFixed(2)
    const sign = result.delta > 0 ? "+" : ""

    return (
        <div className='rounded border border-border p-4 bg-card space-y-3'>
            <h2 className='text-lg font-bold'>シミュレーション結果</h2>
            <div className='flex items-center justify-center gap-4'>
                <div className='text-center'>
                    <div className="text-xs text-muted-foreground">変更前</div>
                    <div className='text-2xl font-bold'>{fmt(result.baseline.predicted)}%</div>
                </div>
                <div className='text-2xl text-muted-foreground'>→</div>
                <div className='text-center'>
                    <div className="text-xs text-muted-foreground">変更後</div>
                    <div className={`text-2xl font-bold ${improved ? "text-green-600" : "text-red-600"}`}>
                        {fmt(result.after)}%
                    </div>
                </div>
                <div className={`text-lg font-bold ${improved ? "text-green-600" : "text-red-600"}`}>
                    ({sign}{fmt(result.delta)}%)
                </div>
            </div>

            <BeforeAfterChart result={result} />

            <p className="text-xs text-muted-foreground">※ 変更前は回帰モデルによる予測値です（実測値 {fmt(result.baseline.actual)}%）。</p>

            {result.warnings.length > 0 && (
                <ul className='text-sm text-amber-600 list-disc pl-5'>
                    {result.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                    ))}
                </ul>
            )}
        <ContributionChart result={result} />
        {result.variable_effects.length > 0 && <RealValueTable result={result} />}
        </div>
    )
}

function BeforeAfterChart({ result }: { result: SimResult }) {
    const improved = result.delta > 0
    const data = [
        { name: '変更前', value: result.baseline.predicted, fill: '#94a3b8' },
        { name: '変更後', value: result.after, fill: improved ? '#16a34a' : '#dc2626' },
    ]
    const values = data.map((d) => d.value)
    const min = Math.min(0 , ...values)
    const max = Math.max(0, ...values)
    const pad = (max- min) * 0.5 || 1
    const domain: [number, number] = [min - pad, max + pad]

    const labelPos: 'top' | 'bottom' = data.every((d) => d.value >= 0) ? 'top' : 'bottom'
    return (
        <AnalysisBlock className='space-y-1' id="simulation.before_after" name={"変更前→変更後の変化"} conditions={{ ...(result.target ? { 目的変数: result.target } : {}) }}>
            <h3 className='text-sm font-semibold'>{result.target}の変化（変更前 → 変更後）</h3>
            <ResponsiveContainer width="100%" height={240}>
                <BarChart data={data} margin={{ top: 24, right: 24, left: 8, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" tick={{ fontSize: 13, fill: '#374151' }} />
                    <YAxis domain={domain} tick={{ fontSize: 12, fill: '#374151' }} tickFormatter={(v) => `${Number(v).toFixed(2)}%`} />
                    <ReferenceLine y={0} stroke="#64748b" />
                    <Tooltip
                        formatter={(v) => [`${Number(v).toFixed(2)}%`, result.target]}
                        cursor={{ fill: 'rgba(0,0,0,0.04)' }}
                    />
                    <Bar dataKey="value" maxBarSize={90}>
                        <LabelList dataKey="value" position={labelPos} formatter={(v) => `${Number(v).toFixed(2)}%`} />
                        {data.map((d, i) => (
                            <Cell key={i} fill={d.fill} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>
        </AnalysisBlock>
    )
}

// 長いラベルを指定文字数で折り返し、最大行数を超える分は末尾を省略記号にする
function wrapLabel(text: string, maxPerLine: number, maxLines: number): string[] {
    const lines: string[] = []
    let rest = text
    while (rest.length > 0 && lines.length < maxLines) {
        if (lines.length === maxLines - 1 && rest.length > maxPerLine) {
            lines.push(rest.slice(0, Math.max(1, maxPerLine - 1)) + '…')
            rest = ''
        } else {
            lines.push(rest.slice(0, maxPerLine))
            rest = rest.slice(maxPerLine)
        }
    }
    return lines
}

// recharts の縦軸(category)用カスタム tick。長い変数名を複数行で表示する。
function WrappedYTick(props: { x?: number; y?: number; payload?: { value: string }; maxPerLine?: number; maxLines?: number; fontSize?: number }) {
    const { x, y, payload, maxPerLine = 20, maxLines = 2, fontSize = 11 } = props
    const lines = wrapLabel(String(payload?.value ?? ''), maxPerLine, maxLines)
    const lineHeight = fontSize + 2
    return (
        <text x={x} y={y} textAnchor="end" dominantBaseline="central" fontSize={fontSize} fill="#374151">
            {lines.map((line, i) => (
                <tspan key={i} x={x} dy={i === 0 ? -((lines.length - 1) * lineHeight) / 2 : lineHeight}>
                    {line}
                </tspan>
            ))}
        </text>
    )
}

function ContributionChart({ result }: { result: SimResult }) {

    const items = [
        ...result.variable_effects.map((v) => ({ label: v.name, value: v.target_delta })),
        ...result.pc_effects.map((e) => ({
            label: e.label ? `${e.pc}: ${e.label}` : e.pc,
            value: e.target_delta,
        })),
    ]
    if (items.length === 0)  return null

    return (
        <AnalysisBlock className='space-y-1' id="simulation.factor_effects" name={"各要因の影響"} conditions={{ ...(result.target ? { 目的変数: result.target } : {}) }}>
            <h3 className='text-sm font-semibold'>各要因の{result.target}への影響（{result.unit}）</h3>
            <ResponsiveContainer width="100%" height={Math.max(160, items.length * 52)}>
                <BarChart data={items} layout="vertical" margin={{ top: 8, right: 24, left: 16, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                    type="number"
                    tick={{ fontSize: 12, fill: '#374151' }}
                    />
                    <YAxis
                    type="category"
                    dataKey="label"
                    width={160}
                    interval={0}
                    tick={<WrappedYTick maxPerLine={11} maxLines={2} fontSize={12} />}
                    />
                    <ReferenceLine x={0} stroke="#64748b"/>
                    <Tooltip
                        cursor={{ fill: 'rgba(0, 0, 0, 0.04)' }}
                        formatter={(value) => [`${Number(value).toFixed(3)} ${result.unit}`, "影響"]}
                    />
                    <Bar dataKey="value">
                        {items.map((it, i) => (
                            <Cell key={i} fill={it.value >= 0 ? "#16a34a" : "#dc2626"} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>
            <p className="text-xs text-muted-foreground">
                緑＝指標を押し上げる方向、赤＝押し下げる方向。棒の長さが影響の大きさです。
            </p>
        </AnalysisBlock>
    )
}

function RealValueTable({ result }: { result: SimResult }) {
    const fmt = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 2 })
    const rows = result.variable_effects
    if (rows.length === 0) return null

    return (
        <AnalysisBlock className='space-y-1' id="simulation.variable_changes" name={"変数の変化（実数値）"} conditions={{ ...(result.target ? { 目的変数: result.target } : {}) }}>
            <h3 className='text-sm font-semibold'>変数の変化（実数値）</h3>
            <table className='w-full text-sm border-collapse'>
                <thead>
                    <tr className='border-b text-left text-muted-foreground'>
                        <th className='py-1 pr-4'>変数</th>
                        <th className='py-1 pr-4 text-right'>変更前</th>
                        <th className='py-1 pr-4 text-right'>変更後</th>
                        <th className='py-1 text-right'>差分</th>
                    </tr>
                </thead>
                <tbody>
                    {rows.map((r) => {
                        const sign = r.value_delta > 0 ? "+" : ""
                        return (
                            <tr key={r.name} className='border-b'>
                                <td className='py-1 pr-4'>{r.name}</td>
                                <td className='py-1 pr-4 text-right'>{fmt(r.value_before)}</td>
                                <td className='py-1 pr-4 text-right'>{fmt(r.value_after)}</td>
                                <td className={`py-1 text-right ${r.value_delta >= 0 ? "text-green-600" : "text-red-600"}`}>
                                    {sign}{fmt(r.value_delta)}
                                </td>
                            </tr>
                        )
                    })}
                </tbody>
            </table>
        </AnalysisBlock>
    )
}

// 内訳系列の色（出生率=青系, 死亡率=赤系 …）
const DECOMP_COLORS = ['#7c83e0', '#f0664f', '#22c55e', '#eab308', '#06b6d4', '#a855f7']

function DecompositionChart({
    region,
    target,
    decomp,
}: {
    region: string
    target: string
    decomp?: { labels: string[]; series: DecompSeries[] }
}) {
    if (!decomp || decomp.labels.length === 0) return null

    const seriesTotal = (row: Record<string, number | string>) =>
        decomp.series.reduce((acc, s) => acc + Number(row[s.name] || 0), 0)

    const data = decomp.labels
        .map((label, i) => {
            const row: Record<string, number | string> = { label }
            for (const s of decomp.series) row[s.name] = s.values[i] ?? 0
            return row
        })
        // 影響の大きい順（系列合計の絶対値）に並べる
        .sort((a, b) => Math.abs(seriesTotal(b)) - Math.abs(seriesTotal(a)))

    const height = Math.max(220, data.length * 38 + 70)
    const multi = decomp.series.length > 1

    return (
        <AnalysisBlock className='rounded border border-border p-4 bg-card space-y-1' id="simulation.decomposition" name={"要因分解"} conditions={{ ...(region ? { 地域: region } : {}), ...(target ? { 目的変数: target } : {}) }}>
            <h3 className='text-sm font-semibold'>{region}：{target}の要因分解</h3>
            <ResponsiveContainer width="100%" height={height}>
                <BarChart data={data} layout="vertical" stackOffset="sign" margin={{ top: 8, right: 24, left: 16, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" tick={{ fontSize: 12, fill: '#374151' }} />
                    <YAxis type="category" dataKey="label" width={190} interval={0} tick={<WrappedYTick maxPerLine={14} maxLines={2} fontSize={11} />} />
                    <ReferenceLine x={0} stroke="#64748b" />
                    <Tooltip formatter={(v) => Number(v).toFixed(3)} cursor={{ fill: 'rgba(0,0,0,0.04)' }} />
                    {multi && <Legend />}
                    {decomp.series.map((s, i) => (
                        <Bar key={s.name} dataKey={s.name} stackId="a" fill={DECOMP_COLORS[i % DECOMP_COLORS.length]} />
                    ))}
                </BarChart>
            </ResponsiveContainer>
            <p className="text-xs text-muted-foreground">
                {region}の{target}が県平均からどれだけ離れているかを、各変数の寄与に分解（寄与度×その市町村の標準化値）。
                バーが右＝平均より高める方向、左＝低める方向。
                {multi ? '色は内訳の指標を表し、符号を反映して積み上げています。' : ''}
            </p>
        </AnalysisBlock>
    )
}
