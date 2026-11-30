import { useState, useCallback, useMemo, useEffect } from 'react'
import { useAppStore } from '@/lib/store'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
    ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
    Tooltip as ReTooltip, ResponsiveContainer, Label, Cell,
} from 'recharts'
import DataStatusBar from '../components/DataStatusBar'
import api from '@/services/api'
import { fetchDataStatus, fetchSheetSummaries, resetToDefaultData } from '@/services/dataSource'

type CorrelationData = {
    columns: string[]
    matrix: (number | null)[][]
}

type TargetCorrelationData = {
    row_labels: string[]
    col_labels: string[]
    matrix: (number | null)[][]
}

type ScatterData = {
    col_x: string
    col_y: string
    data: { x: number; y: number; region: string; color: string }[]
}

type SelectedCell = {
    colX: string
    colY: string
    corr: number | null
    endpoint: 'scatter' | 'target-scatter'
}

function correlationColor(value: number | null): string {
    if (value === null) return 'hsl(0,0%,90%)'
    const v = Math.max(-1, Math.min(1, value))
    if (v >= 0) {
        const r = Math.round(255 * (1 - v))
        const g = Math.round(255 * (1 - v))
        return `rgb(${r},${g},255)`
    } else {
        const abs = -v
        const b = Math.round(255 * (1 - abs))
        const g = Math.round(255 * (1 - abs))
        return `rgb(255,${g},${b})`
    }
}

function computeTop5IndicesSquare(matrix: (number | null)[][]): Set<string> {
    const s = new Set<string>()
    matrix.forEach((row, i) => {
        row
            .map((val, j) => ({ j, abs: val !== null && i !== j ? Math.abs(val) : -1 }))
            .filter(x => x.abs >= 0)
            .sort((a, b) => b.abs - a.abs)
            .slice(0, 5)
            .forEach(({ j }) => s.add(`${i}-${j}`))
    })
    return s
}

function computeTop5IndicesRect(matrix: (number | null)[][]): Set<string> {
    const s = new Set<string>()
    matrix.forEach((row, i) => {
        row
            .map((val, j) => ({ j, abs: val !== null ? Math.abs(val) : -1 }))
            .filter(x => x.abs >= 0)
            .sort((a, b) => b.abs - a.abs)
            .slice(0, 5)
            .forEach(({ j }) => s.add(`${i}-${j}`))
    })
    return s
}


function ScatterPanel({ selected, onClose, defaultRegion }: { selected: SelectedCell; onClose: () => void; defaultRegion?: string }) {
    useEffect(() => {
        const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [onClose])

    const query = useQuery<ScatterData>({
        queryKey: ['scatter', selected.endpoint, selected.colX, selected.colY],
        queryFn: async () => {
            const res = await api.get(`/api/data/${selected.endpoint}`, {
                params: { col_x: selected.colX, col_y: selected.colY },
            })
            return res.data
        },
    })

    const corrLabel = selected.corr !== null ? `r = ${selected.corr.toFixed(3)}` : ''

    return (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/40"
            onClick={onClose}>
            <div className="bg-white rounded-lg shadow-xl p-6 w-[600px] max-w-[95vw]"
                onClick={e => e.stopPropagation()}>
                <div className="flex justify-between items-start mb-3">
                    <div>
                        <p className="text-sm font-semibold">{selected.colX}</p>
                        <p className="text-xs text-muted-foreground">× {selected.colY}</p>
                        {corrLabel && (
                            <p className="text-xs text-muted-foreground mt-0.5">{corrLabel}</p>
                        )}
                    </div>
                    <button
                        className="text-gray-400 hover:text-gray-700 text-xl leading-none"
                        onClick={onClose}
                    >✕</button>
                </div>


                {query.isLoading && <p className="text-sm text-muted-foreground">読み込み中...</p>}
                {query.isError && <p className="text-sm text-red-500">データの取得に失敗しました。</p>}
                {query.data && (
                    <ResponsiveContainer width="100%" height={380}>
                        <ScatterChart margin={{ top: 10, right: 20, bottom: 40, left: 20 }}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis type="number" dataKey="x" name={selected.colX} tick={{ fontSize: 10 }}>
                                <Label value={selected.colX} position="insideBottom" offset={-28} fontSize={10} />
                            </XAxis>
                            <YAxis type="number" dataKey="y" name={selected.colY} tick={{ fontSize: 10 }} width={55}>
                                <Label value={selected.colY} angle={-90} position="insideLeft" offset={10} fontSize={10} style={{ textAnchor: 'middle' }} />
                            </YAxis>
                            <ReTooltip
                                cursor={{ strokeDasharray: '3 3' }}
                                content={({ payload }) => {
                                    if (!payload?.length) return null
                                    const d = payload[0].payload
                                    return (
                                        <div className="bg-white border border-gray-200 rounded px-2 py-1 text-xs shadow">
                                            <p className="font-semibold">{d.region}</p>
                                            <p>{selected.colX}: {d.x}</p>
                                            <p>{selected.colY}: {d.y}</p>
                                        </div>
                                    )
                                }}
                            />
                            {/* ISO方位角カラーで各点を個別描画 */}
                            {query.data.data.map((point, idx) => {
                                const isDefault = defaultRegion && point.region === defaultRegion
                                return (
                                    <Scatter
                                        key={idx}
                                        data={[point]}
                                        fill={isDefault ? '#e36209' : point.color}
                                        fillOpacity={isDefault ? 1 : 0.55}
                                        isAnimationActive={false}
                                    >
                                        {isDefault && (
                                            <Cell fill='#e36209' stroke='#111827' strokeWidth={2} />
                                        )}
                                    </Scatter>
                                )
                            })}
                        </ScatterChart>
                    </ResponsiveContainer>
                )}
            </div>
        </div>
    )
}

type HeatmapTableProps = {
    rowLabels: string[]
    colLabels: string[]
    matrix: (number | null)[][]
    top5Set: Set<string>
    isDiagExcluded: boolean
    showColHeader?: boolean
    onCellClick: (rowLabel: string, colLabel: string, val: number | null) => void
}

function HeatmapTable({ rowLabels, colLabels, matrix, top5Set, isDiagExcluded, showColHeader = true, onCellClick }: HeatmapTableProps) {
    const [tooltip, setTooltip] = useState<{ text: string; x: number; y: number } | null>(null)

    return (
        <>
            <div className="rounded border border-border relative">
                {showColHeader && (
                    <table className="border-collapse w-full">
                        <thead>
                            <tr>
                                <td style={{ minWidth: '100px' }} />
                                {colLabels.map(col => (
                                    <th key={col}
                                        className="bg-muted border border-border font-medium text-center whitespace-nowrap"
                                        style={{ fontSize: '9px', padding: '1px 3px', width: '34px', minWidth: '34px' }}
                                        title={col}
                                    >{col}</th>
                                ))}
                            </tr>
                        </thead>
                    </table>
                )}
                <table className="border-collapse w-full">
                    <tbody>
                        {rowLabels.map((rowLabel, i) => (
                            <tr key={rowLabel}>
                                <td
                                    className="bg-muted border border-border font-medium whitespace-nowrap overflow-hidden text-ellipsis"
                                    title={rowLabel}
                                    style={{ fontSize: '9px', padding: '1px 3px', maxWidth: '100px' }}
                                >
                                    {rowLabel}
                                </td>
                                {matrix[i].map((val, j) => {
                                    const isTop5 = top5Set.has(`${i}-${j}`)
                                    const isDiag = isDiagExcluded && i === j
                                    const colLabel = colLabels[j]
                                    return (
                                        <td
                                            key={j}
                                            className="border border-border text-center"
                                            style={{
                                                backgroundColor: correlationColor(val),
                                                color: val !== null && Math.abs(val) > 0.5 ? 'white' : 'black',
                                                width: '34px',
                                                minWidth: '34px',
                                                fontSize: '9px',
                                                padding: '1px 0',
                                                outline: isTop5 ? '2px solid red' : undefined,
                                                outlineOffset: isTop5 ? '-2px' : undefined,
                                                cursor: isDiag ? 'default' : 'pointer',
                                            }}
                                            onMouseEnter={e => {
                                                const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
                                                setTooltip({
                                                    text: `【行】${rowLabel}\n【列】${colLabel}`,
                                                    x: r.left,
                                                    y: r.top - 50,
                                                })
                                            }}
                                            onMouseLeave={() => setTooltip(null)}
                                            onClick={() => {
                                                if (!isDiag) {
                                                    setTooltip(null)
                                                    onCellClick(rowLabel, colLabel, val)
                                                }
                                            }}
                                        >
                                            {val !== null ? val.toFixed(2) : '-'}
                                        </td>
                                    )
                                })}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            {tooltip && (
                <div
                    className="fixed z-50 pointer-events-none px-2 py-1 rounded bg-gray-800 text-white text-xs whitespace-pre shadow-lg"
                    style={{ left: tooltip.x, top: tooltip.y }}
                >
                    {tooltip.text}
                </div>
            )}
        </>
    )
}

export default function Home() {
    const uploadKey = useAppStore(s => s.uploadKey)
    const setUploadKey = useAppStore(s => s.setUploadKey)
    const defaultRegion = useAppStore(s => s.defaultRegion)
    const setDefaultRegion = useAppStore(s => s.setDefaultRegion)
    const [selectedCell, setSelectedCell] = useState<SelectedCell | null>(null)
    const queryClient = useQueryClient()

    const dataStatusQuery = useQuery({
        queryKey: ['data-status', uploadKey],
        queryFn: fetchDataStatus,
    })

    const sheetSummariesQuery = useQuery({
        queryKey: ['data-sheets', uploadKey],
        queryFn: fetchSheetSummaries,
    })

    // Bumping uploadKey also resets the chatbot, which must not keep answers about the replaced data.
    const handleDataReplaced = useCallback(() => {
        setUploadKey(k => k + 1)
        queryClient.removeQueries({ queryKey: ['scatter'] })
    }, [queryClient, setUploadKey])

    const resetMutation = useMutation({
        mutationFn: resetToDefaultData,
        onSuccess: handleDataReplaced,
    })

    const regionsQuery = useQuery<{ regions: string[] }>({
        queryKey: ['overview-options', uploadKey],
        queryFn: async () => (await api.get('/api/overview/options')).data,
        retry: false,
    })

    const corrQuery = useQuery<CorrelationData>({
        queryKey: ['correlation', uploadKey],
        queryFn: async () => (await api.get('/api/data/correlation')).data,
        retry: false,
    })

    const targetCorrQuery = useQuery<TargetCorrelationData>({
        queryKey: ['target-correlation', uploadKey],
        queryFn: async () => (await api.get('/api/data/target-correlation')).data,
        retry: false,
    })

    const top5ExplSet = useMemo(() => {
        if (!corrQuery.data) return new Set<string>()
        return computeTop5IndicesSquare(corrQuery.data.matrix)
    }, [corrQuery.data])

    // 目的変数との相関行列は転置して表示（行: 目的変数, 列: 説明変数）
    const transposedTarget = useMemo(() => {
        const d = targetCorrQuery.data
        if (!d) return null
        const transposed = d.col_labels.map((_, ci) =>
            d.row_labels.map((_, ri) => d.matrix[ri][ci])
        )
        return { rowLabels: d.col_labels, colLabels: d.row_labels, matrix: transposed }
    }, [targetCorrQuery.data])

    const top5TargetSet = useMemo(() => {
        if (!transposedTarget) return new Set<string>()
        return computeTop5IndicesRect(transposedTarget.matrix)
    }, [transposedTarget])

    return (
        <div className="w-full px-2">
            <DataStatusBar
                status={dataStatusQuery.data}
                sheets={sheetSummariesQuery.data}
                onUploaded={handleDataReplaced}
                onResetDefault={() => resetMutation.mutate()}
                isResetting={resetMutation.isPending}
            />
            {dataStatusQuery.isError && (
                <p className="mb-6 text-sm text-red-500">適用中のデータの取得に失敗しました。</p>
            )}
            {sheetSummariesQuery.isError && (
                <p className="mb-6 text-sm text-red-500">シート構成の取得に失敗しました。</p>
            )}
            {resetMutation.isError && (
                <p className="mb-6 text-sm text-red-500">デフォルトデータに戻せませんでした。</p>
            )}

            {regionsQuery.data?.regions && regionsQuery.data.regions.length > 0 && (
                <div className="mt-4 flex items-center gap-3">
                    <label className="text-sm font-medium">分析する地域を選択してください</label>
                    <select
                        className="rounded border border-border px-3 py-1.5 text-sm min-w-[200px]"
                        value={defaultRegion}
                        onChange={e => setDefaultRegion(e.target.value)}
                    >
                        <option value="">（選択なし）</option>
                        {regionsQuery.data.regions.map(r => (
                            <option key={r} value={r}>{r}</option>
                        ))}
                    </select>
                    {defaultRegion && (
                        <span className="text-xs text-muted-foreground">この地域がアプリ全体のデフォルトになります</span>
                    )}
                </div>
            )}

            {corrQuery.isError && (
                <p className="mt-4 text-sm text-red-500">相関行列の取得に失敗しました。</p>
            )}

            {corrQuery.data && (
                <div className="mt-8">
                    <h2 className="text-lg font-semibold mb-3">説明変数の相関行列</h2>
                    <HeatmapTable
                        rowLabels={corrQuery.data.columns}
                        colLabels={corrQuery.data.columns}
                        matrix={corrQuery.data.matrix}
                        top5Set={top5ExplSet}
                        isDiagExcluded={true}
                        showColHeader={false}
                        onCellClick={(rowLabel, colLabel, val) =>
                            setSelectedCell({ colX: colLabel, colY: rowLabel, corr: val, endpoint: 'scatter' })
                        }
                    />
                    <p className="mt-2 text-xs text-muted-foreground">
                        青: 正の相関 / 赤: 負の相関 / 色が濃いほど相関が強い / 赤枠: 各行の相関係数絶対値TOP5 / セルクリックで散布図を表示
                    </p>
                </div>
            )}

            {targetCorrQuery.isError && (
                <p className="mt-4 text-sm text-red-500">
                    目的変数との相関行列の取得に失敗しました。
                    {(targetCorrQuery.error as { response?: { data?: { detail?: string } } })?.response?.data?.detail && (
                        <span className="block text-xs mt-1">{(targetCorrQuery.error as { response?: { data?: { detail?: string } } }).response!.data!.detail}</span>
                    )}
                </p>
            )}

            {transposedTarget && (
                <div className="mt-8">
                    <h2 className="text-lg font-semibold mb-3">目的変数との相関行列</h2>
                    <HeatmapTable
                        rowLabels={transposedTarget.rowLabels}
                        colLabels={transposedTarget.colLabels}
                        matrix={transposedTarget.matrix}
                        top5Set={top5TargetSet}
                        isDiagExcluded={false}
                        showColHeader={false}
                        onCellClick={(targetVar, explVar, val) =>
                            setSelectedCell({ colX: explVar, colY: targetVar, corr: val, endpoint: 'target-scatter' })
                        }
                    />
                    <p className="mt-2 text-xs text-muted-foreground">
                        行: 目的変数（率） / 列: 説明変数 / 赤枠: 各行の相関係数絶対値TOP5 / セルクリックで散布図を表示
                    </p>
                </div>
            )}

            {selectedCell && (
                <ScatterPanel
                    selected={selectedCell}
                    onClose={() => setSelectedCell(null)}
                    defaultRegion={defaultRegion}
                />
            )}
        </div>
    )
}
