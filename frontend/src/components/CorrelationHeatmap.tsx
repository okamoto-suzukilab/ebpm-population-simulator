import { useEffect, useState } from "react"
import api from "@/services/api"

type CorrelationResult = {
    columns: string[]
    matrix: (number | null)[][]
}

function correlationColor(r: number | null): string {
    if (r === null) return '#f5f5f5' // NAは薄いグレー
    const intensity = Math.abs(r)
    if (r >= 0) {
        const g = Math.round(255 - (255 - 98) * intensity)
        const b = Math.round(255 - (255 - 9) * intensity)
        return `rgb(255, ${g}, ${b})` // 正の相関は赤系
    } else {
        const rr = Math.round(255 - 255 * intensity)
        const gg = Math.round(255 - 100 * intensity)
        return `rgb(${rr}, ${gg}, 255)` // 負の相関は青系
    }
}

export default function CorrelationHeatmap() {
    const [data, setData] = useState<CorrelationResult | null>(null)
    const [error, setError] = useState<string | null>(null)
    const [loading, setLoading] = useState(false)
    const [showNumbers, setShowNumbers] = useState(true)

    useEffect(() => {
        let cancelled = false
        api.get('/api/data/correlation')
            .then(res => { if (!cancelled) setData(res.data) })
            .catch(err => { if (!cancelled) setError(err.response?.data?.detail || '相関行列の取得に失敗しました') })
            .finally(() => { if (!cancelled) setLoading(false) })
        return () => { cancelled = true }
    }, [])

    if (loading) return <p className="text-muted-foreground">相関を計算中...</p>
    if (error) return <p className="text-red-500">{error}</p>
    if (!data || data.columns.length === 0) return null

    const { columns, matrix } = data

    // セルサイズは「数値表示ON/OFF」と変数数 N から決める。
    // 数値ONなら文字が入る幅を確保し、OFFなら色だけで小さく詰める。
    const n = columns.length
    const cellSize = showNumbers ? (n > 16 ? 34 : 44) : (n > 20 ? 18 : 28)
    const headerHeight = n > 20 ? 90 : 120
    const numberFontSize = n > 16 ? 9 : 10

  return (
    <div className="mt-6">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-lg font-semibold">説明変数の相関ヒートマップ</h2>
        <label className="flex items-center gap-1 text-sm">
          <input
            type="checkbox"
            checked={showNumbers}
            onChange={(e) => setShowNumbers(e.target.checked)}
          />
          数値を表示
        </label>
      </div>
      <p className="text-xs text-muted-foreground mb-2">
        赤＝正の相関 / 青＝負の相関。濃いほど相関が強い。各セルにカーソルを合わせると数値が出ます。
      </p>
      <div className="overflow-auto">
        <table className="border-collapse text-xs">
          <thead>
            <tr>
              <th className="p-1 sticky left-0 bg-background"></th>
              {columns.map(col => (
                <th key={col} className="p-1 font-medium align-bottom"
                    style={{ height: headerHeight, writingMode: 'vertical-rl' }}>
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={columns[i]}>
                <th className="p-1 text-right font-medium whitespace-nowrap sticky left-0 bg-background">
                  {columns[i]}
                </th>
                {row.map((value, j) => (
                  <td key={j}
                      className="text-center"
                      style={{
                        backgroundColor: correlationColor(value),
                        width: cellSize,
                        minWidth: cellSize,
                        height: cellSize,
                        fontSize: showNumbers ? numberFontSize : 0,
                      }}
                      title={`${columns[i]} × ${columns[j]}: ${value ?? '-'}`}>
                    {showNumbers ? (value === null ? '-' : value.toFixed(2)) : ''}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}