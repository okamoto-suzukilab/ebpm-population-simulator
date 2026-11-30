import { useState } from 'react'
import { ChevronDown, ChevronUp, Database, RotateCcw } from 'lucide-react'
import FileUpload from './FileUpload'
import type { DataStatus, SheetSummary } from '@/services/dataSource'

type DataStatusBarProps = {
    status: DataStatus | undefined
    sheets: SheetSummary[] | undefined
    onUploaded: () => void
    onResetDefault: () => void
    isResetting?: boolean
}

export default function DataStatusBar({
    status,
    sheets,
    onUploaded,
    onResetDefault,
    isResetting = false,
}: DataStatusBarProps) {
    const [isAccordionOpen, setIsAccordionOpen] = useState(false)
    const [isSheetListOpen, setIsSheetListOpen] = useState(false)
    // The status API reports an empty filename only when neither default nor uploaded data is available.
    const hasNoData = status !== undefined && !status.is_default && status.filename === ''
    const isCustom = status !== undefined && !status.is_default && !hasNoData

    const handleUploaded = () => {
        setIsAccordionOpen(false)
        onUploaded()
    }

    return (
        <div className="w-full mb-6 rounded-lg border border-border bg-card shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                <div className="flex flex-wrap items-center gap-3">
                    <Database className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                    <span className="text-xs font-semibold text-muted-foreground">データソース</span>
                    {status?.is_default && (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
                            適用中: デフォルトデータ（茨城県{status.rows}市町村 / {status.sheet_names.length}シート）
                        </span>
                    )}
                    {isCustom && (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-500/20 bg-blue-500/10 px-2.5 py-0.5 text-xs font-medium text-blue-700">
                            <span className="h-1.5 w-1.5 rounded-full bg-blue-500" aria-hidden="true" />
                            適用中: カスタムデータ（{status.filename} / {status.rows}行）
                        </span>
                    )}
                    {hasNoData && (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-border bg-muted px-2.5 py-0.5 text-xs font-medium text-muted-foreground">
                            データ未読込: 「別のデータを読み込む」からファイルをアップロードしてください
                        </span>
                    )}
                </div>

                <div className="flex items-center gap-2">
                    {isCustom && (
                        <button
                            type="button"
                            onClick={onResetDefault}
                            disabled={isResetting}
                            className="inline-flex items-center gap-1 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs font-medium hover:bg-muted disabled:opacity-50"
                        >
                            <RotateCcw className="h-3 w-3" aria-hidden="true" />
                            {isResetting ? '戻しています...' : 'デフォルトに戻す'}
                        </button>
                    )}
                    {sheets && sheets.length > 0 && (
                        <button
                            type="button"
                            onClick={() => setIsSheetListOpen(open => !open)}
                            aria-expanded={isSheetListOpen}
                            aria-controls="data-sheet-list"
                            className="inline-flex items-center gap-1 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs font-medium hover:bg-muted"
                        >
                            シートの中身を見る
                            {isSheetListOpen
                                ? <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                                : <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />}
                        </button>
                    )}
                    <button
                        type="button"
                        onClick={() => setIsAccordionOpen(open => !open)}
                        aria-expanded={isAccordionOpen}
                        aria-controls="data-upload-panel"
                        className="inline-flex items-center gap-1 rounded-md bg-[#e36209] px-3 py-1.5 text-xs font-medium text-white hover:opacity-90"
                    >
                        別のデータを読み込む
                        {isAccordionOpen
                            ? <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                            : <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />}
                    </button>
                </div>
            </div>

            {isSheetListOpen && sheets && sheets.length > 0 && (
                <div id="data-sheet-list" className="border-t border-border px-4 py-3">
                    <SheetSummaryList sheets={sheets} />
                </div>
            )}

            {isAccordionOpen && (
                <div id="data-upload-panel" className="border-t border-border bg-muted/20 px-4 py-4">
                    <p className="mb-3 text-xs text-muted-foreground">
                        Excelファイル（.xlsx / .xls）またはCSVファイルをアップロードすると、現在の分析データが置き換わります。
                    </p>
                    <FileUpload onUploaded={handleUploaded} />
                </div>
            )}
        </div>
    )
}

function SheetSummaryList({ sheets }: { sheets: SheetSummary[] }) {
    return (
        <ul className="space-y-1">
            {sheets.map(sheet => (
                <li key={sheet.name}>
                    <details className="rounded-md">
                        <summary className="cursor-pointer select-none rounded-md px-2 py-1 text-sm hover:bg-muted">
                            <span className="font-medium">{sheet.name}</span>
                            <span className="ml-1 text-xs text-muted-foreground">
                                （{sheet.rows}行・{sheet.columns.length}列）
                            </span>
                        </summary>
                        <ul className="mt-1 mb-2 flex flex-wrap gap-1.5 px-2" aria-label={`${sheet.name}の列名`}>
                            {sheet.columns.map(column => (
                                <li
                                    key={column}
                                    className="rounded border border-border bg-muted/40 px-2 py-0.5 text-xs"
                                >
                                    {column}
                                </li>
                            ))}
                        </ul>
                    </details>
                </li>
            ))}
        </ul>
    )
}
