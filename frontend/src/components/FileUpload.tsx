import { describeApiError } from '@/services/api'
import {useRef, useState} from 'react'
import api from '@/services/api'

type UploadResult = {
    rows: number
    columns: string[]
}

type FileUploadProps = {
    onUploaded?: () => void
}

export default function FileUpload({ onUploaded }: FileUploadProps) {
    const inputRef = useRef<HTMLInputElement>(null)
    const [fileName, setFileName] = useState<string | null>(null)
    const [result, setResult] = useState<UploadResult | null>(null)
    const [error, setError] = useState<string | null>(null)
    const [loading, setLoading] = useState(false)

    const handleChange = async(e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0]
        if (!file) return

        setFileName(file.name)
        setError(null)
        setLoading(true)

        const formData = new FormData()
        formData.append('file', file)

        try {
            const res = await api.post('/api/upload', formData)
            setResult(res.data)
            onUploaded?.()
        } catch (err: unknown) {
            setError(describeApiError(err) || 'ファイルのアップロードに失敗しました')
        } finally {
            setLoading(false)
        }
    }

    const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
        e.preventDefault()
        const file = e.dataTransfer.files?.[0]
        if (!file) return

        setFileName(file.name)
        setError(null)
        setLoading(true)

        const formData = new FormData()
        formData.append('file', file)

        try {
            const res = await api.post('/api/upload', formData)
            setResult(res.data)
            onUploaded?.()
        } catch (err: unknown) {
            setError(describeApiError(err) || 'ファイルのアップロードに失敗しました')
        } finally {
            setLoading(false)
        }
    }
        
        

    return (
        <div className = "border-2 border-dashed border-border rounded-lg p-8 text-center"
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
        >
            <p className = "text-muted-foreground mb-3">ここにファイルをドラッグ＆ドロップするか、クリックして選択してください</p>
            <button
                className = "px-4 py-2 bg-[#e36209] text-white rounded-md text-sm hover:opacity-90 "
                onClick={() => inputRef.current?.click()}
                disabled={loading}
            >
                {loading ? 'アップロード中...' : 'ファイル選択'}
            </button>
            <input
                type="file"
                ref={inputRef}
                accept=".csv,.xlsx,.xls"
                className="hidden"
                onChange={handleChange}
            />
            {fileName && (
             <p className="mt-3 text-sm text-foreground">選択されたファイル: {fileName}</p>
             )}
            {error && <p className="mt-3 text-sm text-red-500">{error}</p>}
            {result && (
                <div className="mt-4 text-left bg-muted rounded-md p-4 text-sm">
                    <p><span className="font-medium">行数:</span> {result.rows}</p>
                    <p><span className="font-medium">カラム:</span> {result.columns.join(', ')}</p>
                </div>
            )}
        </div>
    )
}
