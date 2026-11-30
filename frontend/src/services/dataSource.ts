import api from '@/services/api'

export type DataStatus = {
    is_default: boolean
    filename: string
    sheet_names: string[]
    rows: number
}

export type SheetSummary = {
    name: string
    rows: number
    columns: string[]
}

export async function fetchSheetSummaries(): Promise<SheetSummary[]> {
    return (await api.get<{ sheets: SheetSummary[] }>('/api/data/sheets')).data.sheets
}

export async function fetchDataStatus(): Promise<DataStatus> {
    return (await api.get<DataStatus>('/api/data/status')).data
}

export async function resetToDefaultData(): Promise<void> {
    await api.post('/api/data/reset-default')
}
