import axios from 'axios'

const api = axios.create({
    baseURL: import.meta.env.DEV ? 'http://localhost:8000' : '',
    withCredentials: true,
})

export default api

export function describeApiError(error: unknown): string | undefined {
    if (!axios.isAxiosError<{ detail?: unknown }>(error)) return undefined
    const detail = error.response?.data?.detail
    return typeof detail === 'string' ? detail : undefined
}

export function isMissingApiResource(error: unknown): boolean {
    return axios.isAxiosError(error) && error.response?.status === 404
}
