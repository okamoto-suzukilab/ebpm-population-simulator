import { calculateVisibleHeight, EXCLUDED_AREA_ATTRIBUTE, type VerticalBounds } from '@/lib/candidateBlocks'
import { useAnalysisBlockStore } from '@/store/analysisBlockStore'

const observedElementsById = new Map<string, Element>()
let resizeObserver: ResizeObserver | null = null
let pendingFrame: number | null = null

function collectMeasuredBounds(element: Element): VerticalBounds[] {
    if (!element.querySelector(`[${EXCLUDED_AREA_ATTRIBUTE}]`)) return [element.getBoundingClientRect()]
    return Array.from(element.children).flatMap(child =>
        child.hasAttribute(EXCLUDED_AREA_ATTRIBUTE) ? [] : collectMeasuredBounds(child))
}
export function requestAnalysisBlockMeasurement(): void {
    if (pendingFrame !== null) return
    pendingFrame = window.requestAnimationFrame(() => {
        pendingFrame = null
        for (const [id, element] of observedElementsById) {
            useAnalysisBlockStore.getState().recordVisibleHeight(id, calculateVisibleHeight(collectMeasuredBounds(element), window.innerHeight))
        }
    })
}
export function observeAnalysisBlockElement(id: string, element: Element): () => void {
    observedElementsById.set(id, element)
    if (!resizeObserver) {
        resizeObserver = new ResizeObserver(requestAnalysisBlockMeasurement)
        resizeObserver.observe(document.body)
        window.addEventListener('scroll', requestAnalysisBlockMeasurement, { passive: true })
        window.addEventListener('resize', requestAnalysisBlockMeasurement)
    }
    resizeObserver.observe(element)
    requestAnalysisBlockMeasurement()
    return () => {
        resizeObserver?.unobserve(element)
        observedElementsById.delete(id)
        if (observedElementsById.size) requestAnalysisBlockMeasurement()
        else {
            resizeObserver?.disconnect()
            resizeObserver = null
            window.removeEventListener('scroll', requestAnalysisBlockMeasurement)
            window.removeEventListener('resize', requestAnalysisBlockMeasurement)
            if (pendingFrame !== null) window.cancelAnimationFrame(pendingFrame)
            pendingFrame = null
        }
    }
}
