import { useEffect, useRef, type MouseEventHandler, type ReactNode, type SyntheticEvent } from 'react'
import { EXCLUDED_AREA_ATTRIBUTE, type AnalysisBlockConditions } from '@/lib/candidateBlocks'
import { observeAnalysisBlockElement, requestAnalysisBlockMeasurement } from '@/lib/analysisBlockMeasurement'
import { useAnalysisBlockStore } from '@/store/analysisBlockStore'

type AnalysisBlockProps = {
    id: string
    name: string
    conditions?: AnalysisBlockConditions
    isOpen?: boolean
    isModal?: boolean
    className?: string
    onClick?: MouseEventHandler<HTMLDivElement>
    children: ReactNode
}
export default function AnalysisBlock({ id, name, conditions, isOpen = true, isModal = false, className, onClick, children }: AnalysisBlockProps) {
    const elementRef = useRef<HTMLDivElement>(null)
    const conditionsKey = JSON.stringify(conditions ?? {})
    useEffect(() => {
        const store = useAnalysisBlockStore.getState()
        store.registerAnalysisBlock(id, { name: '', conditions: {}, isOpen: false, isModal: false })
        const element = elementRef.current
        const stopObserving = element ? observeAnalysisBlockElement(id, element) : undefined
        return () => {
            stopObserving?.()
            store.unregisterAnalysisBlock(id)
        }
    }, [id])
    useEffect(() => {
        useAnalysisBlockStore.getState().describeAnalysisBlock(id, { name, conditions: JSON.parse(conditionsKey) as AnalysisBlockConditions, isOpen, isModal })
        requestAnalysisBlockMeasurement()
    }, [id, name, conditionsKey, isOpen, isModal])
    function markOperated(event: SyntheticEvent) {
        const excluded = event.target instanceof Element ? event.target.closest(`[${EXCLUDED_AREA_ATTRIBUTE}]`) : null
        if (excluded && elementRef.current?.contains(excluded)) return
        useAnalysisBlockStore.getState().markAnalysisBlockOperated(id)
    }
    return <div ref={elementRef} className={className} onClick={onClick} onClickCapture={markOperated} onChangeCapture={markOperated}>{children}</div>
}
