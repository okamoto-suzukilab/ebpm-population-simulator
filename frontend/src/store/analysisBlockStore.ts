import { create } from 'zustand'
import type { AnalysisBlockConditions, RegisteredAnalysisBlock } from '@/lib/candidateBlocks'

export type AnalysisBlockDescription = {
    name: string
    conditions: AnalysisBlockConditions
    isOpen: boolean
    isModal: boolean
}
type AnalysisBlockState = {
    blocksById: Record<string, RegisteredAnalysisBlock>
    lastOperatedBlockId: string | null
    registerAnalysisBlock: (id: string, description: AnalysisBlockDescription) => void
    unregisterAnalysisBlock: (id: string) => void
    describeAnalysisBlock: (id: string, description: AnalysisBlockDescription) => void
    recordVisibleHeight: (id: string, height: number) => void
    markAnalysisBlockOperated: (id: string) => void
}
let nextRegistrationOrder = 0
export const useAnalysisBlockStore = create<AnalysisBlockState>((set) => ({
    blocksById: {},
    lastOperatedBlockId: null,
    registerAnalysisBlock: (id, description) => set(state => ({
        blocksById: { ...state.blocksById, [id]: { id, ...description, visibleHeight: 0, registrationOrder: nextRegistrationOrder++ } },
    })),
    unregisterAnalysisBlock: id => set(state => {
        const blocksById = { ...state.blocksById }
        delete blocksById[id]
        return { blocksById, lastOperatedBlockId: state.lastOperatedBlockId === id ? null : state.lastOperatedBlockId }
    }),
    describeAnalysisBlock: (id, description) => set(state => {
        const block = state.blocksById[id]
        return block ? { blocksById: { ...state.blocksById, [id]: { ...block, ...description } } } : state
    }),
    recordVisibleHeight: (id, visibleHeight) => set(state => {
        const block = state.blocksById[id]
        return block && block.visibleHeight !== visibleHeight
            ? { blocksById: { ...state.blocksById, [id]: { ...block, visibleHeight } } } : state
    }),
    markAnalysisBlockOperated: id => set(state => state.blocksById[id] ? { lastOperatedBlockId: id } : state),
}))
