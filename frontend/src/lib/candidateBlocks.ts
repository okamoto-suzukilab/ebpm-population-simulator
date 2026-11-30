export type AnalysisBlockConditions = Record<string, string>

export type CandidateBlockReason = 'operated' | 'visible'

export type CandidateBlock = {
    id: string
    name: string
    conditions: AnalysisBlockConditions
    reason: CandidateBlockReason
}

export type RegisteredAnalysisBlock = {
    id: string
    name: string
    conditions: AnalysisBlockConditions
    isOpen: boolean
    isModal: boolean
    visibleHeight: number
    registrationOrder: number
}

export const MAX_CANDIDATE_BLOCKS = 3

export const EXCLUDED_AREA_ATTRIBUTE = 'data-analysis-block-excluded'

export type VerticalBounds = { top: number; bottom: number }

export function calculateVisibleHeight(
    boundsList: readonly VerticalBounds[],
    viewportHeight: number,
): number {
    const visibleIntervals = boundsList
        .map((bounds) => ({ top: Math.max(bounds.top, 0), bottom: Math.min(bounds.bottom, viewportHeight) }))
        .filter((interval) => interval.bottom > interval.top)
        .sort((left, right) => left.top - right.top)
    let visibleHeight = 0
    let coveredBottom = Number.NEGATIVE_INFINITY
    for (const interval of visibleIntervals) {
        const top = Math.max(interval.top, coveredBottom)
        if (interval.bottom > top) visibleHeight += interval.bottom - top
        coveredBottom = Math.max(coveredBottom, interval.bottom)
    }
    return visibleHeight
}

export function rankCandidateBlocks(
    blocks: readonly RegisteredAnalysisBlock[],
    lastOperatedBlockId: string | null,
): CandidateBlock[] {
    const openBlocks = blocks.filter((block) => block.isOpen)
    const latestModal = openBlocks
        .filter((block) => block.isModal)
        .sort((left, right) => right.registrationOrder - left.registrationOrder)[0]
    if (latestModal) return [toCandidateBlock(latestModal, 'visible')]

    const visibleBlocks = openBlocks
        .filter((block) => block.visibleHeight > 0)
        .sort((left, right) =>
            right.visibleHeight - left.visibleHeight || left.registrationOrder - right.registrationOrder)
    const operatedBlock = visibleBlocks.find((block) => block.id === lastOperatedBlockId)
    const rankedBlocks = operatedBlock
        ? [operatedBlock, ...visibleBlocks.filter((block) => block !== operatedBlock)]
        : visibleBlocks
    return rankedBlocks
        .slice(0, MAX_CANDIDATE_BLOCKS)
        .map((block) => toCandidateBlock(block, block === operatedBlock ? 'operated' : 'visible'))
}
function toCandidateBlock(block: RegisteredAnalysisBlock, reason: CandidateBlockReason): CandidateBlock {
    return { id: block.id, name: block.name, conditions: { ...block.conditions }, reason }
}

export const TIE_HEIGHT_RATIO = 0.9

export function findTiedCandidatePair(blocks: readonly RegisteredAnalysisBlock[], lastOperatedBlockId: string | null): [CandidateBlock, CandidateBlock] | null {
    if (blocks.some(block => block.isOpen && block.isModal)) return null
    const candidates = rankCandidateBlocks(blocks, lastOperatedBlockId)
    const [first, second] = candidates
    if (!first || !second || first.reason !== 'visible') return null
    const firstBlock = blocks.find(block => block.id === first.id)
    const secondBlock = blocks.find(block => block.id === second.id)
    return firstBlock && secondBlock && secondBlock.visibleHeight >= firstBlock.visibleHeight * TIE_HEIGHT_RATIO ? [first, second] : null
}

export function promoteCandidateBlock(candidates: readonly CandidateBlock[], blockId: string): CandidateBlock[] {
    const selected = candidates.find(block => block.id === blockId)
    return selected ? [selected, ...candidates.filter(block => block.id !== blockId)] : [...candidates]
}
