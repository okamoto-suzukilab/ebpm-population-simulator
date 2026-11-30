import type { ImpactResult, SimResult } from '@/services/analysisTypes'
import { create } from 'zustand'

type AppState = {
    chatUiContext: { screen?: string; region?: string; compare_region?: string; target?: string }
    setChatUiContext: (value: { screen?: string; region?: string; compare_region?: string; target?: string }) => void
    // LLM model
    llmModel: string
    setLlmModel: (v: string) => void
    // Global default region
    defaultRegion: string
    setDefaultRegion: (v: string) => void
    // File upload
    uploadKey: number
    setUploadKey: (v: number | ((prev: number) => number)) => void

    // PCA page
    pcaNComponents: number
    pcaLoadingThreshold: number
    pcaShowVarianceTable: boolean
    pcaShowLabelSection: boolean
    pcaShowDeviationSection: boolean
    pcaSelectedRegion: string
    // Overview page
    overviewSelectedRegion: string
    overviewCompareRegion: string
    overviewSelectedMetrics: string[]
    // Impact page
    impactShowPCCoefficients: boolean
    impactResult: ImpactResult | null
    setImpactResult: (v: ImpactResult) => void
    // TwoDMap explanation
    twodmapExplanation: string
    twodmapExplanationRegion: string
    setTwodmapExplanation: (text: string, region: string) => void
    // Overview explanation
    overviewExplanation: string
    overviewExplanationRegion: string
    setOverviewExplanation: (text: string, region: string) => void
    // Summary explanation
    summaryExplanation: string
    summaryExplanationRegion: string
    setSummaryExplanation: (text: string, region: string) => void
    // Contribution explanation
    contributionExplanationA: string
    setContributionExplanationA: (text: string) => void
    // Gap explanation
    gapExplanation: string
    gapExplanationRegion: string
    setGapExplanation: (text: string, region: string) => void
    // Feature z-scores from 現状把握
    overviewZScores: { name: string; zScore: number; variableType: string }[]
    setOverviewZScores: (v: { name: string; zScore: number; variableType: string }[]) => void
    // Simulation results
    pcSimResult: SimResult | null
    pcSimKey: string
    setPcSimResult: (v: SimResult, key: string) => void
    varSimResult: SimResult | null
    varSimKey: string
    setVarSimResult: (v: SimResult, key: string) => void

    setPcaNComponents: (v: number) => void
    setPcaLoadingThreshold: (v: number) => void
    setPcaShowVarianceTable: (v: boolean) => void
    setPcaShowLabelSection: (v: boolean) => void
    setPcaShowDeviationSection: (v: boolean) => void
    setPcaSelectedRegion: (v: string) => void
    setOverviewSelectedRegion: (v: string) => void
    setOverviewCompareRegion: (v: string) => void
    setOverviewSelectedMetrics: (v: string[]) => void
    setImpactShowPCCoefficients: (v: boolean) => void
}

export const useAppStore = create<AppState>((set) => ({
    chatUiContext: {},
    setChatUiContext: (value) => set({ chatUiContext: value }),
    llmModel: localStorage.getItem('llmModel') ?? 'gpt-4o-mini',
    setLlmModel: (v) => { localStorage.setItem('llmModel', v); set({ llmModel: v }) },
    defaultRegion: localStorage.getItem('defaultRegion') ?? '',
    setDefaultRegion: (v) => { localStorage.setItem('defaultRegion', v); set({ defaultRegion: v }) },
    uploadKey: 0,
    setUploadKey: (v) => set((s) => ({ uploadKey: typeof v === 'function' ? v(s.uploadKey) : v })),

    pcaNComponents: 3,
    pcaLoadingThreshold: 0.1,
    pcaShowVarianceTable: false,
    pcaShowLabelSection: false,
    pcaShowDeviationSection: false,
    pcaSelectedRegion: '',
    overviewSelectedRegion: localStorage.getItem('defaultRegion') ?? '',
    overviewCompareRegion: '',
    overviewSelectedMetrics: [],
    impactShowPCCoefficients: false,
    impactResult: null,
    setImpactResult: (v) => set({ impactResult: v }),
    twodmapExplanation: '',
    twodmapExplanationRegion: '',
    setTwodmapExplanation: (text, region) => set({ twodmapExplanation: text, twodmapExplanationRegion: region }),
    overviewExplanation: '',
    overviewExplanationRegion: '',
    setOverviewExplanation: (text, region) => set({ overviewExplanation: text, overviewExplanationRegion: region }),
    summaryExplanation: '',
    summaryExplanationRegion: '',
    setSummaryExplanation: (text, region) => set({ summaryExplanation: text, summaryExplanationRegion: region }),
    contributionExplanationA: '',
    setContributionExplanationA: (text) => set({ contributionExplanationA: text }),
    gapExplanation: '',
    gapExplanationRegion: '',
    setGapExplanation: (text, region) => set({ gapExplanation: text, gapExplanationRegion: region }),
    overviewZScores: [],
    setOverviewZScores: (v) => set({ overviewZScores: v }),
    pcSimResult: null,
    pcSimKey: '',
    setPcSimResult: (v, key) => set({ pcSimResult: v, pcSimKey: key }),
    varSimResult: null,
    varSimKey: '',
    setVarSimResult: (v, key) => set({ varSimResult: v, varSimKey: key }),

    setPcaNComponents: (v) => set({ pcaNComponents: v }),
    setPcaLoadingThreshold: (v) => set({ pcaLoadingThreshold: v }),
    setPcaShowVarianceTable: (v) => set({ pcaShowVarianceTable: v }),
    setPcaShowLabelSection: (v) => set({ pcaShowLabelSection: v }),
    setPcaShowDeviationSection: (v) => set({ pcaShowDeviationSection: v }),
    setPcaSelectedRegion: (v) => set({ pcaSelectedRegion: v }),
    setOverviewSelectedRegion: (v) => set({ overviewSelectedRegion: v }),
    setOverviewCompareRegion: (v) => set({ overviewCompareRegion: v }),
    setOverviewSelectedMetrics: (v) => set({ overviewSelectedMetrics: v }),
    setImpactShowPCCoefficients: (v) => set({ impactShowPCCoefficients: v }),
}))
