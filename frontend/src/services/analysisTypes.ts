export type ContributionResult = {
    labels: string[]
    values: number[]
}

export type Stage2Info = {
    variables: string[]
    coefficients: Record<string, number>
    p_values: Record<string, number>
}

export type TargetImpactResult = {
    adj_r_squared: number
    coefficients: Record<string, number>
    std_err: Record<string, number>
    p_values: Record<string, number>
    contributions: ContributionResult
    stage2_info?: Stage2Info | null
}

export type FitPoint = {
    region: string
    actual: number
    predicted: number
    color?: string
}

export type FitData = Record<string, FitPoint[]>

export type ImpactResult = {
    n_components: number
    feature_columns: string[]
    pc_labels?: Record<string, string>
    targets: Record<string, TargetImpactResult>
    aggregate_metrics: Record<string, number>
    derived_contributions?: Record<string, ContributionResult>
    fit_data?: FitData
}

export type VariableEffect = {
    name: string
    mode: "percent" | "absolute"
    change_rate: number | null
    value_before: number
    value_after: number
    value_delta: number
    unit: string | null
    contribution: number
    target_delta: number
    region_mean: number | null
    share_of_total: number | null
}
export type PcEffects = {
    pc: string
    label: string | null
    mode: "deviation" | "percent"
    value: number
    delta_score: number
    coefficient: number
    target_delta: number
    share_of_total: number | null
}
export type SimResult = {
    region: string
    target: string
    baseline: { predicted: number; actual: number }
    after: number
    delta: number
    unit: string
    variable_effects: VariableEffect[]
    pc_effects: PcEffects[]
    warnings: string[]
}
