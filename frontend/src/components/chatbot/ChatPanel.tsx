import { useEffect, useMemo, useRef, useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { isAxiosError } from "axios"
import { Info, KeyRound, Loader2, RotateCcw, Send, Undo2, X } from "lucide-react"
import { useLocation } from "react-router-dom"
import { useAnalysisBlockStore } from "@/store/analysisBlockStore"
import { rankCandidateBlocks, findTiedCandidatePair, promoteCandidateBlock, type CandidateBlock } from "@/lib/candidateBlocks"
import api from "@/services/api"
import { useAppStore } from "@/lib/store"
import { useChatStore, type ChatCitation, type ChatMessage } from "@/store/chatStore"
import ChatMessageView from "./ChatMessage"

interface ChatResponse {
    answer: string
    sources?: string[]
    citations?: ChatCitation[]
    caveats?: string[]
    suggested_questions?: string[]
    answer_mode?: string
    context_version?: string | null
    omitted_claim_count?: number
}

interface UIContext {
    candidate_blocks?: CandidateBlock[]
    candidate_blocks_tied?: boolean
    screen: string
    region?: string
    compare_region?: string
    target?: string
}

interface SendVariables {
    text: string
    history: Pick<ChatMessage, "role" | "content">[]
    uiContext: UIContext
    epoch: number
    pendingId: string
}

interface ChatErrorMessage {
    title: string
    action: string
}

const SCREEN_LABELS: Record<string, string> = {
    overview: "現状把握",
    pca: "PCA",
    impact: "重回帰分析",
    twodmap: "4象限分析",
    simulation: "シミュレーション",
    summary: "まとめ",
}

function mapChatError(error: unknown): ChatErrorMessage {
    if (!isAxiosError(error)) {
        return { title: "予期しないエラーが発生しました", action: "時間をおいて、もう一度送信してください。" }
    }
    if (!error.response) {
        return { title: "サーバーに接続できません", action: "ネットワーク接続とアプリの起動状態を確認してください。" }
    }

    const status = error.response.status
    const rawDetail = error.response.data
    const detail = typeof rawDetail === "object" && rawDetail !== null && "detail" in rawDetail
        && typeof rawDetail.detail === "string" ? rawDetail.detail : ""
    const normalized = detail.toLowerCase()

    if (status === 401 || status === 403 || normalized.includes("apiキー") || normalized.includes("api key")) {
        return { title: "APIキーを確認できませんでした", action: "APIキーを再入力し、利用権限と残高を確認してください。" }
    }
    if (status === 429 || normalized.includes("rate limit")) {
        return { title: "APIの利用上限に達しました", action: "少し時間をおくか、OpenAIの利用上限を確認してください。" }
    }
    if (normalized.includes("索引") || normalized.includes("index")) {
        return { title: "操作マニュアルの索引を利用できません", action: "アプリを再起動してください。解消しない場合は管理者へ連絡してください。" }
    }
    if (normalized.includes("未実行") || normalized.includes("分析根拠")) {
        return { title: "必要な分析結果がありません", action: "案内された分析を実行してから、もう一度質問してください。" }
    }
    if (normalized.includes("照合") || normalized.includes("検証")) {
        return { title: "回答を根拠と照合できませんでした", action: "対象地域や指標を具体的にして質問してください。" }
    }
    if (status >= 500) {
        return { title: "回答サーバーでエラーが発生しました", action: "時間をおいて再送信してください。" }
    }
    return {
        title: detail || "回答を生成できませんでした",
        action: "入力内容とAPIキーを確認して、もう一度送信してください。",
    }
}

function contextSuggestions(screen: string): string[] {
    if (screen === "simulation") {
        return ["この結果を説明して", "変更前後の違いは？", "予測としての注意点は？"]
    }
    if (["overview", "pca", "impact", "twodmap", "summary"].includes(screen)) {
        return ["この画面を説明して", "注目すべき点は？", "因果関係の注意点は？", "次に何をする？"]
    }
    return ["このツールで何ができる？", "分析の進め方を教えて", "APIキーの設定方法は？"]
}

function normaliseOmittedClaimCount(value: number | undefined): number | undefined {
    return Number.isSafeInteger(value) && value !== undefined && value > 0 ? value : undefined
}

interface TiedCandidateChooserProps {
    pair: [CandidateBlock, CandidateBlock]
    selectedId: string | null
    onSelect: (blockId: string) => void
}

function TiedCandidateChooser({ pair, selectedId, onSelect }: TiedCandidateChooserProps) {
    return (
        <div className="mt-1 flex flex-wrap items-center gap-1 pl-5">
            <span>どちら？</span>
            {pair.map(block => (
                <button
                    key={block.id}
                    type="button"
                    aria-pressed={selectedId === block.id}
                    onClick={() => onSelect(block.id)}
                    className={`rounded-full border border-orange-300 px-2 py-0.5 ${selectedId === block.id ? 'bg-orange-200' : 'bg-white'}`}
                >
                    {block.name}
                </button>
            ))}
        </div>
    )
}

export default function ChatPanel() {
    const { messages, addMessage, reset, setPendingMessageId } = useChatStore()
    const blocksById = useAnalysisBlockStore(state => state.blocksById)
    const lastOperatedBlockId = useAnalysisBlockStore(state => state.lastOperatedBlockId)
    const blocks = useMemo(() => Object.values(blocksById), [blocksById])
    const candidateBlocks = useMemo(() => rankCandidateBlocks(blocks, lastOperatedBlockId), [blocks, lastOperatedBlockId])
    const tiedPair = useMemo(() => findTiedCandidatePair(blocks, lastOperatedBlockId), [blocks, lastOperatedBlockId])
    const location = useLocation()
    const [dismissedPathname, setDismissedPathname] = useState<string | null>(null)
    // ChatPanel は常にマウントされているので、画面を移った時点で外した状態を捨てる（戻ってきても復活させない）。
    if (dismissedPathname !== null && dismissedPathname !== location.pathname) setDismissedPathname(null)
    const isCandidateDismissed = dismissedPathname === location.pathname
    const [selectedTiedBlockId, setSelectedTiedBlockId] = useState<string | null>(null)
    const selectedId = tiedPair?.some(block => block.id === selectedTiedBlockId) ? selectedTiedBlockId : null
    const leadingCandidateBlock = isCandidateDismissed ? undefined : candidateBlocks[0]
    const appContext = useAppStore((state) => state.chatUiContext)
    const defaultRegion = useAppStore((state) => state.defaultRegion)
    const overviewRegion = useAppStore((state) => state.overviewSelectedRegion)
    const overviewCompareRegion = useAppStore((state) => state.overviewCompareRegion)
    const pcaRegion = useAppStore((state) => state.pcaSelectedRegion)
    const uploadKey = useAppStore((state) => state.uploadKey)
    const [input, setInput] = useState("")
    const [apiKey, setApiKey] = useState(() => sessionStorage.getItem("openai_api_key") ?? "")
    const [showApiKeyInput, setShowApiKeyInput] = useState(false)
    const scrollRef = useRef<HTMLDivElement>(null)
    const previousUploadKey = useRef(uploadKey)
    const requestEpoch = useRef(0)

    const uiContext = useMemo<UIContext>(() => {
        const screen = location.pathname.replace(/^\//, "").toLowerCase()
        const fallbackRegion = screen === "overview"
            ? overviewRegion || defaultRegion
            : screen === "pca" ? pcaRegion || defaultRegion : defaultRegion
        const pageContext = appContext.screen === screen ? appContext : {}
        return {
            screen,
            region: pageContext.region || fallbackRegion || undefined,
            compare_region: pageContext.compare_region || (screen === "overview" ? overviewCompareRegion : undefined),
            target: pageContext.target,
        }
    }, [appContext, defaultRegion, location.pathname, overviewCompareRegion, overviewRegion, pcaRegion])

    const sendMutation = useMutation({
        mutationFn: async ({ text, history, uiContext: requestContext }: SendVariables) => {
            const response = await api.post<ChatResponse>("/api/chat", {
                api_key: apiKey,
                message: text,
                history,
                ui_context: requestContext,
            })
            return response.data
        },
        onSuccess: (data, variables) => {
            if (variables.epoch !== requestEpoch.current) return
            addMessage({
                role: "assistant",
                content: data.answer,
                sources: data.sources,
                citations: data.citations,
                caveats: data.caveats,
                suggestedQuestions: data.suggested_questions,
                answerMode: data.answer_mode,
                contextVersion: data.context_version,
                omittedClaimCount: normaliseOmittedClaimCount(data.omitted_claim_count),
            })
            setPendingMessageId(null)
        },
        onError: (_error, variables) => {
            if (variables.epoch === requestEpoch.current) setPendingMessageId(null)
        },
    })

    useEffect(() => {
        if (previousUploadKey.current === uploadKey) return
        previousUploadKey.current = uploadKey
        requestEpoch.current += 1
        reset()
        sendMutation.reset()
    }, [reset, sendMutation, uploadKey])

    useEffect(() => {
        scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" })
    }, [messages, sendMutation.isPending])

    const handleApiKeyChange = (value: string) => {
        setApiKey(value)
        if (value) sessionStorage.setItem("openai_api_key", value)
        else sessionStorage.removeItem("openai_api_key")
    }

    const handleReset = () => {
        requestEpoch.current += 1
        reset()
        sendMutation.reset()
        setInput("")
    }

    const sendText = (value: string) => {
        const text = value.trim()
        if (!text || !apiKey || sendMutation.isPending) return
        const history = messages.map(({ role, content }) => ({ role, content }))
        const pendingId = addMessage({ role: "user", content: text })
        setPendingMessageId(pendingId)
        setInput("")
        sendMutation.mutate({ text, history, uiContext: {
            ...uiContext,
            candidate_blocks: isCandidateDismissed ? [] : selectedId ? promoteCandidateBlock(candidateBlocks, selectedId) : candidateBlocks,
            candidate_blocks_tied: !isCandidateDismissed && tiedPair !== null && selectedId === null,
        }, epoch: requestEpoch.current, pendingId })
        setDismissedPathname(null)
        setSelectedTiedBlockId(null)
    }

    const latestAssistantWithSuggestions = [...messages].reverse().find(
        (message) => message.role === "assistant" && message.suggestedQuestions?.length,
    )
    const suggestions = latestAssistantWithSuggestions?.suggestedQuestions ?? contextSuggestions(uiContext.screen)
    const suggestionLabel = latestAssistantWithSuggestions?.answerMode === "pca_clarification"
        ? "確認候補"
        : "質問候補"
    const contextParts = [SCREEN_LABELS[uiContext.screen] ?? uiContext.screen, uiContext.region, uiContext.target, !tiedPair ? leadingCandidateBlock?.name : undefined].filter(Boolean)
    const errorMessage = sendMutation.isError ? mapChatError(sendMutation.error) : null

    return (
        <div className="flex h-full flex-col">
            <div className="border-b border-border bg-orange-50 px-3 py-2 text-xs text-slate-700">
                <div className="flex items-start justify-between gap-2">
                    <p className="flex min-w-0 items-center gap-1.5">
                        <Info className="h-4 w-4 shrink-0 text-[#e36209]" />
                        <span className="truncate"><span className="font-medium">参照中:</span> {contextParts.join(" / ") || "画面情報なし"}</span>
                        {leadingCandidateBlock && <>
                            <button type="button" onClick={() => setDismissedPathname(location.pathname)} aria-label={tiedPair ? "注目候補を参照から外す" : `「${leadingCandidateBlock.name}」を参照から外す`} className="shrink-0 rounded p-0.5 hover:bg-orange-100"><X className="h-3.5 w-3.5" /></button>
                        </>}
                    </p>
                    <button type="button" onClick={handleReset} className="flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 hover:bg-orange-100" aria-label="会話をリセット">
                        <RotateCcw className="h-3.5 w-3.5" />リセット
                    </button>
                </div>
                {isCandidateDismissed && candidateBlocks.length > 0 && (
                    <p className="mt-1 flex flex-wrap items-center gap-1 pl-5">
                        <span>図表の参照を外しています</span>
                        <button type="button" onClick={() => setDismissedPathname(null)} className="flex items-center gap-1 rounded px-1 py-0.5 hover:bg-orange-100">
                            <Undo2 className="h-3.5 w-3.5" />参照を戻す
                        </button>
                    </p>
                )}
                {leadingCandidateBlock && tiedPair && (
                    <TiedCandidateChooser
                        pair={tiedPair}
                        selectedId={selectedId}
                        onSelect={(blockId) => setSelectedTiedBlockId(selectedId === blockId ? null : blockId)}
                    />
                )}
                {uiContext.compare_region && <p className="mt-1 truncate pl-5">比較地域: {uiContext.compare_region}</p>}
            </div>

            <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-3" aria-live="polite">
                {messages.length === 0 && (
                    <div className="mt-5 text-center text-sm text-muted-foreground">
                        <p>現在の画面や分析結果について質問できます。</p>
                        <p className="mt-1 text-xs">分析結果は参考情報です。因果関係や政策効果を断定するものではありません。</p>
                    </div>
                )}
                {messages.map((message) => <ChatMessageView key={message.id} message={message} />)}
                {sendMutation.isPending && (
                    <div className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
                        <Loader2 className="h-4 w-4 animate-spin" /><span>根拠を確認して回答を生成中...</span>
                    </div>
                )}
                {errorMessage && (
                    <div className="rounded-md border border-red-200 bg-red-50 p-2 text-sm text-red-800" role="alert">
                        <p className="font-medium">{errorMessage.title}</p>
                        <p className="mt-1 text-xs">{errorMessage.action}</p>
                    </div>
                )}
            </div>

            <div className="border-t border-border px-3 py-2">
                <p className="mb-1.5 text-xs font-medium text-muted-foreground">{suggestionLabel}</p>
                <div className="flex gap-1.5 overflow-x-auto pb-1">
                    {suggestions.map((suggestion) => (
                        <button key={suggestion} type="button" onClick={() => sendText(suggestion)} disabled={!apiKey || sendMutation.isPending}
                            className="shrink-0 rounded-full border border-orange-200 bg-orange-50 px-2.5 py-1 text-xs text-orange-900 hover:bg-orange-100 disabled:cursor-not-allowed disabled:opacity-50">
                            {suggestion}
                        </button>
                    ))}
                </div>
            </div>

            <div className="border-t border-border px-3 py-2">
                <button type="button" className="flex items-center gap-1 text-sm text-muted-foreground underline hover:text-foreground" onClick={() => setShowApiKeyInput((shown) => !shown)} aria-expanded={showApiKeyInput}>
                    <KeyRound className="h-3.5 w-3.5" />{apiKey ? "APIキー設定済み" : "APIキーを入力"}
                </button>
                {showApiKeyInput && (
                    <input type="password" autoComplete="off" value={apiKey} onChange={(event) => handleApiKeyChange(event.target.value)}
                        placeholder="OpenAI API Key" aria-label="OpenAI APIキー" className="mt-2 w-full rounded border border-border bg-background px-3 py-2 text-sm" />
                )}
                <p className="mt-1 text-[10px] text-muted-foreground">APIキーはこのタブのsessionStorageだけに保存されます。</p>
            </div>

            <div className="flex items-end gap-2 border-t border-border p-3">
                <textarea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                        event.preventDefault()
                        sendText(input)
                    }
                }} rows={1} aria-label="チャットへの質問" placeholder={apiKey ? "メッセージを入力（Enterで送信、Shift+Enterで改行）" : "まずAPIキーを入力してください"}
                    className="max-h-32 min-h-10 flex-1 resize-none rounded border border-border bg-background px-3 py-2 text-sm" />
                <button type="button" onClick={() => sendText(input)} disabled={!input.trim() || !apiKey || sendMutation.isPending}
                    className="rounded-lg bg-[#e36209] p-2 text-white transition-colors hover:bg-[#c45508] disabled:cursor-not-allowed disabled:opacity-50" aria-label="質問を送信">
                    <Send className="h-5 w-5" />
                </button>
            </div>
        </div>
    )
}
