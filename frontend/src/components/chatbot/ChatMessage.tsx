import { memo } from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { AlertTriangle, BarChart3, BookOpen } from "lucide-react"
import type { ChatCitation, ChatMessage as ChatMessageType } from "../../store/chatStore"
import { translateCaveatsForDisplay } from "./caveatLabels"

const markdownComponents = {
    p: ({ children }: { children?: React.ReactNode }) => (
        <p className="mb-2 text-sm leading-relaxed last:mb-0">{children}</p>
    ),
    ul: ({ children }: { children?: React.ReactNode }) => (
        <ul className="mb-2 ml-4 list-disc space-y-1 text-sm">{children}</ul>
    ),
    ol: ({ children }: { children?: React.ReactNode }) => (
        <ol className="mb-2 ml-4 list-decimal space-y-1 text-sm">{children}</ol>
    ),
    li: ({ children }: { children?: React.ReactNode }) => <li className="leading-relaxed">{children}</li>,
    strong: ({ children }: { children?: React.ReactNode }) => (
        <strong className="font-bold text-[#e36209]">{children}</strong>
    ),
    code: ({ children }: { children?: React.ReactNode }) => (
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-[#e36209]">{children}</code>
    ),
    a: ({ children, href }: { children?: React.ReactNode; href?: string }) => (
        <a href={href} className="text-[#e36209] underline" target="_blank" rel="noreferrer">{children}</a>
    ),
}

function CitationList({ citations, sources }: { citations: ChatCitation[]; sources: string[] }) {
    const analysis = citations.filter((citation) => (
        citation.id.startsWith("analysis:") || citation.id.startsWith("pca:")
    ))
    const generalKnowledge = citations.filter((citation) => citation.id.startsWith("pca-method:"))
    const manual = citations.filter((citation) => (
        !analysis.includes(citation) && !generalKnowledge.includes(citation)
    ))
    const manualLabels = [...manual.map((citation) => citation.label), ...sources]

    if (analysis.length === 0 && generalKnowledge.length === 0 && manualLabels.length === 0) return null

    return (
        <div className="mt-3 space-y-2 border-t border-slate-300 pt-2 text-xs text-slate-600" aria-label="回答の出典">
            {analysis.length > 0 && (
                <div>
                    <p className="flex items-center gap-1 font-medium text-slate-700">
                        <BarChart3 className="h-3.5 w-3.5" />現在の分析結果
                    </p>
                    <ul className="mt-1 list-inside list-disc">
                        {analysis.map((citation) => <li key={citation.id}>{citation.label}</li>)}
                    </ul>
                </div>
            )}
            {generalKnowledge.length > 0 && (
                <div>
                    <p className="flex items-center gap-1 font-medium text-slate-700">
                        <BookOpen className="h-3.5 w-3.5" />PCAの一般知識
                    </p>
                    <ul className="mt-1 list-inside list-disc">
                        {generalKnowledge.map((citation) => <li key={citation.id}>{citation.label}</li>)}
                    </ul>
                </div>
            )}
            {manualLabels.length > 0 && (
                <div>
                    <p className="flex items-center gap-1 font-medium text-slate-700">
                        <BookOpen className="h-3.5 w-3.5" />操作マニュアル
                    </p>
                    <ul className="mt-1 list-inside list-disc">
                        {[...new Set(manualLabels)].map((label) => <li key={label}>{label}</li>)}
                    </ul>
                </div>
            )}
        </div>
    )
}

function ChatMessage({ message }: { message: ChatMessageType }) {
    const isUser = message.role === "user"
    const displayCaveats = translateCaveatsForDisplay(message.caveats ?? [])

    return (
        <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
            <div className={`max-w-[88%] rounded-2xl px-3 py-2 ${
                isUser ? "bg-blue-500 text-white" : "bg-gray-200 text-gray-800"
            }`}>
                {isUser ? (
                    <p className="whitespace-pre-wrap text-sm leading-relaxed">{message.content}</p>
                ) : (
                    <>
                        <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
                            {message.content}
                        </ReactMarkdown>
                        {message.omittedClaimCount !== undefined && (
                            <div className="mt-2 rounded-md border border-amber-200 bg-amber-50 p-2 text-xs text-amber-900" role="status">
                                <p className="flex items-center gap-1 font-medium">
                                    <AlertTriangle className="h-3.5 w-3.5" />根拠を確認できない記述を{message.omittedClaimCount}件除外しました
                                </p>
                                <p className="mt-1">表示中の内容は、現在の分析結果と照合できた記述だけです。</p>
                            </div>
                        )}
                        <CitationList citations={message.citations ?? []} sources={message.sources ?? []} />
                        {displayCaveats.length > 0 && (
                            <div className="mt-2 rounded-md bg-amber-50 p-2 text-xs text-amber-900" role="note">
                                <p className="flex items-center gap-1 font-medium">
                                    <AlertTriangle className="h-3.5 w-3.5" />解釈上の注意
                                </p>
                                <ul className="mt-1 list-inside list-disc">
                                    {displayCaveats.map((caveat) => <li key={caveat}>{caveat}</li>)}
                                </ul>
                            </div>
                        )}
                    </>
                )}
            </div>
        </div>
    )
}

export default memo(ChatMessage)
