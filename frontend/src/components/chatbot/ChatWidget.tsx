import { useEffect } from "react";
import { MessageCircle, X } from "lucide-react";
import { useChatStore } from "@/store/chatStore";
import ChatPanel from "./ChatPanel";

export default function ChatWidget() {
    const { isOpen, toggle, close } = useChatStore()

    useEffect(() => {
        if (!isOpen) return
        const handleKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") close()
        }
        document.addEventListener("keydown", handleKeyDown)
        return () => document.removeEventListener("keydown", handleKeyDown)
    }, [close, isOpen])

    return (
        <>
            {!isOpen && (
                <button
                    type="button"
                    onClick={toggle}
                    aria-label="チャットを開く"
                    className="fixed bottom-6 right-6 z-[60] flex h-14 w-14 items-center justify-center rounded-full bg-[#e36209] text-white shadow-lg transition-transform hover:scale-105"
                >
                    <MessageCircle className="h-6 w-6" />
                </button>
            )}

            <div 
                role="dialog"
                aria-modal="false"
                aria-label="お問い合わせチャットボット"
                aria-hidden={!isOpen}
                inert={!isOpen}
                className={`fixed right-0 top-0 z-50 flex h-full w-full max-w-[400px] flex-col border-l border-border bg-card shadow-2xl transition-transform duration-300 ${
                    isOpen ? 'translate-x-0' : 'translate-x-full'
                }`}
            >
                <header className="flex items-center justify-between border-b border-border bg-[#e36209] px-4 py-3 text-white">
                    <h2 className="text-base font-semibold">お問い合わせチャットボット</h2>
                    <button type="button" onClick={close} aria-label="チャットを閉じる" className="text-white hover:text-gray-200">
                        <X className="h-5 w-5" />
                    </button>
                </header>
                <div className="min-h-0 flex-1">
                    <ChatPanel />
                </div>
            </div>
        </>
    )
}
