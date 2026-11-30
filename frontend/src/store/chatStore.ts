import { create } from "zustand";

export type ChatRole = "user" | "assistant";

export interface ChatCitation {
    id: string
    label: string
}

export interface ChatMessage {
    id: string
    role: ChatRole
    content: string
    sources?: string[]
    citations?: ChatCitation[]
    caveats?: string[]
    suggestedQuestions?: string[]
    answerMode?: string
    contextVersion?: string | null
    omittedClaimCount?: number
}

interface ChatState {
    isOpen: boolean
    messages: ChatMessage[]
    pendingMessageId: string | null
    toggle: () => void
    close: () => void
    addMessage: (m: Omit<ChatMessage, "id"> & { id?: string }) => string
    setPendingMessageId: (id: string | null) => void
    reset: () => void
}

const createMessageId = () => globalThis.crypto?.randomUUID?.()
    ?? `chat-${Date.now()}-${Math.random().toString(16).slice(2)}`

export const useChatStore = create<ChatState>((set) => ({
    isOpen: false,
    messages: [],
    pendingMessageId: null,
    toggle: () => set((state) => ({ isOpen: !state.isOpen })),
    close: () => set({ isOpen: false }),
    addMessage: (message) => {
        const id = message.id ?? createMessageId()
        set((state) => ({ messages: [...state.messages, { ...message, id }] }))
        return id
    },
    setPendingMessageId: (pendingMessageId) => set({ pendingMessageId }),
    reset: () => set({ messages: [], pendingMessageId: null }),
}));
