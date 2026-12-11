"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Command,
  FileUp,
  LoaderIcon,
  Paperclip,
  PlusIcon,
  SendIcon,
  Sparkles,
  XIcon,
} from "lucide-react";
import * as React from "react";
import { cn } from "@/lib/utils";

interface UseAutoResizeTextareaProps {
  minHeight: number;
  maxHeight?: number;
}

function useAutoResizeTextarea({ minHeight, maxHeight }: UseAutoResizeTextareaProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const adjustHeight = useCallback(
    (reset?: boolean) => {
      const textarea = textareaRef.current;
      if (!textarea) return;
      if (reset) {
        textarea.style.height = `${minHeight}px`;
        return;
      }
      textarea.style.height = `${minHeight}px`;
      const newHeight = Math.max(
        minHeight,
        Math.min(textarea.scrollHeight, maxHeight ?? Number.POSITIVE_INFINITY),
      );
      textarea.style.height = `${newHeight}px`;
    },
    [minHeight, maxHeight],
  );

  useEffect(() => {
    if (textareaRef.current) textareaRef.current.style.height = `${minHeight}px`;
  }, [minHeight]);

  useEffect(() => {
    const handleResize = () => adjustHeight();
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, [adjustHeight]);

  return { textareaRef, adjustHeight };
}

interface TextareaProps extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {
  containerClassName?: string;
  showRing?: boolean;
}

const Textarea = React.forwardRef<HTMLTextAreaElement, TextareaProps>(
  ({ className, containerClassName, showRing = true, onFocus, onBlur, ...props }, ref) => {
    const [isFocused, setIsFocused] = React.useState(false);
    return (
      <div className={cn("relative", containerClassName)}>
        <textarea
          className={cn(
            "flex min-h-[80px] w-full rounded-md border border-input bg-background px-3 py-2 text-sm",
            "transition-all duration-200 ease-in-out placeholder:text-muted-foreground",
            "disabled:cursor-not-allowed disabled:opacity-50",
            showRing ? "focus-visible:outline-none focus-visible:ring-0 focus-visible:ring-offset-0" : "",
            className,
          )}
          ref={ref}
          {...props}
          onFocus={(event) => {
            setIsFocused(true);
            onFocus?.(event);
          }}
          onBlur={(event) => {
            setIsFocused(false);
            onBlur?.(event);
          }}
        />
        <AnimatePresence>
          {showRing && isFocused && (
            <motion.span
              className="pointer-events-none absolute inset-0 rounded-md ring-2 ring-violet-500/30"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
            />
          )}
        </AnimatePresence>
      </div>
    );
  },
);
Textarea.displayName = "Textarea";

type Source = {
  article_id: string;
  title: string;
  filename: string;
  score: number;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources: Source[];
};

type Doc = {
  id: number;
  filename: string;
  chunks: number;
  embedded: number;
};

type Suggestion = {
  icon: React.ReactNode;
  label: string;
  description: string;
  text: string;
};

const SUGGESTIONS: Suggestion[] = [
  {
    icon: <Sparkles className="h-4 w-4" />,
    label: "کد داروخانه",
    description: "الزام در ایجاد بیمه",
    text: "کد داروخانه در ایجاد بیمه اجباری است؟",
  },
  {
    icon: <FileUp className="h-4 w-4" />,
    label: "سقف تأیید",
    description: "سهم سازمان کل نسخه",
    text: "سقف تأیید برای هر دارو جدا بررسی می‌شود؟",
  },
  {
    icon: <Sparkles className="h-4 w-4" />,
    label: "مشمول همه محصولات",
    description: "ویرایش بیمه تکمیلی",
    text: "چرا مشمول همه محصولات در ویرایش بیمهٔ تکمیلی نیست؟",
  },
  {
    icon: <FileUp className="h-4 w-4" />,
    label: "مابه‌التفاوت",
    description: "فعال‌سازی در تکمیلی",
    text: "مابه‌التفاوت دارو را برای بیمهٔ تکمیلی از کجا فعال کنم؟",
  },
];

async function readError(response: Response) {
  const data = await response.json().catch(() => ({}));
  const detail = (data as { detail?: unknown }).detail;
  if (typeof detail === "string") return detail;
  return response.statusText || "درخواست ناموفق بود";
}

export function AnimatedAIChat() {
  const [value, setValue] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<Doc[]>([]);
  const [historyLimit, setHistoryLimit] = useState(10);
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState("");
  const [showCommandPalette, setShowCommandPalette] = useState(false);
  const [activeSuggestion, setActiveSuggestion] = useState(0);
  const [inputFocused, setInputFocused] = useState(false);
  const [mousePosition, setMousePosition] = useState({ x: 0, y: 0 });
  const { textareaRef, adjustHeight } = useAutoResizeTextarea({ minHeight: 60, maxHeight: 200 });
  const commandPaletteRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const logRef = useRef<HTMLDivElement>(null);
  const sending = useRef(false);

  const loadDocuments = useCallback(async () => {
    const response = await fetch("/api/documents");
    if (!response.ok) throw new Error(await readError(response));
    setDocuments(await response.json());
  }, []);

  useEffect(() => {
    loadDocuments().catch((reason: Error) => setError(reason.message));
    fetch("/api/settings")
      .then((response) => (response.ok ? response.json() : null))
      .then((settings: { history_limit?: number } | null) => {
        if (settings?.history_limit) setHistoryLimit(settings.history_limit);
      })
      .catch(() => undefined);
    fetch("/api/history")
      .then(async (response) => {
        if (!response.ok || sending.current) return;
        setMessages(await response.json());
      })
      .catch(() => undefined);
  }, [loadDocuments]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [messages, isTyping]);

  useEffect(() => {
    const handleMouseMove = (event: MouseEvent) => setMousePosition({ x: event.clientX, y: event.clientY });
    window.addEventListener("mousemove", handleMouseMove);
    return () => window.removeEventListener("mousemove", handleMouseMove);
  }, []);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as Node;
      const commandButton = document.querySelector("[data-command-button]");
      if (
        commandPaletteRef.current &&
        !commandPaletteRef.current.contains(target) &&
        !commandButton?.contains(target)
      ) {
        setShowCommandPalette(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const selectSuggestion = (index: number) => {
    setValue(SUGGESTIONS[index].text);
    setShowCommandPalette(false);
    requestAnimationFrame(() => adjustHeight());
    textareaRef.current?.focus();
  };

  const handleSendMessage = async (text = value) => {
    const question = text.trim();
    if (!question || sending.current) return;
    sending.current = true;
    setIsTyping(true);
    setError("");
    setValue("");
    adjustHeight(true);
    setShowCommandPalette(false);
    setMessages((current) => [
      ...current,
      { role: "user", content: question, sources: [] },
      { role: "assistant", content: "", sources: [] },
    ]);

    const append = (patch: (message: ChatMessage) => ChatMessage) => {
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = patch(last);
        return next;
      });
    };

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: question }),
      });
      if (!response.ok || !response.body) throw new Error(await readError(response));
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value: chunk } = await reader.read();
        if (done) break;
        buffer += decoder.decode(chunk, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";
        for (const frame of frames) {
          const line = frame.split("\n").find((item) => item.startsWith("data:"));
          if (!line) continue;
          const event = JSON.parse(line.slice(5).trim()) as {
            type: string;
            text?: string;
            detail?: string;
            sources?: Source[];
          };
          if (event.type === "meta") {
            append((message) => ({ ...message, sources: event.sources ?? [] }));
          } else if (event.type === "token" && event.text) {
            append((message) => ({ ...message, content: message.content + event.text }));
          } else if (event.type === "error") {
            throw new Error(event.detail || "پاسخ قطع شد");
          }
        }
      }
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "پاسخ قطع شد";
      setError(message);
      append((item) => ({ ...item, content: item.content || message }));
    } finally {
      sending.current = false;
      setIsTyping(false);
    }
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (showCommandPalette) {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        setActiveSuggestion((index) => (index + 1) % SUGGESTIONS.length);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        setActiveSuggestion((index) => (index - 1 + SUGGESTIONS.length) % SUGGESTIONS.length);
      } else if (event.key === "Tab" || event.key === "Enter") {
        event.preventDefault();
        selectSuggestion(activeSuggestion);
      } else if (event.key === "Escape") {
        event.preventDefault();
        setShowCommandPalette(false);
      }
      return;
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void handleSendMessage();
    }
  };

  const uploadFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    setError("");
    try {
      for (const file of files) {
        const body = new FormData();
        body.append("file", file);
        const response = await fetch("/api/documents", { method: "POST", body });
        if (!response.ok) throw new Error(await readError(response));
        const saved = (await response.json()) as { warning?: string | null; replaced?: boolean; filename?: string };
        if (saved.warning) setError(saved.warning);
        else if (saved.replaced) setError(`${saved.filename} جایگزین شد.`);
      }
      await loadDocuments();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "آپلود ناموفق بود");
    }
  };

  const removeDocument = async (id: number) => {
    const response = await fetch(`/api/documents/${id}`, { method: "DELETE" });
    if (!response.ok) {
      setError(await readError(response));
      return;
    }
    setDocuments((current) => current.filter((doc) => doc.id !== id));
  };

  const startNewChat = () => {
    void fetch("/api/history", { method: "DELETE" });
    setMessages([]);
    setError("");
    setValue("");
    adjustHeight(true);
  };

  return (
    <div className="lab-bg relative flex min-h-screen w-full flex-col overflow-hidden bg-[#070709] text-white">
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="absolute left-1/4 top-0 h-96 w-96 animate-pulse rounded-full bg-violet-500/10 blur-[128px]" />
        <div className="absolute bottom-0 right-1/4 h-96 w-96 animate-pulse rounded-full bg-indigo-500/10 blur-[128px]" />
        <div className="absolute right-1/3 top-1/4 h-64 w-64 animate-pulse rounded-full bg-fuchsia-500/10 blur-[96px]" />
      </div>

      <div className="relative z-10 mx-auto flex min-h-screen w-full max-w-3xl flex-col px-4 py-5 sm:px-6">
        <header className="flex items-center justify-between gap-3">
          <div>
            <div className="text-sm text-white/80">پشتیبانی نسخه سبز</div>
            <div className="text-xs text-white/35">{historyLimit} پیام آخر در یاد مدل می‌ماند</div>
          </div>
          <div className="flex items-center gap-2">
            <a className="text-xs text-white/40 transition hover:text-white/80" href="/admin">
              مدیریت
            </a>
            <a className="text-xs text-white/40 transition hover:text-white/80" href="/docs">
              Swagger
            </a>
            <button
              type="button"
              onClick={startNewChat}
              className="flex items-center gap-1 rounded-lg border border-white/10 px-3 py-1.5 text-xs text-white/70 transition hover:bg-white/5 hover:text-white"
            >
              <PlusIcon className="h-3.5 w-3.5" />
              گفتگوی جدید
            </button>
          </div>
        </header>

        <div ref={logRef} className="flex flex-1 flex-col gap-4 overflow-y-auto py-8">
          {messages.length === 0 ? (
            <motion.div
              className="m-auto w-full space-y-3 text-center"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              <h1 className="bg-gradient-to-l from-white/90 to-white/40 bg-clip-text text-3xl font-medium tracking-tight text-transparent">
                چطور می‌توانم کمک کنم؟
              </h1>
              <div className="mx-auto h-px w-40 bg-gradient-to-l from-transparent via-white/20 to-transparent" />
              <p className="text-sm text-white/40">یک سؤال بپرسید یا فایل دانش را پیوست کنید</p>
            </motion.div>
          ) : (
            <div className="mt-auto flex flex-col gap-4">
              {messages.map((message, index) => (
              <article
                key={`${message.role}-${index}`}
                className={cn(
                  "max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-7 whitespace-pre-wrap",
                  message.role === "user"
                    ? "self-start bg-white text-[#0A0A0B]"
                    : "self-end border border-white/10 bg-white/[0.03] text-white/90",
                )}
              >
                {message.content || (isTyping && index === messages.length - 1 ? <TypingDots /> : "…")}
                {message.sources.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {message.sources.map((source) => (
                      <span
                        key={`${source.article_id}-${source.filename}`}
                        className="rounded-full border border-white/10 px-2 py-0.5 text-[11px] text-white/55"
                        title={source.title}
                      >
                        {source.article_id}
                        <span className="text-white/35"> · {source.title}</span>
                      </span>
                    ))}
                  </div>
                )}
              </article>
              ))}
            </div>
          )}
        </div>

        {error && <div className="mb-3 text-sm text-rose-300">{error}</div>}

        <motion.div
          className="relative rounded-2xl border border-white/[0.06] bg-white/[0.02] shadow-2xl backdrop-blur-2xl"
          initial={{ scale: 0.98, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
        >
          <AnimatePresence>
            {showCommandPalette && (
              <motion.div
                ref={commandPaletteRef}
                className="absolute inset-x-4 bottom-full z-50 mb-2 overflow-hidden rounded-lg border border-white/10 bg-black/90 shadow-lg backdrop-blur-xl"
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 6 }}
              >
                {SUGGESTIONS.map((suggestion, index) => (
                  <button
                    key={suggestion.text}
                    type="button"
                    onClick={() => selectSuggestion(index)}
                    className={cn(
                      "flex w-full items-center gap-2 px-3 py-2 text-right text-xs",
                      activeSuggestion === index ? "bg-white/10 text-white" : "text-white/70 hover:bg-white/5",
                    )}
                  >
                    <span className="text-white/50">{suggestion.icon}</span>
                    <span className="font-medium">{suggestion.label}</span>
                    <span className="text-white/35">{suggestion.description}</span>
                  </button>
                ))}
              </motion.div>
            )}
          </AnimatePresence>

          <div className="p-4">
            <Textarea
              ref={textareaRef}
              value={value}
              onChange={(event) => {
                setValue(event.target.value);
                adjustHeight();
              }}
              onKeyDown={handleKeyDown}
              onFocus={() => setInputFocused(true)}
              onBlur={() => setInputFocused(false)}
              placeholder="دربارهٔ بیمه یا بیمهٔ تکمیلی بپرسید…"
              containerClassName="w-full"
              showRing={false}
              className="min-h-[60px] w-full resize-none border-none bg-transparent px-4 py-3 text-sm text-white/90 placeholder:text-white/20 focus:outline-none"
              style={{ overflow: "hidden" }}
            />
          </div>

          <AnimatePresence>
            {documents.length > 0 && (
              <motion.div
                className="flex flex-wrap gap-2 px-4 pb-3"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
              >
                {documents.map((doc) => (
                  <div
                    key={doc.id}
                    className="flex max-w-full items-center gap-2 rounded-lg bg-white/[0.04] px-3 py-1.5 text-xs text-white/70"
                  >
                    <span className="truncate">{doc.filename}</span>
                    <span className="text-white/30">{doc.chunks}</span>
                    <button
                      type="button"
                      onClick={() => void removeDocument(doc.id)}
                      className="text-white/40 hover:text-white"
                      aria-label="حذف"
                    >
                      <XIcon className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </motion.div>
            )}
          </AnimatePresence>

          <div className="flex items-center justify-between gap-4 border-t border-white/[0.05] p-4">
            <div className="flex items-center gap-2">
              <input
                ref={fileRef}
                type="file"
                className="hidden"
                multiple
                accept=".md,.markdown,.txt,.pdf,text/plain,application/pdf"
                onChange={(event) => {
                  void uploadFiles(event.target.files);
                  event.target.value = "";
                }}
              />
              <motion.button
                type="button"
                onClick={() => fileRef.current?.click()}
                whileTap={{ scale: 0.94 }}
                className="rounded-lg p-2 text-white/40 transition hover:text-white/90"
                aria-label="پیوست دانش"
              >
                <Paperclip className="h-4 w-4" />
              </motion.button>
              <motion.button
                type="button"
                data-command-button
                onClick={() => setShowCommandPalette((open) => !open)}
                whileTap={{ scale: 0.94 }}
                className={cn(
                  "rounded-lg p-2 text-white/40 transition hover:text-white/90",
                  showCommandPalette && "bg-white/10 text-white/90",
                )}
                aria-label="سؤال‌های آماده"
              >
                <Command className="h-4 w-4" />
              </motion.button>
            </div>
            <motion.button
              type="button"
              onClick={() => void handleSendMessage()}
              whileHover={{ scale: 1.01 }}
              whileTap={{ scale: 0.98 }}
              disabled={isTyping || !value.trim()}
              className={cn(
                "flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition",
                value.trim() ? "bg-white text-[#0A0A0B] shadow-lg shadow-white/10" : "bg-white/[0.05] text-white/40",
              )}
            >
              {isTyping ? <LoaderIcon className="h-4 w-4 animate-spin" /> : <SendIcon className="h-4 w-4" />}
              <span>ارسال</span>
            </motion.button>
          </div>
        </motion.div>

        {messages.length === 0 && (
          <div className="mt-4 flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((suggestion, index) => (
              <motion.button
                key={suggestion.text}
                type="button"
                onClick={() => selectSuggestion(index)}
                className="flex items-center gap-2 rounded-lg border border-white/[0.05] bg-white/[0.02] px-3 py-2 text-sm text-white/60 transition hover:bg-white/[0.05] hover:text-white/90"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: index * 0.06 }}
              >
                {suggestion.icon}
                <span>{suggestion.label}</span>
              </motion.button>
            ))}
          </div>
        )}
      </div>

      {inputFocused && (
        <motion.div
          className="pointer-events-none fixed z-0 h-[50rem] w-[50rem] rounded-full bg-gradient-to-r from-violet-500 via-fuchsia-500 to-indigo-500 opacity-[0.035] blur-[96px]"
          animate={{ x: mousePosition.x - 400, y: mousePosition.y - 400 }}
          transition={{ type: "spring", damping: 25, stiffness: 150, mass: 0.5 }}
        />
      )}
    </div>
  );
}

function TypingDots() {
  return (
    <div className="flex items-center">
      {[1, 2, 3].map((dot) => (
        <motion.div
          key={dot}
          className="mx-0.5 h-1.5 w-1.5 rounded-full bg-white/90"
          initial={{ opacity: 0.3 }}
          animate={{ opacity: [0.3, 0.9, 0.3], scale: [0.85, 1.1, 0.85] }}
          transition={{ duration: 1.2, repeat: Infinity, delay: dot * 0.15, ease: "easeInOut" }}
        />
      ))}
    </div>
  );
}
