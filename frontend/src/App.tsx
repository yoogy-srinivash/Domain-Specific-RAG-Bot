import React, { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Check,
  Copy,
  FileText,
  MessageSquare,
  Moon,
  RefreshCw,
  Send,
  Settings as SettingsIcon,
  ShieldCheck,
  Sun,
  Trash2,
  Upload,
} from "lucide-react";
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  fetchMetrics,
  reindexDocuments,
  streamQuery,
  uploadDocument,
} from "./api";
import type {
  ChatMessage,
  DocumentSummary,
  HealthStatus,
  MetricsResponse,
  ReferenceItem,
  RetrievalMode,
} from "./types";

type Tab = "chat" | "documents" | "evaluation" | "settings";

const fmt = (val: number | null | undefined, digits = 3) =>
  val === null || val === undefined ? "N/A" : val.toFixed(digits);

const VERIFY_LABELS: Record<string, { label: string; cls: string }> = {
  verified: { label: "Verified", cls: "text-emerald-700 dark:text-emerald-400" },
  partially_supported: { label: "Partially supported", cls: "text-amber-700 dark:text-amber-400" },
  unsupported: { label: "Unsupported", cls: "text-red-700 dark:text-red-400" },
  unverified: { label: "Not verified", cls: "text-stone-500 dark:text-zinc-400" },
  abstained: { label: "Abstained", cls: "text-stone-500 dark:text-zinc-400" },
};

const REFUSAL_LABELS: Record<string, string> = {
  no_documents_indexed: "No documents uploaded",
  no_relevant_evidence: "No matching content found",
  insufficient_evidence: "Not enough info in documents",
  unsupported_claims: "Answer lacked document support",
  model_inference_failure: "Model unavailable",
};

const fmtSec = (ms?: number) => (ms === undefined || ms === null ? "—" : `${(ms / 1000).toFixed(1)}s`);

const scoringLabel = (ev: { scoring_method?: string; is_calibrated_probability: boolean }) =>
  ev.scoring_method === "calibrated_lr_v2"
    ? "Calibrated Evidence (LR)"
    : ev.scoring_method === "logistic_regression_v2"
    ? "Evidence (LR)"
    : ev.is_calibrated_probability
    ? "Calibrated Evidence"
    : "Heuristic Evidence";

export default function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [dark, setDark] = useState(false);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [selectedRef, setSelectedRef] = useState<ReferenceItem | null>(null);
  const [activeRefs, setActiveRefs] = useState<ReferenceItem[]>([]);

  const [uploadStatus, setUploadStatus] = useState<string>("");
  const [uploading, setUploading] = useState(false);

  // Configurable settings
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rerank");
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [finalTopK, setFinalTopK] = useState<number>(5);
  const [rrfK, setRrfK] = useState<number>(60);
  const [enableGate, setEnableGate] = useState<boolean>(true);
  const [enableVerification, setEnableVerification] = useState<boolean>(true);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const refreshData = async () => {
    try {
      const [h, d, m] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchDocuments().catch(() => []),
        fetchMetrics().catch(() => null),
      ]);
      if (h) {
        setHealth(h);
        if (!selectedModel && h.default_model) setSelectedModel(h.default_model);
      }
      setDocuments(d);
      if (m) setMetrics(m);
    } catch {
      // ignore transient errors
    }
  };

  useEffect(() => {
    refreshData();
  }, []);

  const handleSend = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = input.trim();
    if (!q || loading) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: q,
    };
    const botId = `a-${Date.now()}`;
    const botMsg: ChatMessage = {
      id: botId,
      role: "assistant",
      content: "",
    };

    setInput("");
    setMessages((prev) => [...prev, userMsg, botMsg]);
    setLoading(true);
    setSelectedRef(null);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamQuery({
        question: q,
        retrieval_mode: retrievalMode,
        model: selectedModel || undefined,
        final_top_k: finalTopK,
        rrf_k: rrfK,
        enable_evidence_gate: enableGate,
        enable_verification: enableVerification,
        signal: controller.signal,
        onToken: (tok) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === botId ? { ...m, content: m.content + tok } : m
            )
          );
        },
        onDone: (payload) => {
          const refs: ReferenceItem[] = payload.references || [];
          setActiveRefs(refs);
          if (refs.length > 0) setSelectedRef(refs[0]);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === botId
                ? {
                    ...m,
                    content: payload.final_answer || m.content,
                    abstained: payload.abstained,
                    refusal_reason: payload.refusal_reason,
                    evidence: payload.evidence,
                    verification: payload.verification,
                    references: refs,
                    latency: payload.latency,
                    retrieval_mode: retrievalMode,
                    model_name: selectedModel || health?.default_model,
                  }
                : m
            )
          );
        },
      });
    } catch (err: any) {
      if (err?.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId
              ? { ...m, content: m.content ? `${m.content}\n\n*(Stopped)*` : "Generation stopped." }
              : m
          )
        );
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId
              ? {
                  ...m,
                  content: `Request failed: ${err?.message || "Backend unreachable"}`,
                  abstained: true,
                }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setLoading(false);
    }
  };

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setUploadStatus("Uploading and indexing...");
    try {
      for (const file of Array.from(files)) {
        const res = await uploadDocument(file);
        setUploadStatus(
          `${res.source}: ${res.status} (${res.chunks_indexed || 0} chunks)`
        );
      }
      await refreshData();
    } catch (err: any) {
      setUploadStatus(`Error: ${err?.message || "Upload failed"}`);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: string) => {
    await deleteDocument(docId);
    await refreshData();
  };

  const handleReindex = async () => {
    setUploading(true);
    setUploadStatus("Reindexing all documents...");
    try {
      const res = await reindexDocuments();
      setUploadStatus(`Reindexed ${res.chunks_indexed || 0} chunks across ${res.files_processed || 0} files.`);
      await refreshData();
    } catch (err: any) {
      setUploadStatus(`Reindex failed: ${err?.message}`);
    } finally {
      setUploading(false);
    }
  };

  const copyText = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const renderInline = (text: string, refs?: ReferenceItem[]) => {
    // Handle bold (**text**), inline code (`code`), and clickable citations ([1])
    const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g);
    return tokens.map((tok, idx) => {
      if (tok.startsWith("**") && tok.endsWith("**")) {
        return <strong key={idx} className="font-semibold">{tok.slice(2, -2)}</strong>;
      }
      if (tok.startsWith("`") && tok.endsWith("`")) {
        return (
          <code key={idx} className="rounded bg-stone-100 dark:bg-zinc-800 px-1 py-0.5 text-[12px] font-mono">
            {tok.slice(1, -1)}
          </code>
        );
      }
      const match = tok.match(/^\[(\d+)\]$/);
      if (match) {
        const num = parseInt(match[1], 10);
        const found = refs?.find((r) => r.index === num);
        return (
          <button
            key={idx}
            type="button"
            onClick={() => found && setSelectedRef(found)}
            className="mx-0.5 inline-flex items-center rounded-full border border-teal-600/30 bg-teal-50 px-1.5 py-0 text-[11px] font-medium text-teal-800 hover:bg-teal-100 dark:border-teal-400/30 dark:bg-teal-950/60 dark:text-teal-300 align-baseline"
            title={found ? `${found.source} (p.${found.page})` : `Source ${num}`}
          >
            {num}
          </button>
        );
      }
      return <span key={idx}>{tok}</span>;
    });
  };

  const renderMarkdownWithCitations = (text: string, refs?: ReferenceItem[]) => {
    if (!text) return null;
    const lines = text.split("\n");
    const blocks: React.ReactNode[] = [];
    let listItems: string[] = [];
    let listType: "ul" | "ol" | null = null;

    const flushList = (key: number) => {
      if (!listType || listItems.length === 0) return;
      if (listType === "ul") {
        blocks.push(
          <ul key={`list-${key}`} className="list-disc pl-5 space-y-1 my-1.5">
            {listItems.map((it, i) => <li key={i}>{renderInline(it, refs)}</li>)}
          </ul>
        );
      } else {
        blocks.push(
          <ol key={`list-${key}`} className="list-decimal pl-5 space-y-1 my-1.5">
            {listItems.map((it, i) => <li key={i}>{renderInline(it, refs)}</li>)}
          </ol>
        );
      }
      listItems = [];
      listType = null;
    };

    lines.forEach((raw, idx) => {
      const line = raw.trim();
      if (!line) {
        flushList(idx);
        return;
      }
      if (line.startsWith("### ")) {
        flushList(idx);
        blocks.push(<h4 key={idx} className="text-sm font-semibold mt-2.5 mb-1">{renderInline(line.slice(4), refs)}</h4>);
      } else if (line.startsWith("## ")) {
        flushList(idx);
        blocks.push(<h3 key={idx} className="text-sm font-semibold mt-3 mb-1">{renderInline(line.slice(3), refs)}</h3>);
      } else if (line.startsWith("# ")) {
        flushList(idx);
        blocks.push(<h3 key={idx} className="text-[15px] font-semibold mt-3 mb-1">{renderInline(line.slice(2), refs)}</h3>);
      } else if (/^[-*•]\s+/.test(line)) {
        if (listType !== "ul") {
          flushList(idx);
          listType = "ul";
        }
        listItems.push(line.replace(/^[-*•]\s+/, ""));
      } else if (/^\d+\.\s+/.test(line)) {
        if (listType !== "ol") {
          flushList(idx);
          listType = "ol";
        }
        listItems.push(line.replace(/^\d+\.\s+/, ""));
      } else {
        flushList(idx);
        blocks.push(<p key={idx} className="my-1.5 leading-relaxed">{renderInline(line, refs)}</p>);
      }
    });
    flushList(lines.length);
    return <div className="space-y-0.5">{blocks}</div>;
  };

  return (
    <div className="min-h-screen flex flex-col bg-stone-50 text-stone-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* Header */}
      <header className="min-h-14 py-2 border-b border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <ShieldCheck className="w-5 h-5 text-teal-700 dark:text-teal-400" />
          <div>
            <h1 className="text-sm font-semibold tracking-tight">
              Domain-Specific Hybrid RAG
            </h1>
            <p className="text-[11px] text-stone-500 dark:text-zinc-400">
              Dense + BM25 + RRF · Cross-Encoder · Evidence Gate · Citation Verification
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1">
          {[
            { id: "chat", label: "Chat", icon: MessageSquare },
            { id: "documents", label: "Documents", icon: BookOpen },
            { id: "evaluation", label: "Evaluation", icon: BarChart3 },
            { id: "settings", label: "Settings", icon: SettingsIcon },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as Tab)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-colors ${
                tab === id
                  ? "bg-stone-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                  : "text-stone-600 hover:bg-stone-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
          <button
            onClick={() => setDark((d) => !d)}
            className="ml-2 p-1.5 rounded-md border border-stone-200 dark:border-zinc-700 text-stone-600 dark:text-zinc-300 hover:bg-stone-100 dark:hover:bg-zinc-800"
            title="Toggle theme"
          >
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </nav>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex overflow-hidden">
        {tab === "chat" && (
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 overflow-hidden">
            {/* Chat Column */}
            <section className="lg:col-span-8 flex flex-col border-r border-stone-200 dark:border-zinc-800 overflow-hidden">
              <div className="flex-1 overflow-y-auto p-6 space-y-5">
                {messages.length === 0 && (
                  <div className="max-w-xl mx-auto mt-16 text-center space-y-2">
                    <h2 className="text-lg font-medium text-stone-800 dark:text-zinc-200">
                      Ask grounded questions over your indexed corpus
                    </h2>
                    <p className="text-sm text-stone-500 dark:text-zinc-400">
                      Mode: <span className="font-mono">{retrievalMode}</span> ·{" "}
                      {health?.index?.chroma_count ?? 0} chunks indexed · Ollama{" "}
                      {health?.ollama_available ? "online" : "offline"}
                    </p>
                  </div>
                )}

                {messages.map((m) => (
                  <div
                    key={m.id}
                    className={`max-w-3xl ${
                      m.role === "user" ? "ml-auto" : "mr-auto"
                    }`}
                  >
                    <div
                      className={`rounded-lg border px-4 py-3 text-sm leading-relaxed ${
                        m.role === "user"
                          ? "bg-stone-900 text-white border-stone-900 dark:bg-zinc-100 dark:text-zinc-900 whitespace-pre-wrap"
                          : "bg-white border-stone-200 dark:bg-zinc-900 dark:border-zinc-800"
                      }`}
                    >
                      {m.role === "assistant"
                        ? renderMarkdownWithCitations(m.content || (loading ? "Thinking..." : ""), m.references)
                        : m.content}

                      {m.role === "assistant" && m.references && m.references.length > 0 && (
                        <div className="mt-3 pt-2.5 border-t border-stone-100 dark:border-zinc-800">
                          <div className="text-[11px] font-medium text-stone-500 dark:text-zinc-400 mb-1">
                            References
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {m.references.map((ref) => (
                              <button
                                key={ref.chunk_id}
                                type="button"
                                onClick={() => setSelectedRef(ref)}
                                className="inline-flex items-center gap-1 rounded border border-stone-200 dark:border-zinc-700 bg-stone-50 dark:bg-zinc-800/60 px-2 py-0.5 text-[11px] text-stone-700 dark:text-zinc-300 hover:border-teal-600"
                              >
                                <span className="font-semibold text-teal-700 dark:text-teal-400">[{ref.index}]</span>
                                <span className="truncate max-w-[180px]">{ref.source}</span>
                                <span className="text-stone-400">p.{ref.page}</span>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>

                    {m.role === "assistant" && m.evidence && (
                      <div className="mt-1.5 px-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-3 text-[11px] text-stone-500 dark:text-zinc-400">
                          <span>
                            {scoringLabel(m.evidence)}:{" "}
                            <strong className="text-stone-700 dark:text-zinc-200">
                              {m.evidence.level} ({m.evidence.evidence_score.toFixed(2)})
                            </strong>
                          </span>
                          {m.verification && (
                            <span className={`font-medium ${VERIFY_LABELS[m.verification.status]?.cls || ""}`}>
                              {VERIFY_LABELS[m.verification.status]?.label || m.verification.status}
                            </span>
                          )}
                          {m.refusal_reason && m.refusal_reason !== "none" && (
                            <span className="text-stone-600 dark:text-zinc-300">
                              {REFUSAL_LABELS[m.refusal_reason] || m.refusal_reason}
                            </span>
                          )}
                          {m.latency?.total_ms !== undefined && (
                            <span>{fmtSec(m.latency.total_ms)}</span>
                          )}
                          <button
                            onClick={() => copyText(m.id, m.content)}
                            className="ml-auto inline-flex items-center gap-1 hover:text-stone-800 dark:hover:text-zinc-200"
                          >
                            {copiedId === m.id ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                            {copiedId === m.id ? "Copied" : "Copy"}
                          </button>
                        </div>

                        <details className="text-[11px] text-stone-500 dark:text-zinc-400">
                          <summary className="cursor-pointer select-none hover:text-stone-700 dark:hover:text-zinc-200">
                            Technical details
                          </summary>
                          <div className="mt-1 flex flex-wrap gap-3 font-mono text-[10px] rounded border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2.5 py-1.5">
                            <span>mode:{m.retrieval_mode || retrievalMode}</span>
                            <span>scorer:{m.evidence.scoring_method || "heuristic"}</span>
                            <span>model:{m.model_name || selectedModel}</span>
                            {m.latency?.retrieval_ms !== undefined && <span>ret:{fmtSec(m.latency.retrieval_ms)}</span>}
                            {m.latency?.reranking_ms !== undefined && <span>rerank:{fmtSec(m.latency.reranking_ms)}</span>}
                            {m.latency?.generation_ms !== undefined && <span>gen:{fmtSec(m.latency.generation_ms)}</span>}
                            {m.latency?.verification_ms !== undefined && <span>verify:{fmtSec(m.latency.verification_ms)}</span>}
                            {m.verification && (
                              <span>claims:{m.verification.total_claims - m.verification.unsupported_claim_count}/{m.verification.total_claims}</span>
                            )}
                          </div>
                        </details>
                      </div>
                    )}
                  </div>
                ))}
              </div>

              <form
                onSubmit={handleSend}
                className="p-4 border-t border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 flex gap-2"
              >
                <input
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask a question about the indexed documents..."
                  className="flex-1 rounded-md border border-stone-300 dark:border-zinc-700 bg-transparent px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-teal-600"
                />
                {messages.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setMessages([]);
                      setActiveRefs([]);
                      setSelectedRef(null);
                    }}
                    className="px-3 py-2 rounded-md border border-stone-300 dark:border-zinc-700 text-xs text-stone-600 dark:text-zinc-300 hover:bg-stone-100 dark:hover:bg-zinc-800"
                  >
                    Clear
                  </button>
                )}
                {loading ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="px-4 py-2 rounded-md bg-red-700 hover:bg-red-800 text-white text-sm font-medium"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-md bg-teal-700 hover:bg-teal-800 text-white text-sm font-medium inline-flex items-center gap-1.5"
                  >
                    <Send className="w-4 h-4" />
                    Send
                  </button>
                )}
              </form>
            </section>

            {/* Evidence Inspector Panel */}
            <aside className="lg:col-span-4 overflow-y-auto p-5 bg-stone-50 dark:bg-zinc-950 space-y-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-500 dark:text-zinc-400">
                Evidence Inspector
              </h3>
              {activeRefs.length === 0 ? (
                <p className="text-xs text-stone-500 dark:text-zinc-500">
                  Cited source excerpts and retrieval scores will appear here after asking a question.
                </p>
              ) : (
                <div className="space-y-3">
                  {activeRefs.map((ref) => {
                    const active = selectedRef?.index === ref.index;
                    return (
                      <div
                        key={ref.chunk_id}
                        onClick={() => setSelectedRef(ref)}
                        className={`cursor-pointer rounded-md border p-3 text-xs space-y-1.5 transition-colors ${
                          active
                            ? "border-teal-600 bg-white dark:bg-zinc-900"
                            : "border-stone-200 dark:border-zinc-800 bg-white/70 dark:bg-zinc-900/60"
                        }`}
                      >
                        <div className="flex items-center justify-between font-medium">
                          <span className="truncate">
                            [{ref.index}] {ref.source}
                          </span>
                          <span className="text-stone-500">p.{ref.page}</span>
                        </div>
                        {ref.section_heading && (
                          <div className="text-[11px] text-stone-500 truncate">
                            {ref.section_heading}
                          </div>
                        )}
                        <p className="text-stone-700 dark:text-zinc-300 leading-relaxed">
                          {ref.excerpt}
                        </p>
                        <div className="flex flex-wrap gap-2 pt-1 font-mono text-[10px] text-stone-500">
                          {ref.dense_score != null && <span>dense:{ref.dense_score.toFixed(3)}</span>}
                          {ref.bm25_score != null && <span>bm25:{ref.bm25_score.toFixed(2)}</span>}
                          {ref.rrf_score != null && <span>rrf:{ref.rrf_score.toFixed(4)}</span>}
                          {ref.reranker_score != null && (
                            <span>logit:{ref.reranker_score.toFixed(2)}</span>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </aside>
          </div>
        )}

        {tab === "documents" && (
          <div className="flex-1 overflow-y-auto p-6 max-w-5xl mx-auto w-full space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-base font-semibold">Document Management</h2>
                <p className="text-xs text-stone-500 dark:text-zinc-400">
                  Upload PDF, TXT, or Markdown files. Duplicate hashes are skipped automatically.
                </p>
              </div>
              <button
                onClick={handleReindex}
                disabled={uploading}
                className="px-3 py-1.5 rounded-md border border-stone-300 dark:border-zinc-700 text-xs inline-flex items-center gap-1.5 hover:bg-stone-100 dark:hover:bg-zinc-800"
              >
                <RefreshCw className="w-3.5 h-3.5" /> Reindex All
              </button>
            </div>

            <div
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleUploadFiles(e.dataTransfer.files);
              }}
              className="border border-dashed border-stone-300 dark:border-zinc-700 rounded-lg p-8 text-center cursor-pointer hover:border-teal-600 transition-colors bg-white dark:bg-zinc-900"
            >
              <Upload className="w-5 h-5 mx-auto text-stone-400 mb-2" />
              <p className="text-sm font-medium">Drop PDF, TXT, or MD files here or click to browse</p>
              {uploadStatus && (
                <p className="mt-2 text-xs text-teal-700 dark:text-teal-400 font-mono">
                  {uploadStatus}
                </p>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.txt,.md"
                multiple
                className="hidden"
                onChange={(e) => handleUploadFiles(e.target.files)}
              />
            </div>

            <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-stone-200 dark:border-zinc-800 text-stone-500">
                  <tr>
                    <th className="p-3 font-medium">Document</th>
                    <th className="p-3 font-medium">Pages</th>
                    <th className="p-3 font-medium">Chunks</th>
                    <th className="p-3 font-medium">Hash</th>
                    <th className="p-3 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-100 dark:divide-zinc-800">
                  {documents.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="p-6 text-center text-stone-500">
                        No documents indexed yet.
                      </td>
                    </tr>
                  ) : (
                    documents.map((d) => (
                      <tr key={d.document_id}>
                        <td className="p-3 font-medium flex items-center gap-2">
                          <FileText className="w-3.5 h-3.5 text-stone-400" />
                          {d.source}
                        </td>
                        <td className="p-3">{d.page_count}</td>
                        <td className="p-3">{d.chunk_count}</td>
                        <td className="p-3 font-mono text-stone-500">
                          {d.content_hash ? d.content_hash.slice(0, 10) : "legacy"}
                        </td>
                        <td className="p-3 text-right">
                          <button
                            onClick={() => handleDelete(d.source)}
                            className="p-1 text-stone-400 hover:text-red-600"
                            title="Delete document"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "evaluation" && (
          <div className="flex-1 overflow-y-auto p-6 max-w-6xl mx-auto w-full space-y-6">
            <div>
              <h2 className="text-base font-semibold">Evaluation Dashboard</h2>
              <p className="text-xs text-stone-500 dark:text-zinc-400">
                Active benchmark: <strong className="font-mono">{metrics?.active_version || "N/A"}</strong>. Displays measured outputs from the backend metrics API.
              </p>
            </div>

            {!metrics?.available ? (
              <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-8 text-center text-sm text-stone-500">
                No benchmark results found yet. Run{" "}
                <code className="font-mono">python -m app.evaluation.run_evaluation --split test</code>{" "}
                to generate real metrics.
              </div>
            ) : (
              <>
                {/* Active Benchmark v2 Section */}
                {(metrics.v2_optimization || metrics.v2_calibration) && (
                  <div className="space-y-5">
                    <div className="flex flex-wrap items-center gap-3">
                      <span className="inline-flex items-center rounded-full bg-teal-50 dark:bg-teal-950/60 border border-teal-600/30 px-2.5 py-0.5 text-[11px] font-medium text-teal-800 dark:text-teal-300">
                        Active: benchmark_v2
                      </span>
                      <span className="text-xs text-stone-500">
                        Synthetic benchmark (200/200 unique, 0 dev/test leaks) — model &amp; threshold selection strictly on dev split.
                      </span>
                    </div>

                    {metrics.v2_optimization && (
                      <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-600 dark:text-zinc-300">
                            Retrieval Optimization (Selected on dev: <span className="font-mono text-teal-700 dark:text-teal-400">{metrics.v2_optimization.selected_on_dev}</span>)
                          </h3>
                          <span className="text-[11px] text-stone-500">
                            dev n={metrics.v2_optimization.dev_answerable_n} · held-out test n={metrics.v2_optimization.test_answerable_n}
                          </span>
                        </div>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs text-left">
                            <thead className="border-b border-stone-200 dark:border-zinc-800 text-stone-500">
                              <tr>
                                <th className="p-2 font-medium">Held-out Test Config</th>
                                <th className="p-2 font-medium text-right">Recall@1</th>
                                <th className="p-2 font-medium text-right">Recall@3</th>
                                <th className="p-2 font-medium text-right">Recall@5</th>
                                <th className="p-2 font-medium text-right">Recall@10</th>
                                <th className="p-2 font-medium text-right">MRR@10</th>
                                <th className="p-2 font-medium text-right">nDCG@10</th>
                                <th className="p-2 font-medium text-right">p50 (ms)</th>
                                <th className="p-2 font-medium text-right">p95 (ms)</th>
                              </tr>
                            </thead>
                            <tbody className="font-mono">
                              <tr>
                                <td className="p-2 font-sans font-medium">{metrics.v2_optimization.held_out_test_winner.config_name}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["recall@1"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["recall@3"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["recall@5"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["recall@10"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["mrr@10"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.retrieval_metrics["ndcg@10"])}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.latency_p50_ms, 1)}</td>
                                <td className="p-2 text-right">{fmt(metrics.v2_optimization.held_out_test_winner.latency_p95_ms, 1)}</td>
                              </tr>
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {metrics.v2_calibration && (
                      <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-600 dark:text-zinc-300">
                            Evidence Gate Calibration (Held-Out Test n={metrics.v2_calibration.test_n})
                          </h3>
                          {metrics.v2_calibration.selected_model && (
                            <span className="text-[11px] text-teal-700 dark:text-teal-400 font-mono">
                              Deployed: {metrics.v2_calibration.selected_model} (t={metrics.v2_calibration.selected_threshold})
                            </span>
                          )}
                        </div>
                        {metrics.v2_calibration.selection_rationale && (
                          <p className="text-[11px] text-stone-500 dark:text-zinc-400">
                            {metrics.v2_calibration.selection_rationale}
                          </p>
                        )}
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs text-left">
                            <thead className="border-b border-stone-200 dark:border-zinc-800 text-stone-500">
                              <tr>
                                <th className="p-2 font-medium">Method</th>
                                <th className="p-2 font-medium text-right">Threshold</th>
                                <th className="p-2 font-medium text-right">Correct Refusal</th>
                                <th className="p-2 font-medium text-right">False Refusal</th>
                                <th className="p-2 font-medium text-right">Precision</th>
                                <th className="p-2 font-medium text-right">Recall</th>
                                <th className="p-2 font-medium text-right">Ans. F1</th>
                                <th className="p-2 font-medium text-right">Brier</th>
                                <th className="p-2 font-medium text-right">AP</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-stone-100 dark:divide-zinc-800 font-mono">
                              {Object.entries(metrics.v2_calibration.held_out_test_results).map(([name, row]) => {
                                const isDeployed =
                                  metrics.v2_calibration?.selected_model === "logistic_regression"
                                    ? name === "logistic_regression_dev_tuned"
                                    : name === "calibrated_lr_dev_tuned";
                                return (
                                  <tr key={name} className={isDeployed ? "bg-teal-50/50 dark:bg-teal-950/30" : ""}>
                                    <td className="p-2 font-sans font-medium">
                                      {name}
                                      {isDeployed && (
                                        <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-teal-700 text-white">
                                          deployed
                                        </span>
                                      )}
                                    </td>
                                    <td className="p-2 text-right">{fmt(row.threshold, 3)}</td>
                                    <td className="p-2 text-right">{fmt(row.correct_refusal_rate)}</td>
                                    <td className="p-2 text-right">{fmt(row.false_refusal_rate)}</td>
                                    <td className="p-2 text-right">{fmt(row.answerability_precision)}</td>
                                    <td className="p-2 text-right">{fmt(row.answerability_recall)}</td>
                                    <td className="p-2 text-right">{fmt(row.answerability_f1)}</td>
                                    <td className="p-2 text-right">{fmt(row.brier_score, 4)}</td>
                                    <td className="p-2 text-right">{fmt(row.average_precision, 4)}</td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Historical Benchmark v1 Section (clearly separated) */}
                {metrics.ablation && (
                  <details className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-4 space-y-4">
                    <summary className="cursor-pointer select-none text-xs font-semibold uppercase tracking-wider text-stone-500">
                      Historical Baseline — {metrics.ablation.dataset_version} (superseded; split={metrics.ablation.dataset_split}, n={metrics.ablation.n_questions})
                    </summary>
                    <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-400">
                      Preserved for audit history only. <code>benchmark_v1</code> contained 26 duplicate questions and 18 dev/test exact leaks; use <code>benchmark_v2</code> above for current decisions.
                    </p>
                    <div className="mt-3 overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="border-b border-stone-200 dark:border-zinc-800 text-stone-500">
                          <tr>
                            <th className="p-2 font-medium">Mode</th>
                            <th className="p-2 font-medium text-right">Recall@1</th>
                            <th className="p-2 font-medium text-right">Recall@5</th>
                            <th className="p-2 font-medium text-right">MRR@10</th>
                            <th className="p-2 font-medium text-right">nDCG@10</th>
                            <th className="p-2 font-medium text-right">Correct Refusal</th>
                            <th className="p-2 font-medium text-right">False Refusal</th>
                            <th className="p-2 font-medium text-right">p50 (ms)</th>
                            <th className="p-2 font-medium text-right">p95 (ms)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-stone-100 dark:divide-zinc-800 font-mono">
                          {metrics.ablation.modes.map((m) => (
                            <tr key={m.mode}>
                              <td className="p-2 font-sans font-medium">{m.mode}</td>
                              <td className="p-2 text-right">{fmt(m.retrieval_metrics["recall@1"])}</td>
                              <td className="p-2 text-right">{fmt(m.retrieval_metrics["recall@5"])}</td>
                              <td className="p-2 text-right">{fmt(m.retrieval_metrics["mrr@10"])}</td>
                              <td className="p-2 text-right">{fmt(m.retrieval_metrics["ndcg@10"])}</td>
                              <td className="p-2 text-right">{fmt(m.refusal_metrics["correct_refusal_rate"])}</td>
                              <td className="p-2 text-right">{fmt(m.refusal_metrics["false_refusal_rate"])}</td>
                              <td className="p-2 text-right">{fmt(m.latency_ms["total_p50"], 1)}</td>
                              <td className="p-2 text-right">{fmt(m.latency_ms["total_p95"], 1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {metrics.errors.length > 0 && (
                      <div className="mt-4 space-y-2">
                        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-stone-500">
                          Historical v1 Sample Failed Questions ({metrics.errors.length} shown)
                        </h4>
                        <div className="rounded border border-stone-200 dark:border-zinc-800 divide-y divide-stone-100 dark:divide-zinc-800 max-h-64 overflow-y-auto">
                          {metrics.errors.slice(0, 25).map((err, i) => (
                            <div key={i} className="p-2.5 text-xs flex items-start justify-between gap-4">
                              <div>
                                <span className="font-mono text-stone-500 mr-2">
                                  {err.question_id} [{err.mode}]
                                </span>
                                <span>{err.question}</span>
                              </div>
                              <span className="shrink-0 font-mono text-[10px] px-1.5 py-0.5 rounded bg-stone-100 dark:bg-zinc-800 text-stone-600 dark:text-zinc-300">
                                {err.failure_type}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </details>
                )}
              </>
            )}
          </div>
        )}

        {tab === "settings" && (
          <div className="flex-1 overflow-y-auto p-6 max-w-2xl mx-auto w-full space-y-5">
            <h2 className="text-base font-semibold">Pipeline Settings</h2>

            <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-5 space-y-4 text-sm">
              <label className="block space-y-1">
                <span className="text-xs font-medium text-stone-500">Retrieval Mode</span>
                <select
                  value={retrievalMode}
                  onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                  className="w-full rounded-md border border-stone-300 dark:border-zinc-700 bg-transparent px-3 py-2 text-sm"
                >
                  <option value="hybrid_rerank">Hybrid (Dense + BM25 + RRF) + Cross-Encoder</option>
                  <option value="hybrid">Hybrid (Dense + BM25 + RRF)</option>
                  <option value="dense_rerank">Dense + Cross-Encoder</option>
                  <option value="dense">Dense Only</option>
                  <option value="bm25">BM25 Only</option>
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-stone-500">Ollama Model</span>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="w-full rounded-md border border-stone-300 dark:border-zinc-700 bg-transparent px-3 py-2 text-sm"
                >
                  {(health?.installed_models?.length
                    ? health.installed_models
                    : [health?.default_model || "phi3:mini"]
                  ).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-2 gap-4">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-stone-500">Final Context Chunks ({finalTopK})</span>
                  <input
                    type="range"
                    min={1}
                    max={10}
                    value={finalTopK}
                    onChange={(e) => setFinalTopK(Number(e.target.value))}
                    className="w-full"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-stone-500">RRF Constant k ({rrfK})</span>
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={rrfK}
                    onChange={(e) => setRrfK(Number(e.target.value) || 60)}
                    className="w-full rounded-md border border-stone-300 dark:border-zinc-700 bg-transparent px-2 py-1 text-sm"
                  />
                </label>
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-stone-100 dark:border-zinc-800">
                <span className="text-xs">Enable Pre-Generation Evidence Gate</span>
                <input
                  type="checkbox"
                  checked={enableGate}
                  onChange={(e) => setEnableGate(e.target.checked)}
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-xs">Enable Claim-Level Citation Verification</span>
                <input
                  type="checkbox"
                  checked={enableVerification}
                  onChange={(e) => setEnableVerification(e.target.checked)}
                />
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
