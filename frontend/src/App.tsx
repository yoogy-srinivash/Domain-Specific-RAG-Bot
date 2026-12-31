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

    try {
      await streamQuery({
        question: q,
        retrieval_mode: retrievalMode,
        model: selectedModel || undefined,
        final_top_k: finalTopK,
        rrf_k: rrfK,
        enable_evidence_gate: enableGate,
        enable_verification: enableVerification,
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
    } finally {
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

  const renderWithCitations = (text: string, refs?: ReferenceItem[]) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (!match) return <span key={idx}>{part}</span>;
      const num = parseInt(match[1], 10);
      const found = refs?.find((r) => r.index === num);
      return (
        <button
          key={idx}
          onClick={() => found && setSelectedRef(found)}
          className="mx-0.5 inline-flex items-center rounded border border-teal-600/30 bg-teal-50 px-1.5 py-0 text-xs font-medium text-teal-800 hover:bg-teal-100 dark:border-teal-400/30 dark:bg-teal-950/60 dark:text-teal-300"
          title={found ? `${found.source} (p.${found.page})` : `Citation ${num}`}
        >
          {part}
        </button>
      );
    });
  };

  return (
    <div className="min-h-screen flex flex-col bg-stone-50 text-stone-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* Header */}
      <header className="h-14 border-b border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-4 flex items-center justify-between">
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
                      className={`rounded-lg border px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                        m.role === "user"
                          ? "bg-stone-900 text-white border-stone-900 dark:bg-zinc-100 dark:text-zinc-900"
                          : "bg-white border-stone-200 dark:bg-zinc-900 dark:border-zinc-800"
                      }`}
                    >
                      {m.role === "assistant"
                        ? renderWithCitations(m.content || (loading ? "Thinking..." : ""), m.references)
                        : m.content}
                    </div>

                    {m.role === "assistant" && m.evidence && (
                      <div className="mt-1.5 flex flex-wrap items-center gap-3 text-[11px] text-stone-500 dark:text-zinc-400 px-1">
                        <span>
                          {m.evidence.is_calibrated_probability ? "Calibrated" : "Heuristic"} Evidence:{" "}
                          <strong className="text-stone-700 dark:text-zinc-200">
                            {m.evidence.level} ({m.evidence.evidence_score.toFixed(2)})
                          </strong>
                        </span>
                        {m.verification && (
                          <span>
                            Verification:{" "}
                            <strong className="font-mono">{m.verification.status}</strong>
                          </span>
                        )}
                        {m.refusal_reason && m.refusal_reason !== "none" && (
                          <span>
                            Refusal: <strong className="font-mono">{m.refusal_reason}</strong>
                          </span>
                        )}
                        {m.latency?.total_ms !== undefined && (
                          <span>{m.latency.total_ms.toFixed(0)} ms</span>
                        )}
                        <button
                          onClick={() => copyText(m.id, m.content)}
                          className="ml-auto inline-flex items-center gap-1 hover:text-stone-800 dark:hover:text-zinc-200"
                        >
                          {copiedId === m.id ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                          {copiedId === m.id ? "Copied" : "Copy"}
                        </button>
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
                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2 rounded-md bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white text-sm font-medium inline-flex items-center gap-1.5"
                >
                  <Send className="w-4 h-4" />
                  Send
                </button>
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
                Displays actual measured outputs from <code>data/benchmark/results/ablation_results.json</code>.
              </p>
            </div>

            {!metrics?.available || !metrics.ablation ? (
              <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-8 text-center text-sm text-stone-500">
                No benchmark results found yet. Run{" "}
                <code className="font-mono">python -m app.evaluation.run_evaluation --split test</code>{" "}
                to generate real metrics.
              </div>
            ) : (
              <>
                <div className="text-xs text-stone-500 flex flex-wrap gap-4">
                  <span>Dataset: <strong>{metrics.ablation.dataset_version}</strong></span>
                  <span>Split: <strong>{metrics.ablation.dataset_split}</strong> (n={metrics.ablation.n_questions})</span>
                  <span>Review status: <code className="font-mono">{metrics.ablation.review_status}</code></span>
                </div>

                <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="border-b border-stone-200 dark:border-zinc-800 text-stone-500">
                      <tr>
                        <th className="p-3 font-medium">Mode</th>
                        <th className="p-3 font-medium text-right">Recall@1</th>
                        <th className="p-3 font-medium text-right">Recall@5</th>
                        <th className="p-3 font-medium text-right">MRR@10</th>
                        <th className="p-3 font-medium text-right">nDCG@10</th>
                        <th className="p-3 font-medium text-right">Correct Refusal</th>
                        <th className="p-3 font-medium text-right">False Refusal</th>
                        <th className="p-3 font-medium text-right">p50 (ms)</th>
                        <th className="p-3 font-medium text-right">p95 (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-100 dark:divide-zinc-800 font-mono">
                      {metrics.ablation.modes.map((m) => (
                        <tr key={m.mode}>
                          <td className="p-3 font-sans font-medium">{m.mode}</td>
                          <td className="p-3 text-right">{fmt(m.retrieval_metrics["recall@1"])}</td>
                          <td className="p-3 text-right">{fmt(m.retrieval_metrics["recall@5"])}</td>
                          <td className="p-3 text-right">{fmt(m.retrieval_metrics["mrr@10"])}</td>
                          <td className="p-3 text-right">{fmt(m.retrieval_metrics["ndcg@10"])}</td>
                          <td className="p-3 text-right">{fmt(m.refusal_metrics["correct_refusal_rate"])}</td>
                          <td className="p-3 text-right">{fmt(m.refusal_metrics["false_refusal_rate"])}</td>
                          <td className="p-3 text-right">{fmt(m.latency_ms["total_p50"], 1)}</td>
                          <td className="p-3 text-right">{fmt(m.latency_ms["total_p95"], 1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {metrics.errors.length > 0 && (
                  <div className="space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                      Sample Failed Questions ({metrics.errors.length} shown)
                    </h3>
                    <div className="rounded-lg border border-stone-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 divide-y divide-stone-100 dark:divide-zinc-800 max-h-80 overflow-y-auto">
                      {metrics.errors.slice(0, 25).map((err, i) => (
                        <div key={i} className="p-3 text-xs flex items-start justify-between gap-4">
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
