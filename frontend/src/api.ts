import type {
  DocumentSummary,
  HealthStatus,
  MetricsResponse,
  RetrievalMode,
} from "./types";

const BASE = "/api/v1";

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentSummary[]> {
  const res = await fetch(`${BASE}/documents`);
  if (!res.ok) throw new Error(`Failed to fetch documents (${res.status})`);
  return res.json();
}

export async function uploadDocument(file: File): Promise<any> {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(`${BASE}/documents/upload`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE}/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`Delete failed (${res.status})`);
}

export async function reindexDocuments(): Promise<any> {
  const res = await fetch(`${BASE}/documents/reindex`, { method: "POST" });
  if (!res.ok) throw new Error(`Reindex failed (${res.status})`);
  return res.json();
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${BASE}/metrics`);
  if (!res.ok) throw new Error(`Failed to load metrics (${res.status})`);
  return res.json();
}

export interface StreamQueryParams {
  question: string;
  retrieval_mode: RetrievalMode;
  model?: string;
  final_top_k: number;
  rrf_k: number;
  enable_evidence_gate: boolean;
  enable_verification: boolean;
  signal?: AbortSignal;
  onToken: (token: string) => void;
  onDone: (payload: any) => void;
}

export async function streamQuery(params: StreamQueryParams): Promise<void> {
  const res = await fetch(`${BASE}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      question: params.question,
      retrieval_mode: params.retrieval_mode,
      model: params.model || undefined,
      final_top_k: params.final_top_k,
      rrf_k: params.rrf_k,
      enable_evidence_gate: params.enable_evidence_gate,
      enable_verification: params.enable_verification,
    }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Query failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      const evt = JSON.parse(jsonStr);
      if (evt.type === "token") {
        params.onToken(evt.content || "");
      } else if (evt.type === "done") {
        params.onDone(evt);
      }
    }
  }
}
