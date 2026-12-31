export type RetrievalMode =
  | "dense"
  | "bm25"
  | "dense_rerank"
  | "hybrid"
  | "hybrid_rerank";

export interface ReferenceItem {
  index: number;
  chunk_id: string;
  document_id: string;
  source: string;
  page: number;
  section_heading?: string;
  excerpt: string;
  dense_score?: number | null;
  bm25_score?: number | null;
  rrf_score?: number | null;
  reranker_score?: number | null;
}

export interface EvidenceAssessment {
  sufficient: boolean;
  evidence_score: number;
  is_calibrated_probability: boolean;
  scoring_method?: string;
  level: "High" | "Medium" | "Low";
  refusal_reason: string;
  explanation?: string;
  features?: Record<string, number>;
}

export interface VerificationReport {
  status: string;
  citation_validity_rate: number;
  claim_support_rate: number;
  unsupported_claim_count: number;
  total_claims: number;
  used_citation_indices: number[];
  nli_available?: boolean;
}

export interface LatencyBreakdown {
  retrieval_ms?: number;
  reranking_ms?: number;
  generation_ms?: number;
  verification_ms?: number;
  total_ms?: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  abstained?: boolean;
  refusal_reason?: string;
  evidence?: EvidenceAssessment;
  verification?: VerificationReport;
  references?: ReferenceItem[];
  latency?: LatencyBreakdown;
  retrieval_mode?: string;
  model_name?: string;
}

export interface DocumentSummary {
  document_id: string;
  source: string;
  chunk_count: number;
  page_count: number;
  content_hash: string;
  ingestion_timestamp: string;
}

export interface HealthStatus {
  status: string;
  version: string;
  device: string;
  ollama_available: boolean;
  installed_models: string[];
  default_model: string;
  embedding_model: string;
  reranker_model: string;
  index: {
    consistent: boolean;
    chroma_count: number;
    bm25_count: number;
  };
}

export interface AblationModeResult {
  mode: string;
  n_questions: number;
  retrieval_metrics: Record<string, number | null>;
  refusal_metrics: Record<string, number | null>;
  latency_ms: Record<string, number | null>;
  error_count: number;
}

export interface MetricsResponse {
  available: boolean;
  active_version?: string;
  v2_optimization?: {
    dataset: string;
    selected_on_dev: string;
    dev_answerable_n: number;
    test_answerable_n: number;
    held_out_test_winner: {
      config_name: string;
      retrieval_metrics: Record<string, number | null>;
      latency_p50_ms: number;
      latency_p95_ms: number;
    };
  } | null;
  v2_calibration?: {
    dataset: string;
    dev_n: number;
    test_n: number;
    selected_model?: string;
    selected_scoring_method?: string;
    selected_threshold?: number;
    selection_rationale?: string;
    dev_cv_results?: Record<string, Record<string, any>>;
    held_out_test_results: Record<string, Record<string, any>>;
  } | null;
  ablation: {
    benchmark_date: string;
    dataset_version: string;
    dataset_split: string;
    n_questions: number;
    review_status: string;
    modes: AblationModeResult[];
  } | null;
  errors: Array<{
    question_id: string;
    mode: string;
    failure_type: string;
    question_type: string;
    question: string;
    evidence_score?: number;
  }>;
}
