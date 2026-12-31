CREATE DATABASE IF NOT EXISTS rag_logs_db;
USE rag_logs_db;

CREATE TABLE IF NOT EXISTS rag_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    query_id VARCHAR(64) NOT NULL UNIQUE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieved_chunk_ids TEXT,
    retrieval_mode VARCHAR(32) DEFAULT 'hybrid_rerank',
    evidence_score FLOAT DEFAULT 0.0,
    confidence VARCHAR(20) DEFAULT 'Low',
    citation_status VARCHAR(32) DEFAULT 'unverified',
    refusal_reason VARCHAR(64) DEFAULT 'none',
    abstained BOOLEAN DEFAULT FALSE,
    retrieval_ms FLOAT DEFAULT 0.0,
    reranking_ms FLOAT DEFAULT 0.0,
    generation_ms FLOAT DEFAULT 0.0,
    verification_ms FLOAT DEFAULT 0.0,
    total_ms FLOAT DEFAULT 0.0,
    model_name VARCHAR(128) DEFAULT 'phi3:mini',
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
