# MeasureMyRag

A custom Python RAG evaluation and benchmarking framework built over **159 FastAPI documentation files**. It systematically compares chunking strategies, lexical vs. dense vs. hybrid retrieval, and end-to-end generation quality using a **42-question golden evaluation dataset**.

---

## Key Features

- **Document Ingestion & Cleaning (`ingestion`):** Loads Markdown documentation using Pydantic models, extracts relative paths, sections, titles, SHA-256 document IDs/content hashes, and strips YAML frontmatter, heading anchor slugs, HTML comments, and external code includes.
- **Chunking Strategies (`chunking`):**
  - `simple`: Fixed-size 500-character chunks with 50-character overlap (3,316 chunks).
  - `markdown`: Heading-aware splitting (H2/H3) with paragraph fallback, 1,200-character limit, and 150-character overlap (2,500 chunks).
- **Multi-Strategy Retrieval (`retriever`):**
  - **Vector Search:** ChromaDB (`PersistentClient`) with `all-MiniLM-L6-v2` embeddings (`fastapi_simple` and `fastapi_markdown` collections).
  - **Lexical Search:** `bm25s` with separate indexes for simple and markdown chunks.
  - **Hybrid Search (`hybrid_markdown`):** Reciprocal Rank Fusion (RRF, `k=60`, `candidate_k=top_k*3`) combining dense and lexical rankings.
- **Evaluation Suite:**
  - **Retrieval Metrics:** `Recall@K` and `MRR@K` computed at the document level against `expected_sources` (`doc_id`).
  - **Generation Metrics (RAG Triad):** Context Relevance, Faithfulness, and Answer Relevance evaluated across all 42 golden queries using custom Pydantic-validated judging schemas (alongside a `DeepEval` smoke test).
- **CI Quality Gate (`.github/workflows`):** Automated GitHub Actions `retrieval-gate` workflow that runs retrieval evaluation and enforces minimum metric thresholds for `TARGET_RETRIEVER`.

---

## Benchmark Results

### 1. Retrieval Evaluation (42 Golden Queries)

| Retriever | `top_k` | Recall@K | MRR@K | Missed Queries |
| :--- | :---: | :---: | :---: | :---: |
| **`hybrid_markdown`** | 5 | **0.8690** | **0.7679** | 5 |
| `bm25_simple` | 5 | 0.8690 | 0.6833 | 5 |
| `bm25_markdown` | 5 | 0.8452 | 0.7579 | 6 |
| `vector_simple` | 5 | 0.8095 | 0.7103 | 8 |
| `vector_markdown` | 5 | 0.7857 | 0.6825 | 9 |
| **`hybrid_markdown`** | 10 | 0.9167 | **0.7853** | 3 |
| **`bm25_simple`** | 10 | **0.9643** | — | 1 (`eval_006`) |

### 2. End-to-End Generation Evaluation (RAG Triad)

| Experiment | Queries | Context Relevance | Faithfulness | Answer Relevance |
| :--- | :---: | :---: | :---: | :---: |
| `generator_golden.json` (Oracle, `k=5`) | 42 | **0.9524** | 0.9159 | **0.9833** |
| `pipeline_hybrid_markdown_k5.json` (`k=5`) | 42 | **0.3857** | 0.9258 | **0.9714** |
| `pipeline_bm25_markdown_k5.json` (`k=5`) | 42 | 0.3381 | **0.9496** | 0.9381 |
| `pipeline_bm25_markdown_k10.json` (`k=10`) | 26 (partial) | 0.2231 | **0.9872** | 0.9500 |
| `pipeline_deepeval.json` (`k=5`, smoke test) | 2 | 0.4825 | 1.0000 | 0.8786 |

### Key Findings
- **Generation is strong; retrieval precision is the bottleneck.** With oracle context, answer relevance reaches `0.9833` and context relevance hits `0.9524`. With `hybrid_markdown` (`k=5`), answer relevance remains high (`0.9714`), but context relevance drops to `0.3857` (~2 of 5 retrieved chunks are relevant).
- **`hybrid_markdown` outperforms `bm25_markdown` at `k=5`** on both context relevance (`0.3857` vs. `0.3381`) and answer relevance (`0.9714` vs. `0.9381`).
- **Raising `top_k` hurts precision:** Moving `bm25_markdown` from `k=5` to `k=10` recovers missed queries (`eval_001`, `eval_008`) but drops context relevance from `0.3381` to `0.2231`.
- **Hard misses (`context_relevance = 0.0` at `k=5`):** `eval_006` (route overriding), `eval_007` (`python-multipart`), and `eval_008` (`Body(embed=True)`).

---

## Setup & Usage

This project uses **`uv`** for Python dependency management and local **Ollama** models (`qwen3:4b-instruct-2507-q4_K_M` and `bge-m3:latest`) for local inference.

### 1. Install Dependencies
```bash
uv sync
