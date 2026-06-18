# A Comparative Evaluation of Vector Databases and Retrieval Strategies for Lightweight RAG Systems

**Dense, Sparse, and Hybrid Retrieval on Commodity Hardware**
FAISS vs. ChromaDB vs. Qdrant vs. BM25 vs. Hybrid RRF on SQuAD

> Submitted to **VecDB @ VLDB 2026** — The 2nd Workshop on Vector Databases

---

## Abstract

Retrieval-Augmented Generation (RAG) systems depend critically on an efficient vector retrieval layer to supply language models with relevant context. Despite the growing number of vector database options, systematic comparisons of these systems under a controlled RAG setting on commodity hardware are scarce. This work benchmarks three widely adopted vector databases (FAISS, ChromaDB, and Qdrant) across three retrieval strategies: dense vector search, sparse BM25 keyword retrieval, and a hybrid approach fusing both signals via Reciprocal Rank Fusion (RRF). All five configurations are evaluated on the Stanford Question Answering Dataset (SQuAD) across four practical metrics: index construction time, mean query latency, memory footprint, and Recall@5.

**Key findings:**
- FAISS achieves mean query latency of **0.0116 ms** (~24× faster than the next-best dense system) with only **1.47 MB** memory overhead
- Hybrid RRF achieves the highest Recall@5 at **0.80** — a **13 percentage point improvement** over the best individual dense system
- Qdrant exhibits significant tail-latency variance in in-memory mode (σ = 0.5896 ms), a practically relevant finding for latency-sensitive deployments

---

## Results

### Core Benchmark

| System | Build Time (s) | Avg Latency (ms) | Memory Delta (MB) | Recall@5 |
|---|---|---|---|---|
| **FAISS (Dense)** | **0.0025** | **0.0116** | **1.47** | 0.67 |
| ChromaDB (Dense) | 0.1351 | 0.2812 | 23.48 | 0.65 |
| Qdrant (Dense) | 0.0626 | 0.3905 | 4.88 | 0.66 |
| BM25 (Sparse) | 0.0129 | 0.5152 | 1.84 | 0.60 |
| **Hybrid RRF** | 0.0115 | 0.3833 | 2.78 | **0.80** |

Bold = best per column. Lower is better for Build Time, Latency, Memory. Higher is better for Recall@5.

### Latency Distribution (milliseconds)

| System | Mean | P50 | P95 | Std | Min | Max |
|---|---|---|---|---|---|---|
| FAISS (Dense) | 0.0116 | 0.0110 | 0.0132 | 0.0029 | 0.0107 | 0.0345 |
| ChromaDB (Dense) | 0.2812 | 0.2634 | 0.3755 | 0.0716 | 0.2270 | 0.8692 |
| Qdrant (Dense) | 0.3905 | 0.2401 | 0.8118 | 0.5896 | 0.2291 | 5.8712 |
| BM25 (Sparse) | 0.5152 | 0.3930 | 1.1241 | 0.3460 | 0.1869 | 1.9702 |
| Hybrid RRF | 0.3833 | 0.3591 | 0.5876 | 0.1101 | 0.2019 | 0.7983 |

Notable: Qdrant's P50→P95 ratio is 3.4×, indicating heavy tail latency variance. FAISS is highly stable (P50→P95 ratio of only 1.2×).

### Result Plots

| Figure | Description |
|---|---|
| `results/overview.png` | Four-panel bar chart across all systems |
| `results/avg-latency-ms.png` | Mean query latency per system |
| `results/build-time-s.png` | Index construction time per system |
| `results/memory-delta-mb.png` | Memory footprint per system |
| `results/recall-at-5.png` | Recall@5 per system |
| `results/latency_distribution.png` | Box plot of per-query latency distributions |

---

## Systems Compared

### FAISS — Dense Vector Search
Facebook AI Similarity Search. Uses a flat L2 index (`IndexFlatL2`) for exact exhaustive nearest-neighbour search. Operates entirely in-memory with no persistence overhead. Under unit-normalised embeddings, L2 ranking and cosine ranking produce identical orderings.

### ChromaDB — Dense Vector Search
Developer-focused vector database targeting rapid RAG prototyping. Uses ephemeral in-process client with default L2 distance. Stores document text alongside embeddings and manages metadata internally, contributing to a higher memory footprint.

### Qdrant — Dense Vector Search
Production-grade vector database with cosine similarity. Used in in-memory mode to isolate retrieval latency from I/O. Supports payload filtering, persistent storage, and horizontal scaling in production deployments.

### BM25 — Sparse Retrieval
Okapi BM25 keyword retrieval using `rank-bm25`. Standard tokenisation (lowercase whitespace split). Parameters: k₁ = 1.5, b = 0.75. Scoring function:

```
BM25(d, q) = Σ IDF(t) · [f(t,d)(k₁+1)] / [f(t,d) + k₁(1 - b + b·|d|/avg_dl)]
```

No embeddings required. Strong lexical baseline, particularly for keyword-centric queries.

### Hybrid RRF — Dense + Sparse Fusion
Combines FAISS dense scores and BM25 sparse scores via Reciprocal Rank Fusion. Each retriever independently retrieves 5× candidates, merged and re-ranked by cumulative RRF score:

```
RRF(d) = Σ 1 / (k_RRF + rank_r(d))   where k_RRF = 60
```

Achieves the best Recall@5 by compensating for failures in either individual system.

---

## Qualitative Feature Comparison

| Feature | FAISS | ChromaDB | Qdrant | BM25 | Hybrid |
|---|---|---|---|---|---|
| Persistence | — | ✓ | ✓ | — | — |
| Metadata filtering | — | ✓ | ✓ | — | — |
| GPU support | ✓ | — | — | — | — |
| REST API | — | — | ✓ | — | — |
| Sparse retrieval | — | — | ✓ | ✓ | ✓ |
| Approximate index | opt. | ✓ | ✓ | N/A | opt. |

---

## Methodology

### Pipeline

```
Document Corpus
      ↓
Embedding (all-MiniLM-L6-v2, 384-dim, L2-normalised)
      ↓
Index Construction  ←── timed separately per system
      ↓
Query Embedding
      ↓
Top-5 Retrieval     ←── timed per query
      ↓
Evaluation Metrics (Recall@5, Latency, Memory)
```

### Dataset

Stanford Question Answering Dataset (SQuAD v1.1) via Hugging Face (`rajpurkar/squad`).

- **500** context paragraphs as the document corpus
- **100** questions as queries
- **Ground truth:** each question maps to the exact paragraph it was authored from — no manual annotation required

### Embedding Model

`sentence-transformers/all-MiniLM-L6-v2` — 384-dimensional dense embeddings, CPU-friendly, widely adopted in RAG research. Embeddings are explicitly L2-normalised (`normalize_embeddings=True`). For unit-norm vectors, L2 ranking and cosine ranking are equivalent.

### Metrics

| Metric | Definition |
|---|---|
| **Index Build Time (s)** | Wall-clock time to insert all 500 document embeddings |
| **Avg Query Latency (ms)** | Mean per-query search time across 100 queries (after 1 warm-up query) |
| **Memory Delta (MB)** | RSS increase (via `psutil`) before vs. after index construction |
| **Recall@5** | Fraction of queries where the ground-truth document appears in top-5 retrieved |

Recall@5 formula:

```
Recall@k = (1/Q) Σ 1[d*_i ∈ Top-k(q_i)]
```

---

## Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | SQuAD v1.1 |
| Corpus size | 500 paragraphs |
| Query set | 100 questions |
| Retrieval depth k | 5 |
| Embedding model | `all-MiniLM-L6-v2` |
| Embedding dimensions | 384 |
| Normalisation | L2 unit-normalised |
| BM25 parameters | k₁ = 1.5, b = 0.75 |
| Hardware | Apple M1 Pro, 8-core CPU, 16 GB unified memory |
| OS | macOS 14 (CPU only, no GPU) |
| Python | 3.11 |
| faiss-cpu | 1.7.4 |
| chromadb | 0.4.24 |
| qdrant-client | 1.9.1 |
| sentence-transformers | 2.7.0 |
| rank-bm25 | 0.2.2 |

All systems were benchmarked sequentially in the same process to ensure comparable baseline memory conditions. Single-run results (all systems are deterministic; variance is OS scheduling noise only).

---

## Setup

```bash
# Clone the repository
git clone https://github.com/addygeek/A-Comparative-Evaluation-of-Vector-Databases-and-Retrieval-Strategies-for-Lightweight-RAG-System.git
cd A-Comparative-Evaluation-of-Vector-Databases-and-Retrieval-Strategies-for-Lightweight-RAG-System

# Install dependencies
pip install -r requirements.txt

# Or use the setup script (creates venv automatically)
bash setup.sh
```

---

## Run

```bash
python run_benchmark.py
```

Or via the start script:

```bash
bash start.sh
```

### Output Files

| File | Contents |
|---|---|
| `results/results_summary.csv` | 4-metric table (build time, latency, memory, recall) |
| `results/results_full.csv` | All metrics per system |
| `results/latency_stats.csv` | Mean / P50 / P95 / Std / Min / Max per system |
| `results/latencies_per_query.csv` | Raw per-query latencies, one column per system |
| `results/results.json` | Full machine-readable dump with run config |
| `results/report.md` | Complete Markdown report with all tables |
| `results/table_results.tex` | LaTeX table ready for paper inclusion (bolds best values) |
| `results/overview.png` | Four-panel bar chart |
| `results/build-time-s.png` | Index build time figure |
| `results/avg-latency-ms.png` | Query latency figure |
| `results/memory-delta-mb.png` | Memory usage figure |
| `results/recall-at-5.png` | Recall@5 figure |
| `results/latency_distribution.png` | Box plot of per-query latency distributions |

---

## Repository Structure

```
run_benchmark.py            ← main entry point
requirements.txt
setup.sh                    ← venv + dependency installer
start.sh                    ← shortcut wrapper for run_benchmark.py
src/
  config.py                 ← all hyperparameters (N_DOCS, N_QUERIES, TOP_K, …)
  data_loader.py            ← SQuAD loading + ground-truth construction
  embedder.py               ← SentenceTransformer wrapper (L2-normalised)
  metrics.py                ← Recall@K, MRR, latency timer, memory delta
  visualize.py              ← matplotlib figures + CSV/LaTeX export
  backends/
    base.py                 ← abstract VectorBackend (index, query, memory_usage)
    faiss_backend.py        ← FAISS IndexFlatL2
    chroma_backend.py       ← ChromaDB ephemeral client
    qdrant_backend.py       ← Qdrant in-memory client
    bm25_backend.py         ← Okapi BM25 via rank-bm25
    hybrid_backend.py       ← FAISS + BM25 fused with RRF
results/                    ← created at runtime; pre-populated with paper run
paper/
  main.tex                  ← full paper source (ACM sigconf)
  references.bib            ← bibliography
  generate_numbers.py       ← extracts results.json → numbers.tex macros
  numbers.tex               ← auto-generated LaTeX macros from benchmark run
```

---

## Paper

The full paper is available in `paper/main.tex`. To compile:

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

To regenerate LaTeX number macros after a new benchmark run:

```bash
python paper/generate_numbers.py
```

This reads `results/results.json` and overwrites `paper/numbers.tex` so all numbers in the paper stay in sync with experimental output.

---

## Conclusions and Deployment Recommendations

**Use FAISS** when query latency and memory are the primary constraints. Sub-millisecond search with minimal footprint makes it the clear choice for latency-sensitive or resource-constrained deployments. No persistence or metadata filtering.

**Use ChromaDB** for rapid RAG prototyping where developer ergonomics (built-in metadata, persistence, Python-native API) matter more than raw speed.

**Use Qdrant** in production systems requiring filtering, REST API access, or future horizontal scaling. Be aware of tail-latency variance in in-memory mode — test P95 before relying on it for SLA-bound deployments.

**Use BM25** as a strong lexical baseline or when embedding infrastructure is unavailable. It underperforms dense methods on Recall@5 in this setting but has near-zero memory overhead and no model dependency.

**Use Hybrid RRF** when recall is the primary objective and compute budget allows. The 13 pp Recall@5 improvement over the best dense-only system comes at ~33× the latency of FAISS — a worthwhile trade-off for many offline or batch RAG workloads.

---

## References

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Cormack et al. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.
- Johnson et al. (2019). *Billion-scale similarity search with GPUs.* IEEE TBMD. (FAISS)
- Rajpurkar et al. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP.
- Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.*
- Malkov & Yashunin (2020). *Efficient and Robust Approximate Nearest Neighbor Search using HNSW Graphs.*

---

## Author

**Aditya Kumar**
Indian Institute of Information Technology, Surat
[aditya152003@gmail.com](mailto:aditya152003@gmail.com)

---

## License

Code released under the MIT License. Experimental artefacts (results, figures) are made available for research reproducibility.
