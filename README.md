# A Comparative Evaluation of Vector Databases and Retrieval Strategies for Lightweight RAG Systems

Benchmark code for the paper submitted to **VecDB@VLDB 2026**.

Evaluates **FAISS**, **Chroma**, and **Qdrant** on four metrics using the
SQuAD dataset and the `all-MiniLM-L6-v2` sentence embedding model.

---

## Metrics

### Core (paper tables)

| Metric | Description |
|---|---|
| Index Build Time (s) | Time to insert all document embeddings |
| Avg Query Latency (ms) | Mean search time across all queries |
| Memory Delta (MB) | RSS increase after index construction |
| Recall@5 | Fraction of queries where the ground-truth doc appears in top-5 |

### Extended (CSV / appendix)

| Metric | Description |
|---|---|
| P50 / P95 Latency (ms) | Median and 95th-percentile query latency |
| Std Latency (ms) | Standard deviation of per-query latency |
| Min / Max Latency (ms) | Fastest and slowest individual queries |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python run_benchmark.py
```

Outputs are written to `results/`:

| File | Contents |
|---|---|
| `results_summary.csv` | 4-metric table — paste into paper |
| `results_full.csv` | Every metric per DB |
| `latency_stats.csv` | Mean/P50/P95/Std/Min/Max per DB |
| `latencies_per_query.csv` | Raw per-query latencies, one column per DB |
| `results.json` | Full machine-readable dump + run config |
| `report.md` | Complete Markdown report with all tables |
| `table_results.tex` | Ready-to-paste LaTeX table (bolds best values) |
| `overview.png` | Four-panel bar chart |
| `build-time-s.png` | Individual figure — index build time |
| `avg-latency-ms.png` | Individual figure — query latency |
| `memory-delta-mb.png` | Individual figure — memory usage |
| `recall-at-5.png` | Individual figure — Recall@5 |
| `latency_distribution.png` | Box plot of per-query latency distributions |

---

## Dataset

Stanford Question Answering Dataset (SQuAD v1.1) via Hugging Face.

- 500 context paragraphs as the document corpus
- 100 questions as queries
- Ground truth: each question maps to the paragraph it was written about

---

## Embedding Model

`sentence-transformers/all-MiniLM-L6-v2` — 384-dimensional dense embeddings,
CPU-friendly, widely used in RAG research.

---

## Repository Structure

```
run_benchmark.py      ← entry point
requirements.txt
src/
  config.py           ← all hyperparameters (N_DOCS, N_QUERIES, TOP_K, …)
  data_loader.py      ← SQuAD loading + ground-truth construction
  embedder.py         ← SentenceTransformer wrapper
  metrics.py          ← Timer, memory_mb helpers
  visualize.py        ← matplotlib figures + CSV export
  backends/
    base.py           ← shared benchmark harness (abstract)
    faiss_backend.py
    chroma_backend.py
    qdrant_backend.py
results/              ← created at runtime
```

---

## Hardware

All experiments were run on a single commodity laptop (no GPU required).
# A-Comparative-Evaluation-of-Vector-Databases-and-Retrieval-Strategies-for-Lightweight-RAG-System
