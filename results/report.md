# Vector Database Benchmark Results

Generated: 2026-06-18 11:28 UTC

---

## Experimental Configuration

| Parameter | Value |
| --- | --- |
| Dataset | rajpurkar/squad |
| Documents | 500 |
| Queries | 100 |
| Top-K | 5 |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding Dim | 384 |

---

## Table 1 — Core Benchmark Results

| Database | Index Build Time (s) | Avg Query Latency (ms) | Memory Delta (MB) | Recall@5 |
| -------- | -------------------- | ---------------------- | ----------------- | -------- |
| FAISS | 0.0025 | 0.0116 | 1.47 | 0.67 |
| ChromaDB | 0.1351 | 0.2812 | 23.48 | 0.65 |
| Qdrant | 0.0626 | 0.3905 | 4.88 | 0.66 |
| BM25 | 0.0129 | 0.5152 | 1.84 | 0.6 |
| Hybrid | 0.0115 | 0.3833 | 2.78 | 0.8 |

---

## Table 2 — Query Latency Breakdown

| Database | Mean (ms) | P50 (ms) | P95 (ms) | Std (ms) | Min (ms) | Max (ms) |
| -------- | --------- | -------- | -------- | -------- | -------- | -------- |
| FAISS | 0.0116 | 0.011 | 0.0132 | 0.0029 | 0.0107 | 0.0345 |
| ChromaDB | 0.2812 | 0.2634 | 0.3755 | 0.0716 | 0.227 | 0.8692 |
| Qdrant | 0.3905 | 0.2401 | 0.8118 | 0.5896 | 0.2291 | 5.8712 |
| BM25 | 0.5152 | 0.393 | 1.1241 | 0.346 | 0.1869 | 1.9702 |
| Hybrid | 0.3833 | 0.3591 | 0.5876 | 0.1101 | 0.2019 | 0.7983 |

---

## Table 3 — Recall@5 Detail

| Database | Hits | Total Queries | Recall@5 |
| -------- | ------ | ------------- | -------- |
| FAISS | 67 | 100 | 0.67 |
| ChromaDB | 65 | 100 | 0.65 |
| Qdrant | 66 | 100 | 0.66 |
| BM25 | 60 | 100 | 0.6 |
| Hybrid | 80 | 100 | 0.8 |

---

## Key Findings

| Metric | Winner |
| --- | --- |
| Fastest index build | **FAISS** (0.0025s) |
| Lowest avg latency  | **FAISS** (0.0116ms) |
| Lowest memory delta | **FAISS** (1.47MB) |
| Highest Recall@5   | **Hybrid** (0.8) |

---

## Files in this directory

| File | Contents |
| --- | --- |
| `results_summary.csv` | Core 4-metric table |
| `results_full.csv` | All metrics per DB |
| `latency_stats.csv` | Mean/P50/P95/Std/Min/Max per DB |
| `latencies_per_query.csv` | Per-query latency, one column per DB |
| `results.json` | Full machine-readable dump |
| `overview.png` | Four-panel bar chart |
| `build-time-s.png` | Individual figure |
| `avg-latency-ms.png` | Individual figure |
| `memory-delta-mb.png` | Individual figure |
| `recall-at-5.png` | Individual figure |
| `latency_distribution.png` | Box plot of per-query latency |
