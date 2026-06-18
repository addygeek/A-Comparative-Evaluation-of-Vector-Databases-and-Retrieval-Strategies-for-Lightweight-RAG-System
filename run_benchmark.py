#!/usr/bin/env python3
"""
Entry point for the vector database + retrieval method benchmark.

Retrieval methods benchmarked:
    FAISS   — dense vector search (flat L2, in-memory)
    Chroma  — dense vector search (ephemeral client)
    Qdrant  — dense vector search (in-memory, cosine)
    BM25    — sparse keyword search (Okapi BM25, no embeddings)
    Hybrid  — dense + sparse fused via Reciprocal Rank Fusion (RRF)

Usage:
    python run_benchmark.py

All outputs written to results/:
    results_summary.csv       — 4-metric table (paste into paper)
    results_full.csv          — every metric per method
    latency_stats.csv         — mean/P50/P95/std/min/max per method
    latencies_per_query.csv   — raw per-query latency, one column per method
    results.json              — full machine-readable dump
    report.md                 — complete Markdown report with all tables
    table_results.tex         — ready-to-paste LaTeX table
    overview.png              — four-panel bar chart (all 5 methods)
    build-time-s.png          — individual figure
    avg-latency-ms.png        — individual figure
    memory-delta-mb.png       — individual figure
    recall-at-5.png           — individual figure
    latency_distribution.png  — box plot of per-query latencies
"""

import subprocess
import sys

from src.config import N_DOCS, N_QUERIES, TOP_K, EMBEDDING_MODEL, DATASET_NAME
from src.data_loader import load_squad
from src.embedder import embed
from src.backends.faiss_backend import FAISSBackend
from src.backends.chroma_backend import ChromaBackend
from src.backends.qdrant_backend import QdrantBackend
from src.backends.bm25_backend import BM25Backend
from src.backends.hybrid_backend import HybridBackend
from src.visualize import save_all, print_table


def main() -> None:
    sep = "=" * 62

    print(sep)
    print("  Vector Database + Retrieval Method Benchmark")
    print(sep)

    # ── 1. Data ───────────────────────────────────────────────────────
    print(f"\n[1/3] Loading {DATASET_NAME} ({N_DOCS} docs, {N_QUERIES} queries)...")
    docs, queries, ground_truth = load_squad()
    print(f"      {len(docs)} documents, {len(queries)} queries loaded.")

    # ── 2. Embeddings ─────────────────────────────────────────────────
    # BM25 and Hybrid still need embeddings (Hybrid uses them for dense side).
    # BM25 receives them but ignores them — keeps the interface uniform.
    print(f"\n[2/3] Generating embeddings with {EMBEDDING_MODEL}...")
    doc_embs   = embed(docs,    show_progress=True)
    query_embs = embed(queries, show_progress=False)
    print(f"      Shape: {doc_embs.shape}  (float32, unit-norm)")

    # ── 3. Benchmarks ─────────────────────────────────────────────────
    print(f"\n[3/3] Benchmarking (top-k = {TOP_K})...\n")

    backends = {
        "FAISS":    FAISSBackend(),
        "ChromaDB": ChromaBackend(docs),
        "Qdrant":   QdrantBackend(),
        "BM25":     BM25Backend(docs),
        "Hybrid":   HybridBackend(docs),
    }

    results: dict = {}
    for name, backend in backends.items():
        print(f"  {name}...", end=" ", flush=True)
        results[name] = backend.run_benchmark(
            doc_embs,
            query_embs,
            ground_truth,
            query_texts=queries,   # needed by BM25 and Hybrid
        )
        r = results[name]
        print(
            f"done  "
            f"[build={r['build_time_s']:.3f}s  "
            f"avg={r['avg_latency_ms']:.2f}ms  "
            f"p95={r['p95_latency_ms']:.2f}ms  "
            f"mem={r['memory_delta_mb']:.1f}MB  "
            f"recall={r['recall_at_5']:.3f}]"
        )

    # ── Results ───────────────────────────────────────────────────────
    print_table(results)

    config_meta = {
        "dataset":          DATASET_NAME,
        "n_docs":           N_DOCS,
        "n_queries":        N_QUERIES,
        "top_k":            TOP_K,
        "embedding_model":  EMBEDDING_MODEL,
        "embedding_dim":    384,
        "retrieval_methods": list(backends.keys()),
    }

    saved = save_all(results, config_meta)

    print("\nFiles written to results/:")
    for label, path in saved.items():
        if label != "individual_pngs":
            print(f"  {path}")

    # ── Auto-generate paper/numbers.tex ──────────────────────────────
    print("\nGenerating paper/numbers.tex...")
    result = subprocess.run(
        [sys.executable, "paper/generate_numbers.py"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        print(f"  {result.stdout.strip()}")
    else:
        print(f"  Warning: could not generate numbers.tex — {result.stderr.strip()}")

    print(f"\n{sep}")
    print("  Benchmark complete.")
    print(sep)


if __name__ == "__main__":
    main()
