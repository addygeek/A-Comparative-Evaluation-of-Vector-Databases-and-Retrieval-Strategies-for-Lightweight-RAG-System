from abc import ABC, abstractmethod

import numpy as np

from src.config import TOP_K
from src.metrics import Timer, memory_mb


class VectorDBBackend(ABC):
    """Common benchmark harness shared by all three backends."""

    @abstractmethod
    def build_index(self, embeddings: np.ndarray) -> None:
        """Insert all document embeddings into the index."""

    @abstractmethod
    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        """
        Return the top-k document indices.
        Dense backends use embedding and ignore text.
        BM25 uses text and ignores embedding.
        Hybrid uses both.
        """

    # ------------------------------------------------------------------
    # Benchmark runner — do not override
    # ------------------------------------------------------------------

    def run_benchmark(
        self,
        doc_embs: np.ndarray,
        query_embs: np.ndarray,
        ground_truth: list[int],
        query_texts: list[str] | None = None,
    ) -> dict:
        """
        Returns a dict with all benchmark metrics:

        Core (4 metrics for paper tables):
            build_time_s       — seconds to insert all documents
            avg_latency_ms     — mean per-query search time (ms)
            memory_delta_mb    — RSS increase after indexing (MB)
            recall_at_5        — fraction of queries where ground-truth doc
                                 appears in top-5 results

        Extended (for paper discussion / appendix):
            p50_latency_ms     — median query latency (ms)
            p95_latency_ms     — 95th-percentile query latency (ms)
            std_latency_ms     — standard deviation of query latency (ms)
            min_latency_ms     — fastest single query (ms)
            max_latency_ms     — slowest single query (ms)
            hits               — raw count of correct retrievals
            total_queries      — total number of queries run
            per_query_latency_ms — list of per-query latencies (ms)
        """
        mem_before = memory_mb()

        with Timer() as t:
            self.build_index(doc_embs)

        build_time   = t.elapsed
        memory_delta = max(0.0, memory_mb() - mem_before)

        latencies_s: list[float] = []
        hits = 0

        # Warmup: one un-timed query to flush JIT / library cold-start so
        # query 0 doesn't produce a spike that skews mean and std.
        _warmup_text = query_texts[0] if query_texts else None
        self.query(query_embs[0], TOP_K, text=_warmup_text)

        for i, qe in enumerate(query_embs):
            text = query_texts[i] if query_texts else None
            with Timer() as t:
                retrieved = self.query(qe, TOP_K, text=text)
            latencies_s.append(t.elapsed)
            if ground_truth[i] in retrieved:
                hits += 1

        lats_ms = np.array(latencies_s) * 1000

        return {
            # ── core metrics ──────────────────────────────────────────
            "build_time_s":          round(build_time, 4),
            "avg_latency_ms":        round(float(np.mean(lats_ms)), 4),
            "memory_delta_mb":       round(memory_delta, 2),
            "recall_at_5":           round(hits / len(ground_truth), 4),
            # ── extended latency stats ────────────────────────────────
            "p50_latency_ms":        round(float(np.percentile(lats_ms, 50)), 4),
            "p95_latency_ms":        round(float(np.percentile(lats_ms, 95)), 4),
            "std_latency_ms":        round(float(np.std(lats_ms)), 4),
            "min_latency_ms":        round(float(np.min(lats_ms)), 4),
            "max_latency_ms":        round(float(np.max(lats_ms)), 4),
            # ── raw counts ────────────────────────────────────────────
            "hits":                  hits,
            "total_queries":         len(ground_truth),
            "per_query_latency_ms":  lats_ms.tolist(),
        }
