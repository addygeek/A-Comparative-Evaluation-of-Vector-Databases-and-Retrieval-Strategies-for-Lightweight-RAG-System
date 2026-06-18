"""
All output generation: CSV, JSON, Markdown report, LaTeX table, PNG figures.

Call order in run_benchmark.py:
    save_all(results, config_meta)   ← writes every file under results/
    print_table(results)             ← terminal summary
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import N_DOCS, N_QUERIES, EMBEDDING_MODEL, TOP_K, RESULTS_DIR

# ── constants ─────────────────────────────────────────────────────────────────

# FAISS=blue, Chroma=orange, Qdrant=green, BM25=red, Hybrid=purple
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

# The 4 metrics that go into paper tables
CORE_METRICS: dict[str, str] = {
    "build_time_s":    "Index Build Time (s)",
    "avg_latency_ms":  "Avg Query Latency (ms)",
    "memory_delta_mb": "Memory Delta (MB)",
    "recall_at_5":     "Recall@5",
}

# Extended latency stats — go in appendix / supplementary CSV
LATENCY_METRICS: dict[str, str] = {
    "avg_latency_ms": "Mean (ms)",
    "p50_latency_ms": "P50 (ms)",
    "p95_latency_ms": "P95 (ms)",
    "std_latency_ms": "Std (ms)",
    "min_latency_ms": "Min (ms)",
    "max_latency_ms": "Max (ms)",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _mkdir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _strip_raw(results: dict) -> dict:
    """Return results without the per_query_latency_ms lists (not table-safe)."""
    return {
        db: {k: v for k, v in m.items() if k != "per_query_latency_ms"}
        for db, m in results.items()
    }


# ── CSV ───────────────────────────────────────────────────────────────────────

def save_summary_csv(results: dict) -> str:
    """Main results table — 4 core metrics, one row per DB."""
    _mkdir()
    rows = {db: {k: results[db][k] for k in CORE_METRICS} for db in results}
    df = pd.DataFrame(rows).T.rename(columns=CORE_METRICS)
    path = os.path.join(RESULTS_DIR, "results_summary.csv")
    df.to_csv(path)
    return path


def save_full_csv(results: dict) -> str:
    """All metrics except the per-query list — for supplementary material."""
    _mkdir()
    df = pd.DataFrame(_strip_raw(results)).T
    path = os.path.join(RESULTS_DIR, "results_full.csv")
    df.to_csv(path)
    return path


def save_latency_csv(results: dict) -> str:
    """Per-query latency for every DB — one column per DB, one row per query."""
    _mkdir()
    data = {
        db: results[db]["per_query_latency_ms"]
        for db in results
    }
    df = pd.DataFrame(data)
    df.index.name = "query_idx"
    path = os.path.join(RESULTS_DIR, "latencies_per_query.csv")
    df.to_csv(path)
    return path


def save_latency_stats_csv(results: dict) -> str:
    """Extended latency breakdown (mean/p50/p95/std/min/max) per DB."""
    _mkdir()
    rows = {db: {k: results[db][k] for k in LATENCY_METRICS} for db in results}
    df = pd.DataFrame(rows).T.rename(columns=LATENCY_METRICS)
    path = os.path.join(RESULTS_DIR, "latency_stats.csv")
    df.to_csv(path)
    return path


# ── JSON ──────────────────────────────────────────────────────────────────────

def save_json(results: dict, config_meta: dict) -> str:
    """Complete machine-readable dump — all metrics + run config."""
    _mkdir()
    payload = {
        "run_timestamp": datetime.utcnow().isoformat() + "Z",
        "config": config_meta,
        "results": _strip_raw(results),
        # store per-query latencies separately inside results_raw
        "per_query_latency_ms": {
            db: results[db]["per_query_latency_ms"] for db in results
        },
    }
    path = os.path.join(RESULTS_DIR, "results.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


# ── Markdown report ───────────────────────────────────────────────────────────

def save_markdown_report(results: dict, config_meta: dict) -> str:
    """
    Human-readable Markdown report — drop into the paper repo or GitHub.
    Includes: config, all 4 core tables, full latency breakdown, interpretation.
    """
    _mkdir()
    dbs = list(results.keys())
    ts  = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    def _md_table(header: list[str], rows: list[list]) -> str:
        sep = ["-" * max(len(h), 6) for h in header]
        lines = ["| " + " | ".join(header) + " |",
                 "| " + " | ".join(sep)   + " |"]
        for row in rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)

    # ── core table ────────────────────────────────────────────────────
    core_header = ["Database"] + list(CORE_METRICS.values())
    core_rows   = [
        [db,
         results[db]["build_time_s"],
         results[db]["avg_latency_ms"],
         results[db]["memory_delta_mb"],
         results[db]["recall_at_5"]]
        for db in dbs
    ]

    # ── latency table ─────────────────────────────────────────────────
    lat_header = ["Database"] + list(LATENCY_METRICS.values())
    lat_rows   = [
        [db] + [results[db][k] for k in LATENCY_METRICS]
        for db in dbs
    ]

    # ── recall breakdown ──────────────────────────────────────────────
    recall_header = ["Database", "Hits", "Total Queries", "Recall@5"]
    recall_rows   = [
        [db,
         results[db]["hits"],
         results[db]["total_queries"],
         results[db]["recall_at_5"]]
        for db in dbs
    ]

    # ── best DB per metric ────────────────────────────────────────────
    def _best(key: str, lower_is_better: bool = True) -> str:
        vals = {db: results[db][key] for db in dbs}
        return min(vals, key=vals.get) if lower_is_better else max(vals, key=vals.get)

    best_build   = _best("build_time_s",    lower_is_better=True)
    best_latency = _best("avg_latency_ms",  lower_is_better=True)
    best_memory  = _best("memory_delta_mb", lower_is_better=True)
    best_recall  = _best("recall_at_5",     lower_is_better=False)

    lines = [
        f"# Vector Database Benchmark Results",
        f"",
        f"Generated: {ts}",
        f"",
        f"---",
        f"",
        f"## Experimental Configuration",
        f"",
        f"| Parameter | Value |",
        f"| --- | --- |",
        f"| Dataset | {config_meta.get('dataset', 'SQuAD v1.1')} |",
        f"| Documents | {config_meta.get('n_docs', N_DOCS)} |",
        f"| Queries | {config_meta.get('n_queries', N_QUERIES)} |",
        f"| Top-K | {config_meta.get('top_k', TOP_K)} |",
        f"| Embedding Model | `{config_meta.get('embedding_model', EMBEDDING_MODEL)}` |",
        f"| Embedding Dim | 384 |",
        f"",
        f"---",
        f"",
        f"## Table 1 — Core Benchmark Results",
        f"",
        _md_table(core_header, core_rows),
        f"",
        f"---",
        f"",
        f"## Table 2 — Query Latency Breakdown",
        f"",
        _md_table(lat_header, lat_rows),
        f"",
        f"---",
        f"",
        f"## Table 3 — Recall@{TOP_K} Detail",
        f"",
        _md_table(recall_header, recall_rows),
        f"",
        f"---",
        f"",
        f"## Key Findings",
        f"",
        f"| Metric | Winner |",
        f"| --- | --- |",
        f"| Fastest index build | **{best_build}** ({results[best_build]['build_time_s']}s) |",
        f"| Lowest avg latency  | **{best_latency}** ({results[best_latency]['avg_latency_ms']}ms) |",
        f"| Lowest memory delta | **{best_memory}** ({results[best_memory]['memory_delta_mb']}MB) |",
        f"| Highest Recall@{TOP_K}   | **{best_recall}** ({results[best_recall]['recall_at_5']}) |",
        f"",
        f"---",
        f"",
        f"## Files in this directory",
        f"",
        f"| File | Contents |",
        f"| --- | --- |",
        f"| `results_summary.csv` | Core 4-metric table |",
        f"| `results_full.csv` | All metrics per DB |",
        f"| `latency_stats.csv` | Mean/P50/P95/Std/Min/Max per DB |",
        f"| `latencies_per_query.csv` | Per-query latency, one column per DB |",
        f"| `results.json` | Full machine-readable dump |",
        f"| `overview.png` | Four-panel bar chart |",
        f"| `build-time-s.png` | Individual figure |",
        f"| `avg-latency-ms.png` | Individual figure |",
        f"| `memory-delta-mb.png` | Individual figure |",
        f"| `recall-at-5.png` | Individual figure |",
        f"| `latency_distribution.png` | Box plot of per-query latency |",
        f"",
    ]

    path = os.path.join(RESULTS_DIR, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


# ── LaTeX ─────────────────────────────────────────────────────────────────────

def save_latex_table(results: dict) -> str:
    """
    Ready-to-paste LaTeX table for the paper.
    Bolds the best value in each column.
    """
    _mkdir()
    dbs  = list(results.keys())
    keys = list(CORE_METRICS.keys())

    def _best_idx(key: str) -> int:
        vals = [results[db][key] for db in dbs]
        return vals.index(min(vals)) if key != "recall_at_5" else vals.index(max(vals))

    col_headers = " & ".join(["\\textbf{Database}"] + [f"\\textbf{{{v}}}" for v in CORE_METRICS.values()])

    data_rows = []
    for i, db in enumerate(dbs):
        cells = [db]
        for key in keys:
            val   = results[db][key]
            besti = _best_idx(key)
            cell  = f"\\textbf{{{val}}}" if i == besti else str(val)
            cells.append(cell)
        data_rows.append(" & ".join(cells) + " \\\\")

    table = "\n".join([
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Vector Database Benchmark Results (SQuAD, 500 docs, 100 queries)}",
        "\\label{tab:results}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        col_headers + " \\\\",
        "\\midrule",
        *data_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    path = os.path.join(RESULTS_DIR, "table_results.tex")
    with open(path, "w") as f:
        f.write(table)
    return path


# ── Figures ───────────────────────────────────────────────────────────────────

def _bar_chart(
    ax: plt.Axes,
    dbs: list[str],
    values: list[float],
    title: str,
    ylabel: str,
) -> None:
    bars = ax.bar(dbs, values, color=PALETTE, edgecolor="white", linewidth=0.8)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="x", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.02,
            f"{v:.4f}",
            ha="center", va="bottom", fontsize=7,
        )


def plot_overview(results: dict) -> str:
    """Four-panel overview — good for paper appendix or slides."""
    _mkdir()
    dbs = list(results.keys())
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (key, label) in zip(axes, CORE_METRICS.items()):
        _bar_chart(ax, dbs, [results[db][key] for db in dbs], label, label)
    model_short = EMBEDDING_MODEL.split("/")[-1]
    fig.suptitle(
        f"Vector DB Benchmark  —  SQuAD  |  {N_DOCS} docs · {N_QUERIES} queries  |  {model_short}",
        fontsize=11, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_individual(results: dict) -> list[str]:
    """One PNG per core metric — drop straight into LaTeX \\includegraphics."""
    _mkdir()
    dbs   = list(results.keys())
    paths = []
    for key, label in CORE_METRICS.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        _bar_chart(ax, dbs, [results[db][key] for db in dbs], label, label)
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, key.replace("_", "-") + ".png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_latency_distribution(results: dict) -> str:
    """Box plot of per-query latency distributions — one box per DB."""
    _mkdir()
    dbs  = list(results.keys())
    data = [results[db]["per_query_latency_ms"] for db in dbs]

    fig, ax = plt.subplots(figsize=(7, 4))
    bp = ax.boxplot(data, tick_labels=dbs, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Query Latency Distribution", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latency (ms)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "latency_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── terminal ──────────────────────────────────────────────────────────────────

def print_table(results: dict) -> None:
    rows = {db: {k: results[db][k] for k in CORE_METRICS} for db in results}
    df   = pd.DataFrame(rows).T.rename(columns=CORE_METRICS)
    w    = 72
    print("\n" + "=" * w)
    print("  CORE RESULTS")
    print("=" * w)
    print(df.to_string())

    lat_rows = {db: {k: results[db][k] for k in LATENCY_METRICS} for db in results}
    df_lat   = pd.DataFrame(lat_rows).T.rename(columns=LATENCY_METRICS)
    print("\n" + "-" * w)
    print("  LATENCY BREAKDOWN")
    print("-" * w)
    print(df_lat.to_string())
    print("=" * w + "\n")


# ── save everything ───────────────────────────────────────────────────────────

def save_all(results: dict, config_meta: dict) -> dict[str, str]:
    """
    Master function — call once after benchmarks finish.
    Returns a dict of {label: filepath} for every file written.
    """
    return {
        "summary_csv":        save_summary_csv(results),
        "full_csv":           save_full_csv(results),
        "latency_stats_csv":  save_latency_stats_csv(results),
        "per_query_csv":      save_latency_csv(results),
        "json":               save_json(results, config_meta),
        "markdown_report":    save_markdown_report(results, config_meta),
        "latex_table":        save_latex_table(results),
        "overview_png":       plot_overview(results),
        "individual_pngs":    str(plot_individual(results)),
        "latency_dist_png":   plot_latency_distribution(results),
    }
