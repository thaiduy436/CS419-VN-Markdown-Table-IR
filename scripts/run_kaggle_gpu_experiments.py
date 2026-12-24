"""Turnkey Kaggle GPU Experiment Suite (Paper-Grade: AdaRow-MD + Dual-Protocol + Cross-Benchmark).

Publication-grade, 100% leak-free, symmetric evaluation suite targeting top-tier IR/NLP venues
(ECIR / CIKM / EMNLP Findings / ACM TALLIP / ICISN) and CS419 full-focus requirements:

  1. Sparse Coordinate (CS419):
       - BM25-Flat (Raw, Tuned)
       - P-BM25F (+Phrase-IDF, Fielded Coordinate Index)
  2. Complete SOTA Dense & Learned-Sparse Baselines (FP16 multi-GPU, length-sorted):
       - Dense: halong_embedding (Raw MD, 512)
       - Dense: intfloat/multilingual-e5-large (Raw MD, 512)          [ICISN 2026 #2]
       - Dense: BAAI/bge-m3 Dense (Raw MD, 1024)                      [ACL 2024]
       - Sparse: BAAI/bge-m3 Learned Lexical (sparse_linear.pt, 1024) [ACL 2024]
       - Hybrid: BAAI/bge-m3 Native Dense+Lexical (Dev alpha)         [ACL 2024]
       - Dense: GreenNode/GreenNode-Embedding-Large-VN-V1 (1024)      [ICISN 2026 #1 In-Domain]
  3. CS419 Section 4 Vector ANN Benchmark:
       - FAISS IndexFlatIP vs IndexIVFFlat vs IndexHNSWFlat (build time, RAM, latency, Recall@10)
  4. Stage 1 Hybrid Fusion:
       - Hybrid RRF (P-BM25F + bge-m3 Dense, k=60)
       - Hybrid Convex ZS (P-BM25F + bge-m3 Dense, Dev alpha)         -> Primary Stage-1 Pool (K=30)
       - Hybrid Convex (P-BM25F + GreenNode-VN, Dev alpha)            -> In-Domain Stage-1 Pool (K=30)
  5. Stage 2 100% SYMMETRIC Controlled Ablation (BOTH standalone AND + S1 beta for EVERY variant!):
       - Zero-Shot (BAAI/bge-reranker-v2-m3, Top-K=30):
           * Raw Full MD                   (+ Raw Full MD + S1 beta)
           * Fixed Phi_Row (Top-3 KV)      (+ Fixed Phi_Row + S1 beta)
           * AdaRow-MD (Native MD Reorder) (+ AdaRow-MD + S1 beta)
           * AdaRow-MD+Val                 (+ AdaRow-MD+Val + S1 beta)
       - Pure-PyTorch Controlled 3-Way LoRA (--run-lora, 1,500 disjoint train queries, epochs=2,
         0 doc/query overlap with Dev/Test, identical triples & hyperparams):
           * CoG-TabIR LoRA (Raw Full MD)  (+ LoRA Raw Full MD + S1 beta)
           * CoG-TabIR LoRA (AdaRow-MD)    (+ LoRA AdaRow-MD + S1 beta)
           * CoG-TabIR LoRA (AdaRow-MD+Val)(+ LoRA AdaRow-MD+Val + S1 beta)
       - Peak SOTA Ceiling (GreenNode-VN Stage 1 + Best AdaRow LoRA + Dev beta)
  6. Dual-Protocol GN-TRVN Reporting:
       - Protocol A: Hard Full-Corpus (44,678 docs, 1,000 uniform Test queries)
       - Protocol B: Official ICISN 2026 Test-Corpus (8,936 unique test docs, Hit@1/5/10/20 + MAP)
  7. Stratified Long-Table Stress Test (exact XLM-R token buckets: <=300, 301-512, >512 tok)
     + High-ICF Value Subset (n=156) + Paired t-test & Wilcoxon significance tests.
  8. Zero-Shot Cross-Benchmark Generalization:
       - FeTaQA (Nan et al., TACL 2022 — ~2,003 English Wikipedia tables, 500 queries)
       - Open-ViTabQA (Dao et al., KBS 2025 — Vietnamese Wikipedia tables, if present)
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vn_table_ir.data_loader import load_gntrvn_benchmark
from vn_table_ir.dense_indexer import (
    BGEM3DenseLexicalEncoder,
    CrossEncoderReranker,
    DenseBiEncoder,
    VectorIndexBenchmark,
    search_lexical_csr,
    train_lora_reranker,
)
from vn_table_ir.evaluator import (
    average_precision,
    f1_set,
    ndcg_at_k,
    precision_at_k,
    precision_set,
    recall_at_k,
    recall_set,
    reciprocal_rank_at_k,
)
from vn_table_ir.hybrid_fusion import (
    calibrate_convex_alpha_on_dev,
    calibrate_stage2_beta_on_dev,
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
    reciprocal_rank_fusion,
)
from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.markdown_parser import MarkdownDocumentParser
from vn_table_ir.models import BM25FlatRetriever, StructuredValueBM25FRetriever
from vn_table_ir.open_vitabqa_loader import load_fetaqa_benchmark, load_open_vitabqa_benchmark
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import ParsedDocument, Zone
from vn_table_ir.table_serializer import (
    build_adaptive_native_markdown,
    build_row_focused_evidence,
)
from vn_table_ir.term_selector import TermSelector
from vn_table_ir.vn_tokenizer import VietnameseTokenizer


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
_MD_PIPE_SEP_RE = re.compile(r"[|:]?-{2,}[|:]?|\|")


def _cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Data Download Helper (auto-fetch GN-TRVN Parquets if absent on Kaggle)
# ---------------------------------------------------------------------------
def ensure_gntrvn_files(data_dir: Path) -> None:
    required = {
        "corpus.parquet": "corpus/test-00000-of-00001.parquet",
        "queries.parquet": "queries/test-00000-of-00001.parquet",
        "qrels_train.parquet": "qrels/train-00000-of-00001.parquet",
        "qrels_test-00000-of-00001.parquet": "qrels/test-00000-of-00001.parquet",
    }
    missing = [name for name in required if not (data_dir / name).exists()]
    if not missing:
        return
    print(f"[Download] Missing {missing} in {data_dir}; fetching from Hugging Face...")
    data_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    repo_id = "GreenNode/GreenNode-Table-Markdown-Retrieval-VN"
    for local_name in missing:
        remote_file = required[local_name]
        try:
            src = hf_hub_download(repo_id=repo_id, filename=remote_file, repo_type="dataset")
        except Exception:
            alt_map = {
                "corpus/test-00000-of-00001.parquet": "corpus.parquet",
                "queries/test-00000-of-00001.parquet": "queries.parquet",
                "qrels/train-00000-of-00001.parquet": "qrels_train.parquet",
            }
            src = hf_hub_download(
                repo_id=repo_id,
                filename=alt_map.get(remote_file, remote_file),
                repo_type="dataset",
            )
        target = data_dir / local_name
        target.write_bytes(Path(src).read_bytes())
        print(f"  Saved {target}")


# ---------------------------------------------------------------------------
# Ranking Evaluation & Statistical Significance Helpers
# ---------------------------------------------------------------------------
def _filter_ranked_set(
    ranked_list: Sequence[Tuple[str, float]],
    tau: float,
    max_set_size: int = 20,
) -> List[str]:
    if not ranked_list:
        return []
    s_max = ranked_list[0][1]
    s_min = ranked_list[-1][1]
    selected = [ranked_list[0][0]]
    if s_max > 0.0 and s_min >= 0.0:
        thresh = tau * s_max
        for did, sc in ranked_list[1:max_set_size]:
            if sc >= thresh:
                selected.append(did)
            else:
                break
    else:
        span = max(s_max - s_min, 1e-9)
        for did, sc in ranked_list[1:max_set_size]:
            if (sc - s_min) / span >= tau:
                selected.append(did)
            else:
                break
    return selected


def calibrate_tau_ranked(
    dev_rankings: Dict[str, Sequence[Tuple[str, float]]],
    dev_qrels: Dict[str, Dict[str, int]],
    tau_grid: Sequence[float] = (0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.98, 1.00),
    max_set_size: int = 20,
) -> float:
    best_tau, best_f1 = 0.95, -1.0
    for tau in tau_grid:
        f1s = []
        for qid, rlist in dev_rankings.items():
            rel = dev_qrels.get(qid, {})
            if not rel:
                continue
            ret = _filter_ranked_set(rlist, tau, max_set_size=max_set_size)
            f1s.append(f1_set(ret, rel))
        m_f1 = float(np.mean(f1s)) if f1s else 0.0
        if m_f1 > best_f1:
            best_f1 = m_f1
            best_tau = float(tau)
    return best_tau


def compute_dev_map(
    rankings: Dict[str, Sequence[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
) -> float:
    aps = []
    for qid, rel in qrels.items():
        if not rel or qid not in rankings:
            continue
        aps.append(average_precision([d for d, _ in rankings[qid]], rel, max_k=None))
    return float(np.mean(aps)) if aps else 0.0


def eval_ranked_lists(
    model_name: str,
    rankings: Dict[str, Sequence[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    tau: float = 0.95,
    max_set_size: int = 20,
) -> Tuple[Dict, Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    per_q: Dict[str, Dict[str, float]] = {}
    cat_buckets: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    metric_names = ["MAP", "P", "R", "F1", "P@1", "R@5", "R@10", "R@20", "R@30", "MRR@10", "NDCG@10"]

    for qid, _, qcat in queries:
        rel = qrels.get(qid, {})
        if not rel:
            continue
        rlist = rankings.get(qid, [])
        r_ids = [d for d, _ in rlist]
        ret_set = _filter_ranked_set(rlist, tau, max_set_size=max_set_size)
        m = {
            "MAP": average_precision(r_ids, rel, max_k=None),
            "P": precision_set(ret_set, rel),
            "R": recall_set(ret_set, rel),
            "F1": f1_set(ret_set, rel),
            "P@1": precision_at_k(r_ids, rel, 1),
            "R@5": recall_at_k(r_ids, rel, 5),
            "R@10": recall_at_k(r_ids, rel, 10),
            "R@20": recall_at_k(r_ids, rel, 20),
            "R@30": recall_at_k(r_ids, rel, 30),
            "MRR@10": reciprocal_rank_at_k(r_ids, rel, 10),
            "NDCG@10": ndcg_at_k(r_ids, rel, 10),
        }
        per_q[qid] = m
        cat_buckets[qcat].append(m)

    summary = {"Model": model_name, "tau": round(tau, 3)}
    for k in metric_names:
        summary[k] = round(float(np.mean([v[k] for v in per_q.values()])), 4) if per_q else 0.0

    by_cat: Dict[str, Dict[str, float]] = {}
    for cat, mlist in cat_buckets.items():
        by_cat[cat] = {
            "count": len(mlist),
            **{k: round(float(np.mean([v[k] for v in mlist])), 4) for k in metric_names},
        }
    return summary, per_q, by_cat


def sig_test_pair(
    name_a: str,
    pq_a: Dict[str, Dict[str, float]],
    name_b: str,
    pq_b: Dict[str, Dict[str, float]],
    metric: str = "MAP",
    qids_filter: Optional[Set[str]] = None,
    subset_label: str = "ALL",
) -> Dict:
    shared = sorted(set(pq_a.keys()) & set(pq_b.keys()))
    if qids_filter is not None:
        shared = [q for q in shared if q in qids_filter]
    if not shared:
        return {
            "subset": subset_label,
            "proposed": name_a,
            "baseline": name_b,
            "metric": metric,
            "n_queries": 0,
            "baseline_mean": 0.0,
            "proposed_mean": 0.0,
            "rel_gain_pct": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "t_pvalue": 1.0,
            "wilcoxon_pvalue": 1.0,
            "significance": "ns",
        }
    a = np.array([pq_a[q][metric] for q in shared], dtype=np.float64)
    b = np.array([pq_b[q][metric] for q in shared], dtype=np.float64)
    diff = a - b
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    rel = ((mean_a - mean_b) / mean_b * 100.0) if mean_b > 1e-12 else 0.0
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if np.allclose(diff, 0.0):
        t_p, w_p = 1.0, 1.0
    else:
        t_p = float(stats.ttest_rel(a, b).pvalue)
        try:
            w_p = float(stats.wilcoxon(diff, zero_method="wilcox").pvalue)
        except ValueError:
            w_p = 1.0
    stars = "***" if t_p < 0.001 else ("**" if t_p < 0.01 else ("*" if t_p < 0.05 else "ns"))
    return {
        "subset": subset_label,
        "proposed": name_a,
        "baseline": name_b,
        "metric": metric,
        "n_queries": len(shared),
        "baseline_mean": round(mean_b, 4),
        "proposed_mean": round(mean_a, 4),
        "rel_gain_pct": round(rel, 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "t_pvalue": float(f"{t_p:.3e}"),
        "wilcoxon_pvalue": float(f"{w_p:.3e}"),
        "significance": stars,
    }


def filter_rankings_to_subset(
    rankings: Dict[str, List[Tuple[str, float]]],
    allowed_docs: Set[str],
    top_k: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    """Restrict ranked lists to an allowed document subset (e.g. 8,936 ICISN test docs)."""
    return {
        qid: [(d, sc) for d, sc in rlist if d in allowed_docs][:top_k]
        for qid, rlist in rankings.items()
    }


# ---------------------------------------------------------------------------
# Sparse Index Builder Helpers
# ---------------------------------------------------------------------------
def build_sparse_structures(docs: Sequence[Tuple[str, str, str]], min_df: int = 2):
    t0 = time.perf_counter()
    raw_tok = VietnameseTokenizer(use_compound_segmentation=False, use_equivalence_classes=False, remove_stopwords=True)
    parsed_flat = []
    for i, (did, title, txt) in enumerate(docs):
        full = f"{title}\n{txt}" if title else txt
        toks = raw_tok.tokenize(_MD_PIPE_SEP_RE.sub(" ", full))
        parsed_flat.append(
            ParsedDocument(
                doc_id=did,
                int_id=i,
                title=title,
                raw_text=txt,
                outside_text=full,
                tables=[],
                outside_tokens=toks,
                outside_values=[],
                zone_lengths={int(Zone.OUTSIDE): len(toks), 1: 0, 2: 0, 3: 0},
                total_tokens=len(toks),
            )
        )
    raw_index = CoordinateInvertedIndex().build(parsed_flat, store_occurrences=False)
    qp_raw = QueryProcessor(tokenizer=raw_tok, vocab=set(raw_index.postings.keys()))
    print(f"  Raw Flat Index ({len(docs):,} docs) built in {time.perf_counter()-t0:.1f}s")

    t1 = time.perf_counter()
    tok = VietnameseTokenizer(use_compound_segmentation=True, use_equivalence_classes=True, remove_stopwords=True)
    parser = MarkdownDocumentParser(tokenizer=tok, enable_stub_forward_fill=True, enable_header_unit_inheritance=True)
    parsed_docs = [parser.parse(did, i, txt, title) for i, (did, title, txt) in enumerate(docs)]

    sel = TermSelector(min_df=min_df, max_df_ratio=0.45, protect_header_stub=True, protect_typed_tokens=True)
    sel.fit(parsed_docs)
    for d in parsed_docs:
        sel.filter_document(d)

    struct_index = CoordinateInvertedIndex().build(parsed_docs, store_occurrences=True)
    qp_struct = QueryProcessor(tokenizer=tok, vocab=set(struct_index.postings.keys()))
    print(f"  Structured Coordinate Index ({len(docs):,} docs) built in {time.perf_counter()-t1:.1f}s")
    return raw_index, qp_raw, struct_index, qp_struct, parsed_docs


# ---------------------------------------------------------------------------
# Visualization Suite (fig7, fig8, fig9, fig10 — 300 DPI)
# ---------------------------------------------------------------------------
def plot_gpu_figures(
    summary_df: pd.DataFrame,
    ann_rows: List[Dict],
    eff_rows: List[Dict],
    long_table_rows: List[Dict],
    icisn_rows: List[Dict],
    fig_dir: Path,
    candidate_k: int = 30,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # fig7: Horizontal Grouped Bar Chart (full 44,678-doc comparison)
    n_models = len(summary_df)
    fig_h = max(7.2, 0.50 * n_models + 1.4)
    fig, ax = plt.subplots(figsize=(13.8, fig_h), dpi=300)
    models = summary_df["Model"].tolist()[::-1]
    y = np.arange(n_models)
    h = 0.26
    for i, (m, col) in enumerate(zip(["MAP", "NDCG@10", "R@10"], ["#0284C7", "#E11D48", "#16A34A"])):
        vals = summary_df[m].values[::-1]
        bars = ax.barh(y + (1 - i) * h, vals, h, label=m, color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(v + 0.005, b.get_y() + b.get_height() / 2.0, f"{v:.4f}", va="center", ha="left", fontsize=7.0)
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=8.3)
    ax.set_xlabel("Score (GN-TRVN Hard Full Corpus: 44,678 Docs, 1,000 Uniform Test Queries)", fontweight="bold")
    max_v = float(summary_df[["MAP", "NDCG@10", "R@10"]].values.max())
    ax.set_xlim(0, min(1.08, max_v + 0.13))
    ax.set_title("CoG-TabIR (AdaRow-MD): Full SOTA Comparison & Symmetric Ablation", fontweight="bold", pad=12)
    ax.legend(ncol=3, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_cog_tabir_full_ablation.png", dpi=300)
    plt.close(fig)

    # fig8: FAISS FlatIP vs IVF vs HNSW (matching colors & clean annotations)
    if ann_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), dpi=300)
        adf = pd.DataFrame(ann_rows)
        for itype, col, mk in [
            ("IndexFlatIP (Exact)", "#334155", "s"),
            ("IndexIVFFlat", "#0284C7", "o"),
            ("IndexHNSWFlat", "#E11D48", "^"),
        ]:
            sub = adf[adf["index_type"] == itype]
            if not sub.empty:
                ax1.plot(sub["mean_ms"], sub["recall_at_10_vs_flat"], marker=mk, markersize=8, linewidth=2.2, color=col, label=itype)
                for idx_r, (_, row) in enumerate(sub.iterrows()):
                    if itype == "IndexFlatIP (Exact)":
                        xy_off = (-55, -14)
                        lbl = f"FlatIP ({row['mean_ms']:.1f}ms)"
                    elif itype == "IndexIVFFlat":
                        lbl = row["param"].replace("nlist=256, ", "")
                        xy_off = (6, -13 if idx_r % 2 == 0 else -16)
                    else:
                        lbl = row["param"].replace("M=32, ", "")
                        xy_off = (-6, 10) if idx_r == 0 else ((-20, 10) if idx_r == 1 else (6, 4))
                    ax1.annotate(
                        lbl,
                        (row["mean_ms"], row["recall_at_10_vs_flat"]),
                        textcoords="offset points",
                        xytext=xy_off,
                        fontsize=8.0,
                        color=col,
                        fontweight="bold",
                    )
        ax1.set_xscale("log")
        ax1.set_xlabel("Mean Query Latency (ms, log scale)", fontweight="bold")
        ax1.set_ylabel("Recall@10 vs Exact FlatIP", fontweight="bold")
        ax1.set_ylim(0.58, 1.05)
        ax1.set_title("Đánh đổi Tốc độ – Độ phủ: FlatIP vs IVF vs HNSW", fontweight="bold")
        ax1.legend(loc="lower right", frameon=True)

        idx_order = ["IndexFlatIP (Exact)", "IndexIVFFlat", "IndexHNSWFlat"]
        idx_colors = {"IndexFlatIP (Exact)": "#334155", "IndexIVFFlat": "#0284C7", "IndexHNSWFlat": "#E11D48"}
        unique_idx = (
            adf.groupby("index_type", as_index=False)[["build_time_sec", "memory_mb_est"]]
            .first()
            .set_index("index_type")
            .reindex([k for k in idx_order if k in set(adf["index_type"])])
            .reset_index()
        )
        bar_cols = [idx_colors.get(t, "#475569") for t in unique_idx["index_type"]]
        ax2.bar(unique_idx["index_type"], unique_idx["memory_mb_est"], color=bar_cols, alpha=0.9)
        for i, row in unique_idx.iterrows():
            ax2.text(i, row["memory_mb_est"] + 2, f"{row['memory_mb_est']:.1f} MB\n({row['build_time_sec']:.1f}s)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_ylabel("RAM Chỉ mục Ước tính (MB)", fontweight="bold")
        ax2.set_ylim(0, float(unique_idx["memory_mb_est"].max()) * 1.25)
        ax2.set_title("Bộ nhớ & Thời gian Dựng Chỉ mục Vector", fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig8_faiss_ivf_vs_hnsw.png", dpi=300)
        plt.close(fig)

    # fig9: Stage-2 Efficiency & Accuracy Tradeoff
    if eff_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
        edf = pd.DataFrame(eff_rows)
        palette = ["#64748B", "#0EA5E9", "#16A34A", "#0284C7", "#475569", "#15803D", "#E11D48"]
        cols = [palette[i % len(palette)] for i in range(len(edf))]
        x = np.arange(len(edf))

        ax1.bar(x, edf["mean_tokens"], color=cols, edgecolor="white")
        for i, row in edf.iterrows():
            ax1.text(i, row["mean_tokens"] + 5, f"{row['mean_tokens']:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(edf["variant"], rotation=24, ha="right", fontsize=8.0)
        ax1.set_ylabel("Mean Tokens / Pair (q, d)", fontweight="bold")
        ax1.set_ylim(0, float(edf["mean_tokens"].max()) * 1.22)
        ax1.set_title("Ngân sách Token Đầu vào Cross-Encoder (Stage 2)", fontweight="bold")

        ax2.bar(x, edf["ms_per_query"], color=cols, edgecolor="white")
        for i, row in edf.iterrows():
            ax2.text(i, row["ms_per_query"] + 2, f"{row['ms_per_query']:.0f}ms\nMAP={row['MAP']:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(edf["variant"], rotation=24, ha="right", fontsize=8.0)
        ax2.set_ylabel("Latency Rerank (ms / query)", fontweight="bold")
        ax2.set_ylim(0, float(edf["ms_per_query"].max()) * 1.30)
        ax2.set_title(f"Độ trễ Rerank & Chất lượng (Top-K={candidate_k})", fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig9_row_pruning_efficiency.png", dpi=300)
        plt.close(fig)

    # fig10: Long-Table Stress Test (Left) + Official ICISN 8,936-doc Protocol (Right)
    if long_table_rows or icisn_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)
        if long_table_rows:
            ldf = pd.DataFrame(long_table_rows)
            buckets = ldf["bucket"].unique().tolist()
            m_names = ldf["model"].unique().tolist()
            x = np.arange(len(buckets))
            w = 0.82 / max(len(m_names), 1)
            cols = ["#64748B", "#0284C7", "#16A34A", "#E11D48", "#7C3AED", "#F59E0B"]
            for i, mn in enumerate(m_names):
                sub = ldf[ldf["model"] == mn].set_index("bucket").reindex(buckets)
                vals = sub["MAP"].values
                bars = ax1.bar(x + (i - (len(m_names) - 1) / 2.0) * w, vals, w, label=mn, color=cols[i % len(cols)], edgecolor="white")
                for b, v in zip(bars, vals):
                    if not np.isnan(v):
                        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
            ax1.set_xticks(x)
            ax1.set_xticklabels(buckets, fontsize=8.5)
            ax1.set_ylabel("MAP", fontweight="bold")
            ax1.set_ylim(0, min(1.12, float(ldf["MAP"].max()) + 0.28))
            ax1.set_title("Phân tầng Độ dài Bảng (Exact XLM-R Tokens) & High-ICF", fontweight="bold")
            ax1.legend(fontsize=7.2, ncol=2, loc="upper left", frameon=True)

        if icisn_rows:
            idf = pd.DataFrame(icisn_rows)
            # Pick key representative models for clean visual
            if len(idf) > 9:
                idf = idf.iloc[-9:]
            y = np.arange(len(idf))
            h = 0.27
            for i, (m, col) in enumerate(zip(["P@1", "R@5", "R@10"], ["#0284C7", "#F59E0B", "#16A34A"])):
                vals = idf[m].values
                ax2.barh(y + (1 - i) * h, vals, h, label=m.replace("P@", "Hit@").replace("R@", "Hit@"), color=col, edgecolor="white")
            ax2.set_yticks(y)
            ax2.set_yticklabels(idf["Model"], fontsize=7.6)
            ax2.set_xlabel("Hit@K (Official ICISN 2026 Test Corpus: 8,936 Docs)", fontweight="bold")
            ax2.set_xlim(0, 1.05)
            ax2.set_title("Đối chiếu Giao thức ICISN 2026 (8,936 Docs)", fontweight="bold")
            ax2.legend(ncol=3, loc="lower right", fontsize=8.0, frameon=True)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig10_long_table_and_icisn_protocol.png", dpi=300)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Stage-2 Reranking Runner (Supports raw | phi_row | adarow_md | adarow_md_val)
# ---------------------------------------------------------------------------
def build_evidence_text(
    did: str,
    qtxt: str,
    qid: str,
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, ParsedDocument],
    doc_int_map: Dict[str, int],
    struct_index: CoordinateInvertedIndex,
    qp_struct: QueryProcessor,
    top_m_rows: int,
    ada_max_chars: int,
    mode: str,  # "raw" | "phi_row" | "adarow_md" | "adarow_md_val"
    plan_cache: Optional[Dict[str, object]] = None,
) -> str:
    if mode == "raw":
        return raw_doc_map.get(did, "")
    pd_doc = parsed_doc_map.get(did)
    if pd_doc is None:
        return raw_doc_map.get(did, "")
    if plan_cache is not None and qid in plan_cache:
        plan = plan_cache[qid]
    else:
        plan = qp_struct.analyze(qtxt, query_id=qid)
        if plan_cache is not None:
            plan_cache[qid] = plan
    if mode == "phi_row":
        ev_txt, _, _ = build_row_focused_evidence(
            parsed_doc=pd_doc,
            index=struct_index,
            doc_int_id=doc_int_map[did],
            plan=plan,
            top_m=top_m_rows,
            include_value_tags=False,
        )
        return ev_txt
    # AdaRow-MD or AdaRow-MD+Val (Native Markdown row-reordering & budget-aware pruning)
    ev_txt, _, _, _ = build_adaptive_native_markdown(
        parsed_doc=pd_doc,
        index=struct_index,
        doc_int_id=doc_int_map[did],
        plan=plan,
        max_chars=ada_max_chars,
        min_rows=top_m_rows,
        include_value_tags=(mode == "adarow_md_val"),
    )
    return ev_txt


def run_stage2_rerank(
    reranker: CrossEncoderReranker,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, ParsedDocument],
    doc_int_map: Dict[str, int],
    struct_index: CoordinateInvertedIndex,
    qp_struct: QueryProcessor,
    candidate_k: int,
    top_m_rows: int,
    ada_max_chars: int,
    mode: str,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, float]]:
    """Rerank Top-K candidates per query and return (reranked_dict, efficiency_stats)."""
    all_pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[str, int, int, List[str]]] = []
    plan_cache: Dict[str, object] = {}

    t_prep = time.perf_counter()
    for qid, qtxt, _ in queries:
        cands = stage1_rankings.get(qid, [])[:candidate_k]
        cand_ids = [d for d, _ in cands]
        start_ix = len(all_pairs)
        for did in cand_ids:
            ev_txt = build_evidence_text(
                did=did,
                qtxt=qtxt,
                qid=qid,
                raw_doc_map=raw_doc_map,
                parsed_doc_map=parsed_doc_map,
                doc_int_map=doc_int_map,
                struct_index=struct_index,
                qp_struct=qp_struct,
                top_m_rows=top_m_rows,
                ada_max_chars=ada_max_chars,
                mode=mode,
                plan_cache=plan_cache,
            )
            all_pairs.append((qtxt, ev_txt))
        spans.append((qid, start_ix, len(all_pairs), cand_ids))
    prep_ms = (time.perf_counter() - t_prep) * 1000.0

    scores, tele = reranker.score_pairs(all_pairs)
    reranked: Dict[str, List[Tuple[str, float]]] = {}
    for qid, s_ix, e_ix, cand_ids in spans:
        sub = list(zip(cand_ids, scores[s_ix:e_ix]))
        sub.sort(key=lambda x: x[1], reverse=True)
        tail = [(d, sc - 1000.0) for d, sc in stage1_rankings.get(qid, [])[candidate_k:]]
        reranked[qid] = sub + tail

    eff = {
        "mode": mode,
        "mean_tokens": tele["mean_tokens"],
        "prep_ms_per_query": round(prep_ms / max(len(queries), 1), 2),
        "gpu_ms_per_query": round(tele["total_ms"] / max(len(queries), 1), 2),
        "ms_per_query": round((prep_ms + tele["total_ms"]) / max(len(queries), 1), 2),
    }
    return reranked, eff


# ---------------------------------------------------------------------------
# Cross-Benchmark Zero-Shot Evaluator (FeTaQA & Open-ViTabQA)
# ---------------------------------------------------------------------------
def evaluate_zero_shot_benchmark(
    bench,
    bge_max_length: int,
    bge_batch_size: int,
    rerank_batch_size: int,
    candidate_k: int,
    top_m_rows: int,
    ada_max_chars: int,
    alpha_zs: float,
    beta_zs: float,
    lora_adarow_dir: Optional[Path] = None,
    lora_raw_dir: Optional[Path] = None,
) -> Dict:
    """Evaluate zero-shot generalization on an external table benchmark (FeTaQA / Open-ViTabQA)."""
    print(f"\n[Cross-Benchmark Zero-Shot] {bench.name}")
    raw_idx, qp_raw, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=1)
    doc_ids = [d[0] for d in bench.docs]
    doc_int_map = {did: i for i, did in enumerate(doc_ids)}
    raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
    parsed_doc_map = {d.doc_id: d for d in parsed_docs}
    raw_texts = [raw_doc_map[did] for did in doc_ids]
    qids = [q[0] for q in bench.test_queries]
    qtexts = [q[1] for q in bench.test_queries]

    bm25_raw = BM25FlatRetriever(raw_idx, qp_raw, k1=0.9, b=0.7, name="BM25-Flat")
    p_bm25f = StructuredValueBM25FRetriever(
        struct_idx, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
        lam_phr=0.35, lam_row=0.0, lam_val=0.0,
        enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        name="P-BM25F",
    )
    sp_raw = {qid: [(r.doc_id, float(r.score)) for r in bm25_raw.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
    sp_pbm25f = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}

    bge = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=bge_max_length, batch_size=bge_batch_size)
    d_emb = bge.encode(raw_texts, is_query=False, show_progress=False)
    q_emb = bge.encode(qtexts, is_query=True, show_progress=False)
    vidx = VectorIndexBenchmark(d_emb, doc_ids)
    sc, ix, _, _ = vidx.search_flat_exact(q_emb, top_k=100)
    dn_bge = vidx.to_ranked_lists(qids, sc, ix)
    del bge, d_emb, vidx
    _cleanup_gpu()

    s1_hyb = {qid: convex_score_fusion(sp_pbm25f[qid], dn_bge[qid], alpha=alpha_zs, top_k=100) for qid in qids}

    rr_zs = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=rerank_batch_size)
    # Exact token length bucket check for gold docs (> 512 tokens vs <= 512 tokens)
    gold_tok_lens: Dict[str, int] = {}
    for qid, qtxt, _ in bench.test_queries:
        gold_id = next(iter(bench.test_qrels[qid].keys()))
        toks = rr_zs.tokenizer(qtxt, raw_doc_map[gold_id], truncation=False, add_special_tokens=True)["input_ids"]
        gold_tok_lens[qid] = len(toks)
    long_qids = {qid for qid, L in gold_tok_lens.items() if L > 512}
    print(f"  Gold doc exact XLM-R tokens: mean={np.mean(list(gold_tok_lens.values())):.1f} | >512 tok: {len(long_qids)}/{len(qids)}")

    s2_zs_raw, eff_raw = run_stage2_rerank(rr_zs, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, top_m_rows, ada_max_chars, mode="raw")
    s2_zs_ada, eff_ada = run_stage2_rerank(rr_zs, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, top_m_rows, ada_max_chars, mode="adarow_md")
    del rr_zs
    _cleanup_gpu()

    s2_zs_raw_fused = {qid: fuse_stage1_stage2_candidates(s1_hyb[qid], s2_zs_raw[qid], candidate_k, beta_zs) for qid in qids}
    s2_zs_ada_fused = {qid: fuse_stage1_stage2_candidates(s1_hyb[qid], s2_zs_ada[qid], candidate_k, beta_zs) for qid in qids}

    rankings_map: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "BM25-Flat": sp_raw,
        "P-BM25F (+Phrase-IDF)": sp_pbm25f,
        f"Dense: bge-m3 ({bge_max_length})": dn_bge,
        f"Hybrid Convex (α={alpha_zs:.2f})": s1_hyb,
        "S1 + Reranker-ZS (Raw Full MD)": s2_zs_raw,
        "S1 + Reranker-ZS (AdaRow-MD)": s2_zs_ada,
        f"S1 + Reranker-ZS (Raw Full MD + β={beta_zs:.2f})": s2_zs_raw_fused,
        f"CoG-TabIR ZS (AdaRow-MD + β={beta_zs:.2f})": s2_zs_ada_fused,
    }

    # Optional cross-domain zero-shot transfer of GN-TRVN-trained LoRA rerankers
    if lora_raw_dir is not None and (lora_raw_dir / "config.json").exists():
        rr_lr = CrossEncoderReranker(str(lora_raw_dir), max_length=512, batch_size=rerank_batch_size)
        s2_lr_raw, _ = run_stage2_rerank(rr_lr, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, top_m_rows, ada_max_chars, mode="raw")
        rankings_map["Transfer GN-LoRA (Raw Full MD)"] = s2_lr_raw
        del rr_lr
        _cleanup_gpu()
    if lora_adarow_dir is not None and (lora_adarow_dir / "config.json").exists():
        rr_la = CrossEncoderReranker(str(lora_adarow_dir), max_length=512, batch_size=rerank_batch_size)
        s2_lr_ada, _ = run_stage2_rerank(rr_la, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, top_m_rows, ada_max_chars, mode="adarow_md")
        rankings_map["Transfer GN-LoRA (AdaRow-MD)"] = s2_lr_ada
        del rr_la
        _cleanup_gpu()

    rows = []
    pq_map = {}
    for lbl, rdict in rankings_map.items():
        summ, pq, _ = eval_ranked_lists(lbl, rdict, bench.test_queries, bench.test_qrels, tau=0.95)
        rows.append(summ)
        pq_map[lbl] = pq
        print(f"  [Ext] {lbl:46s} | MAP={summ['MAP']:.4f} | P@1={summ['P@1']:.4f} | R@10={summ['R@10']:.4f} | NDCG@10={summ['NDCG@10']:.4f}")

    ext_sigs = [
        sig_test_pair("S1 + Reranker-ZS (AdaRow-MD)", pq_map["S1 + Reranker-ZS (AdaRow-MD)"], "S1 + Reranker-ZS (Raw Full MD)", pq_map["S1 + Reranker-ZS (Raw Full MD)"], subset_label="ALL"),
        sig_test_pair("S1 + Reranker-ZS (AdaRow-MD)", pq_map["S1 + Reranker-ZS (AdaRow-MD)"], "S1 + Reranker-ZS (Raw Full MD)", pq_map["S1 + Reranker-ZS (Raw Full MD)"], qids_filter=long_qids, subset_label="LONG>512"),
    ]
    if "Transfer GN-LoRA (AdaRow-MD)" in pq_map and "Transfer GN-LoRA (Raw Full MD)" in pq_map:
        ext_sigs.append(sig_test_pair("Transfer GN-LoRA (AdaRow-MD)", pq_map["Transfer GN-LoRA (AdaRow-MD)"], "Transfer GN-LoRA (Raw Full MD)", pq_map["Transfer GN-LoRA (Raw Full MD)"], subset_label="ALL"))
        ext_sigs.append(sig_test_pair("Transfer GN-LoRA (AdaRow-MD)", pq_map["Transfer GN-LoRA (AdaRow-MD)"], "Transfer GN-LoRA (Raw Full MD)", pq_map["Transfer GN-LoRA (Raw Full MD)"], qids_filter=long_qids, subset_label="LONG>512"))

    return {
        "benchmark": bench.name,
        "num_docs": len(bench.docs),
        "num_queries": len(bench.test_queries),
        "long_gt_512_count": len(long_qids),
        "efficiency": [eff_raw, eff_ada],
        "summary_table": rows,
        "significance_tests": ext_sigs,
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run CoG-TabIR Kaggle GPU Experiments (Paper-Grade).")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gntrvn")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "kaggle_gpu_v3")
    parser.add_argument("--max-docs", type=int, default=0, help="0 = full 44,678 GN-TRVN docs")
    parser.add_argument("--dev-queries", type=int, default=300)
    parser.add_argument("--test-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--top-m-rows", type=int, default=3)
    parser.add_argument("--ada-max-chars", type=int, default=1500)
    parser.add_argument("--bge-max-length", type=int, default=1024)
    parser.add_argument("--bge-batch-size", type=int, default=32)
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--skip-halong", action="store_true")
    parser.add_argument("--skip-me5", action="store_true")
    parser.add_argument("--skip-greennode", action="store_true")
    parser.add_argument("--skip-fetaqa", action="store_true")
    parser.add_argument("--run-lora", action="store_true")
    parser.add_argument("--lora-train-queries", type=int, default=1500)
    parser.add_argument("--lora-epochs", type=int, default=2)
    parser.add_argument("--lora-batch-size", type=int, default=8)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--openvitabqa-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ensure_gntrvn_files(args.data_dir)
    max_docs = None if args.max_docs <= 0 else args.max_docs
    bench = load_gntrvn_benchmark(
        raw_dir=args.data_dir,
        max_corpus_docs=max_docs,
        n_dev_queries=args.dev_queries,
        n_test_queries=args.test_queries,
        seed=args.seed,
    )
    print(
        f"=== CoG-TabIR GPU Suite (AdaRow-MD Paper-Grade): {bench.name} | "
        f"Dev={len(bench.dev_queries)} | Test={len(bench.test_queries)} | max_len={args.bge_max_length} | K={args.candidate_k} ==="
    )

    # Identify exact official ICISN 2026 test-split corpus (8,936 docs) for Protocol B reporting
    qr_test_full = pd.read_parquet(args.data_dir / "qrels_test-00000-of-00001.parquet")
    icisn_test_doc_set: Set[str] = set(qr_test_full["corpus-id"].astype(str).unique())

    doc_ids = [d[0] for d in bench.docs]
    doc_int_map = {did: i for i, did in enumerate(doc_ids)}
    raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
    raw_texts = [raw_doc_map[did] for did in doc_ids]

    icisn_indices = [i for i, did in enumerate(doc_ids) if did in icisn_test_doc_set]
    icisn_doc_ids = [doc_ids[i] for i in icisn_indices]
    print(f"  Protocol A (Hard Full Corpus): {len(doc_ids):,} docs | Protocol B (Official ICISN Test Corpus): {len(icisn_doc_ids):,} docs")

    dev_qids = [q[0] for q in bench.dev_queries]
    dev_qtexts = [q[1] for q in bench.dev_queries]
    test_qids = [q[0] for q in bench.test_queries]
    test_qtexts = [q[1] for q in bench.test_queries]

    # 1. Sparse Coordinate Structures (Protocol A + exact Protocol B sub-index)
    print("\n[1/9] Building CS419 Sparse Coordinate Indexes...")
    raw_index, qp_raw, struct_index, qp_struct, parsed_docs = build_sparse_structures(bench.docs)
    parsed_doc_map = {d.doc_id: d for d in parsed_docs}

    bm25_raw = BM25FlatRetriever(raw_index, qp_raw, k1=0.9, b=0.7, name="BM25-Flat (Raw, Tuned)")
    p_bm25f = StructuredValueBM25FRetriever(
        struct_index, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
        lam_phr=0.35, lam_row=0.0, lam_val=0.0,
        enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        name="P-BM25F (+Phrase-IDF)",
    )

    def _get_sparse_cached(cache_name: str, mdl, queries_list, top_k: int = 100):
        cp = cache_dir / f"{cache_name}_{len(doc_ids)}.pkl"
        if cp.exists():
            return pickle.loads(cp.read_bytes())
        out = {
            qid: [(r.doc_id, float(r.score)) for r in mdl.search(qtxt, top_k=top_k, query_id=qid)]
            for qid, qtxt, _ in queries_list
        }
        cp.write_bytes(pickle.dumps(out))
        return out

    sp_raw_dev = _get_sparse_cached("sp_raw_dev", bm25_raw, bench.dev_queries)
    sp_raw_test = _get_sparse_cached("sp_raw_test", bm25_raw, bench.test_queries)
    sp_pbm25f_dev = _get_sparse_cached("sp_pbm25f_dev", p_bm25f, bench.dev_queries)
    sp_pbm25f_test = _get_sparse_cached("sp_pbm25f_test", p_bm25f, bench.test_queries)

    # Exact Protocol B sparse rankings (build compact 8,936-doc index for exact IDF on test split)
    icisn_docs_tuples = [bench.docs[i] for i in icisn_indices]
    sp_icisn_cache = cache_dir / f"sp_icisn_{len(icisn_doc_ids)}.pkl"
    if sp_icisn_cache.exists():
        sp_raw_icisn, sp_pbm25f_icisn = pickle.loads(sp_icisn_cache.read_bytes())
    else:
        r_idx_b, qp_r_b, s_idx_b, qp_s_b, _ = build_sparse_structures(icisn_docs_tuples)
        bm25_b = BM25FlatRetriever(r_idx_b, qp_r_b, k1=0.9, b=0.7)
        pbm25f_b = StructuredValueBM25FRetriever(
            s_idx_b, qp_s_b, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
            lam_phr=0.35, lam_row=0.0, lam_val=0.0, enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        )
        sp_raw_icisn = {qid: [(r.doc_id, float(r.score)) for r in bm25_b.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
        sp_pbm25f_icisn = {qid: [(r.doc_id, float(r.score)) for r in pbm25f_b.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
        sp_icisn_cache.write_bytes(pickle.dumps((sp_raw_icisn, sp_pbm25f_icisn)))

    all_rankings_dev: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "BM25-Flat (Raw, Tuned)": sp_raw_dev,
        "P-BM25F (+Phrase-IDF)": sp_pbm25f_dev,
    }
    all_rankings_test: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "BM25-Flat (Raw, Tuned)": sp_raw_test,
        "P-BM25F (+Phrase-IDF)": sp_pbm25f_test,
    }
    icisn_rankings_test: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "BM25-Flat (Raw, Tuned)": sp_raw_icisn,
        "P-BM25F (+Phrase-IDF)": sp_pbm25f_icisn,
    }

    def _eval_dense_dual(d_emb: np.ndarray, q_dev_emb: np.ndarray, q_test_emb: np.ndarray, label: str):
        vidx = VectorIndexBenchmark(d_emb, doc_ids)
        sc_d, ix_d, _, _ = vidx.search_flat_exact(q_dev_emb, top_k=100)
        sc_t, ix_t, _, _ = vidx.search_flat_exact(q_test_emb, top_k=100)
        r_dev = vidx.to_ranked_lists(dev_qids, sc_d, ix_d)
        r_test = vidx.to_ranked_lists(test_qids, sc_t, ix_t)
        all_rankings_dev[label] = r_dev
        all_rankings_test[label] = r_test

        # Protocol B exact search on 8,936 test docs
        vidx_b = VectorIndexBenchmark(d_emb[icisn_indices], icisn_doc_ids)
        sc_b, ix_b, _, _ = vidx_b.search_flat_exact(q_test_emb, top_k=100)
        r_icisn = vidx_b.to_ranked_lists(test_qids, sc_b, ix_b)
        icisn_rankings_test[label] = r_icisn
        return r_dev, r_test, r_icisn, vidx

    # 2. Vietnamese 512-tok Baseline: halong_embedding
    if not args.skip_halong:
        print("\n[2/9] Encoding halong_embedding (Raw MD, 512)...")
        for cand_model, label in [
            ("hiieu/halong_embedding", "Dense: halong_embedding (Raw MD, 512)"),
            ("contextboxai/halong_embedding", "Dense: halong_embedding (Raw MD, 512)"),
        ]:
            try:
                enc_vn = DenseBiEncoder(cand_model, pooling="mean", max_length=512, batch_size=max(args.bge_batch_size * 2, 64))
                d_emb = enc_vn.encode(raw_texts, is_query=False, cache_path=cache_dir / f"vn512_docs_{len(doc_ids)}.npy")
                q_dev_emb = enc_vn.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"vn512_qdev_{len(dev_qids)}.npy")
                q_test_emb = enc_vn.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"vn512_qtest_{len(test_qids)}.npy")
                _, _, _, v_tmp = _eval_dense_dual(d_emb, q_dev_emb, q_test_emb, label)
                del enc_vn, d_emb, v_tmp
                _cleanup_gpu()
                break
            except Exception as exc:
                print(f"  [WARN] Could not load {cand_model}: {exc}")

    # 2b. ICISN 2026 #2 Baseline: intfloat/multilingual-e5-large
    if not args.skip_me5:
        print("\n[2b/9] Encoding intfloat/multilingual-e5-large (Raw MD, 512 — ICISN 2026 #2 Baseline)...")
        try:
            enc_e5 = DenseBiEncoder(
                "intfloat/multilingual-e5-large",
                pooling="mean",
                query_prefix="query: ",
                doc_prefix="passage: ",
                max_length=512,
                batch_size=max(args.bge_batch_size, 32),
            )
            e5_d = enc_e5.encode(raw_texts, is_query=False, cache_path=cache_dir / f"me5l_docs_{len(doc_ids)}.npy")
            e5_qd = enc_e5.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"me5l_qdev_{len(dev_qids)}.npy")
            e5_qt = enc_e5.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"me5l_qtest_{len(test_qids)}.npy")
            _, _, _, v_tmp = _eval_dense_dual(e5_d, e5_qd, e5_qt, "Dense: mE5-large [ICISN #2] (512)")
            del enc_e5, e5_d, v_tmp
            _cleanup_gpu()
        except Exception as exc:
            print(f"  [WARN] Could not load multilingual-e5-large: {exc}")

    # 3. BAAI/bge-m3 Dense + Official Learned Lexical Sparse (ACL 2024, single pass, max_length=1024)
    ml = args.bge_max_length
    print(f"\n[3/9] Encoding BAAI/bge-m3 Dense + Learned Lexical Sparse (max_length={ml})...")
    bge = BGEM3DenseLexicalEncoder("BAAI/bge-m3", max_length=ml, batch_size=args.bge_batch_size)
    bge_q_dev, bge_q_dev_lex = bge.encode_dense_and_lexical(
        dev_qtexts,
        dense_cache=cache_dir / f"bge_qdev_ml{ml}_{len(dev_qids)}.npy",
        lexical_cache=cache_dir / f"bge_qdev_lex_ml{ml}_{len(dev_qids)}.npz",
    )
    bge_q_test, bge_q_test_lex = bge.encode_dense_and_lexical(
        test_qtexts,
        dense_cache=cache_dir / f"bge_qtest_ml{ml}_{len(test_qids)}.npy",
        lexical_cache=cache_dir / f"bge_qtest_lex_ml{ml}_{len(test_qids)}.npz",
    )
    bge_d_raw, bge_d_lex = bge.encode_dense_and_lexical(
        raw_texts,
        dense_cache=cache_dir / f"bge_docs_raw_ml{ml}_{len(doc_ids)}.npy",
        lexical_cache=cache_dir / f"bge_docs_lex_ml{ml}_{len(doc_ids)}.npz",
    )

    bge_raw_label = f"Dense: bge-m3 Dense ({ml})"
    dn_raw_dev, dn_raw_test, dn_raw_icisn, vidx_raw = _eval_dense_dual(bge_d_raw, bge_q_dev, bge_q_test, bge_raw_label)

    # 4. CS419 Section 4 FAISS ANN Benchmark (FlatIP vs IVFFlat vs HNSWFlat)
    print("\n[4/9] Benchmarking FAISS IndexFlatIP vs IndexIVFFlat vs IndexHNSWFlat...")
    ann_rows = vidx_raw.run_ivf_vs_hnsw_benchmark(bge_q_test[:500], top_k=10)
    for row in ann_rows:
        print(f"  {row['index_type']:20s} | {row['param']:20s} | Recall@10={row['recall_at_10_vs_flat']:.4f} | Mean={row['mean_ms']:.3f}ms | RAM={row['memory_mb_est']}MB")
    del bge, bge_d_raw, vidx_raw
    _cleanup_gpu()

    # BGE-M3 Official Learned Lexical Sparse + Native Hybrid (Dense+Lexical) [ACL 2024]
    bge_lex_label = f"Sparse: bge-m3 Lexical [ACL24] ({ml})"
    lex_dev = search_lexical_csr(bge_q_dev_lex, bge_d_lex, dev_qids, doc_ids, top_k=100)
    lex_test = search_lexical_csr(bge_q_test_lex, bge_d_lex, test_qids, doc_ids, top_k=100)
    lex_icisn = search_lexical_csr(bge_q_test_lex, bge_d_lex[icisn_indices], test_qids, icisn_doc_ids, top_k=100)
    all_rankings_dev[bge_lex_label] = lex_dev
    all_rankings_test[bge_lex_label] = lex_test
    icisn_rankings_test[bge_lex_label] = lex_icisn

    alpha_bge_nat, _, _ = calibrate_convex_alpha_on_dev(lex_dev, dn_raw_dev, bench.dev_qrels)
    bge_nat_label = f"Hybrid: bge-m3 Dense+Lexical [ACL24] (α={alpha_bge_nat:.2f})"
    all_rankings_dev[bge_nat_label] = {q: convex_score_fusion(lex_dev[q], dn_raw_dev[q], alpha=alpha_bge_nat, top_k=100) for q in dev_qids}
    all_rankings_test[bge_nat_label] = {q: convex_score_fusion(lex_test[q], dn_raw_test[q], alpha=alpha_bge_nat, top_k=100) for q in test_qids}
    icisn_rankings_test[bge_nat_label] = {q: convex_score_fusion(lex_icisn[q], dn_raw_icisn[q], alpha=alpha_bge_nat, top_k=100) for q in test_qids}
    del bge_d_lex, bge_q_dev_lex, bge_q_test_lex

    # 4b. Official Published In-Domain SOTA: GreenNode-Embedding-Large-VN-V1 (ICISN 2026 #1)
    gn_label: Optional[str] = None
    gn_dev = gn_test = gn_icisn = None
    gn_model_used: Optional[str] = None
    if not args.skip_greennode:
        print(f"\n[4b/9] Encoding Official Published In-Domain SOTA (GreenNode-VN-V1, max_length={ml})...")
        for gn_cand, gn_lbl, cache_tag in [
            ("GreenNode/GreenNode-Embedding-Large-VN-V1", f"Dense: GreenNode-VN-V1 [ICISN #1 In-Domain] ({ml})", "gn_vn_v1"),
            ("GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1", f"Dense: GreenNode-VN-Mixed [In-Domain] ({ml})", "gn_vn_mix"),
        ]:
            try:
                enc_gn = DenseBiEncoder(gn_cand, pooling="cls", max_length=ml, batch_size=args.bge_batch_size)
                gn_qd = enc_gn.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"{cache_tag}_qdev_ml{ml}_{len(dev_qids)}.npy")
                gn_qt = enc_gn.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"{cache_tag}_qtest_ml{ml}_{len(test_qids)}.npy")
                gn_d = enc_gn.encode(raw_texts, is_query=False, cache_path=cache_dir / f"{cache_tag}_docs_raw_ml{ml}_{len(doc_ids)}.npy")
                gn_dev, gn_test, gn_icisn, v_tmp = _eval_dense_dual(gn_d, gn_qd, gn_qt, gn_lbl)
                gn_label = gn_lbl
                gn_model_used = gn_cand
                del enc_gn, gn_d, v_tmp
                _cleanup_gpu()
                break
            except Exception as exc:
                print(f"  [WARN] Could not load {gn_cand}: {exc}")

    # 5. Stage-1 Hybrid Fusion (Protocol A & Protocol B)
    print("\n[5/9] Running Stage-1 Hybrid Fusion...")
    rrf_zs_dev = {q: reciprocal_rank_fusion([sp_pbm25f_dev[q], dn_raw_dev[q]], k=60, top_k=100) for q in dev_qids}
    rrf_zs_test = {q: reciprocal_rank_fusion([sp_pbm25f_test[q], dn_raw_test[q]], k=60, top_k=100) for q in test_qids}
    all_rankings_dev["Hybrid RRF (P-BM25F + bge-m3, k=60)"] = rrf_zs_dev
    all_rankings_test["Hybrid RRF (P-BM25F + bge-m3, k=60)"] = rrf_zs_test
    icisn_rankings_test["Hybrid RRF (P-BM25F + bge-m3, k=60)"] = {q: reciprocal_rank_fusion([sp_pbm25f_icisn[q], dn_raw_icisn[q]], k=60, top_k=100) for q in test_qids}

    best_alpha_zs, best_alpha_zs_map, alpha_hist_zs = calibrate_convex_alpha_on_dev(sp_pbm25f_dev, dn_raw_dev, bench.dev_qrels)
    print(f"  Best Dev Convex alpha (P-BM25F + bge-m3 Dense)={best_alpha_zs:.2f} -> Dev MAP={best_alpha_zs_map:.4f}")
    s1_zs_dev = {q: convex_score_fusion(sp_pbm25f_dev[q], dn_raw_dev[q], alpha=best_alpha_zs, top_k=100) for q in dev_qids}
    s1_zs_test = {q: convex_score_fusion(sp_pbm25f_test[q], dn_raw_test[q], alpha=best_alpha_zs, top_k=100) for q in test_qids}
    s1_zs_icisn = {q: convex_score_fusion(sp_pbm25f_icisn[q], dn_raw_icisn[q], alpha=best_alpha_zs, top_k=100) for q in test_qids}
    s1_zs_label = f"Hybrid Convex ZS (P-BM25F + bge-m3, α={best_alpha_zs:.2f})"
    all_rankings_dev[s1_zs_label] = s1_zs_dev
    all_rankings_test[s1_zs_label] = s1_zs_test
    icisn_rankings_test[s1_zs_label] = s1_zs_icisn

    s1_gn_dev = s1_gn_test = s1_gn_icisn = None
    best_alpha_gn = None
    alpha_hist_gn = []
    s1_gn_label = None
    if gn_dev is not None and gn_test is not None and gn_icisn is not None:
        best_alpha_gn, best_alpha_gn_map, alpha_hist_gn = calibrate_convex_alpha_on_dev(sp_pbm25f_dev, gn_dev, bench.dev_qrels)
        print(f"  Best Dev Convex alpha (P-BM25F + GreenNode-VN)={best_alpha_gn:.2f} -> Dev MAP={best_alpha_gn_map:.4f}")
        s1_gn_dev = {q: convex_score_fusion(sp_pbm25f_dev[q], gn_dev[q], alpha=best_alpha_gn, top_k=100) for q in dev_qids}
        s1_gn_test = {q: convex_score_fusion(sp_pbm25f_test[q], gn_test[q], alpha=best_alpha_gn, top_k=100) for q in test_qids}
        s1_gn_icisn = {q: convex_score_fusion(sp_pbm25f_icisn[q], gn_icisn[q], alpha=best_alpha_gn, top_k=100) for q in test_qids}
        s1_gn_label = f"Hybrid Convex (P-BM25F + GreenNode-VN, α={best_alpha_gn:.2f})"
        all_rankings_dev[s1_gn_label] = s1_gn_dev
        all_rankings_test[s1_gn_label] = s1_gn_test
        icisn_rankings_test[s1_gn_label] = s1_gn_icisn

    # 6. Stage-2 Zero-Shot SYMMETRIC Controlled Ablation (Raw vs Fixed Phi_Row KV vs AdaRow-MD vs AdaRow-MD+Val)
    print(f"\n[6/9] Stage-2 Zero-Shot Symmetric Ablation (Top-K={args.candidate_k}, max_chars={args.ada_max_chars})...")
    reranker_zs = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=args.rerank_batch_size)

    # Measure EXACT XLM-R BPE token lengths of (query, raw_gold_doc) for Stratified Long-Table Stress Test
    gold_tok_lengths: Dict[str, int] = {}
    for qid, qtxt, _ in bench.test_queries:
        gold_id = next(iter(bench.test_qrels[qid].keys()))
        t_ids = reranker_zs.tokenizer(qtxt, raw_doc_map[gold_id], truncation=False, add_special_tokens=True)["input_ids"]
        gold_tok_lengths[qid] = len(t_ids)
    qids_short = {q for q, L in gold_tok_lengths.items() if L <= 300}
    qids_med = {q for q, L in gold_tok_lengths.items() if 300 < L <= 512}
    qids_long = {q for q, L in gold_tok_lengths.items() if L > 512}
    print(
        f"  [Exact XLM-R Gold Token Buckets] Short(<=300): {len(qids_short)} | "
        f"Med(301-512): {len(qids_med)} | Long(>512 Truncation Zone): {len(qids_long)}"
    )

    eff_rows: List[Dict] = []
    zs_betas: Dict[str, float] = {}
    zs_dev_by_mode: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    zs_test_by_mode: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}

    for mode, label, fused_prefix, eff_label in [
        ("raw", "S1-ZS + Reranker-ZS (Raw Full MD)", "ZS: Raw Full MD + S1", "ZS: Raw MD"),
        ("phi_row", "S1-ZS + Reranker-ZS (Fixed Φ_Row KV)", "ZS: Fixed Φ_Row + S1", "ZS: Φ_Row KV"),
        ("adarow_md", "S1-ZS + Reranker-ZS (AdaRow-MD)", "CoG-TabIR ZS (AdaRow-MD + S1", "ZS: AdaRow-MD"),
        ("adarow_md_val", "S1-ZS + Reranker-ZS (AdaRow-MD+Val)", "CoG-TabIR ZS (AdaRow-MD+Val + S1", "ZS: AdaRow+Val"),
    ]:
        zs_cache = cache_dir / f"s2_v3_zs_{mode}_k{args.candidate_k}_c{args.ada_max_chars}.pkl"
        if zs_cache.exists():
            r_dev, r_test, eff = pickle.loads(zs_cache.read_bytes())
        else:
            r_dev, _ = run_stage2_rerank(
                reranker_zs, s1_zs_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=mode,
            )
            r_test, eff = run_stage2_rerank(
                reranker_zs, s1_zs_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=mode,
            )
            zs_cache.write_bytes(pickle.dumps((r_dev, r_test, eff)))

        all_rankings_dev[label] = r_dev
        all_rankings_test[label] = r_test
        zs_dev_by_mode[mode] = r_dev
        zs_test_by_mode[mode] = r_test
        eff["variant"] = eff_label
        eff["model_name"] = label
        eff_rows.append(eff)

        # SYMMETRIC + S1 beta calibration for EVERY Zero-Shot variant!
        b_opt, b_map, _ = calibrate_stage2_beta_on_dev(s1_zs_dev, r_dev, bench.dev_qrels, candidate_k=args.candidate_k)
        zs_betas[mode] = b_opt
        f_lbl = f"{fused_prefix} β={b_opt:.2f})" if "(" in fused_prefix else f"{fused_prefix} (β={b_opt:.2f})"
        all_rankings_dev[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_dev[q], r_dev[q], args.candidate_k, b_opt) for q in dev_qids}
        all_rankings_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_test[q], r_test[q], args.candidate_k, b_opt) for q in test_qids}
        print(f"  {label:40s} | tok={eff['mean_tokens']:.1f} | ms/q={eff['ms_per_query']:.1f} | Dev beta={b_opt:.2f} -> {b_map:.4f}")

    # Protocol B Zero-Shot AdaRow-MD evaluation (fast: 1,000 test queries only)
    icisn_zs_ada, _ = run_stage2_rerank(
        reranker_zs, s1_zs_icisn, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
        struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode="adarow_md",
    )
    icisn_rankings_test[f"CoG-TabIR ZS (AdaRow-MD + S1 β={zs_betas['adarow_md']:.2f})"] = {
        q: fuse_stage1_stage2_candidates(s1_zs_icisn[q], icisn_zs_ada[q], args.candidate_k, zs_betas["adarow_md"])
        for q in test_qids
    }

    del reranker_zs
    _cleanup_gpu()

    # 7. Controlled 3-Way Pure-PyTorch LoRA Ablation (SYMMETRIC + S1 beta for EVERY variant!)
    lora_meta: Dict = {"enabled": bool(args.run_lora)}
    lora_betas: Dict[str, float] = {}
    lora_fused_labels: Dict[str, str] = {}
    lora_dir_by_mode: Dict[str, Path] = {}

    if args.run_lora:
        print(
            f"\n[7/9] Controlled 3-Way Pure-PyTorch LoRA Ablation (Raw vs AdaRow-MD vs AdaRow-MD+Val, "
            f"n={args.lora_train_queries}, epochs={args.lora_epochs})..."
        )
        q_df = pd.read_parquet(args.data_dir / "queries.parquet")
        qt_map = {str(i): str(t).strip() for i, t in zip(q_df["_id"], q_df["text"]) if isinstance(t, str)}
        qr_tr = pd.read_parquet(args.data_dir / "qrels_train.parquet")

        test_gold_docs = {d for rel in bench.test_qrels.values() for d in rel}
        dev_gold_docs = {d for rel in bench.dev_qrels.values() for d in rel}
        forbidden_docs = test_gold_docs | dev_gold_docs
        forbidden_qids = set(dev_qids) | set(test_qids)

        triples_cache = cache_dir / f"lora_triples_n{args.lora_train_queries}_s{args.seed}.pkl"
        if triples_cache.exists():
            mined_triples, used_train_docs, used_train_qids = pickle.loads(triples_cache.read_bytes())
            print(f"  [Cache HIT] Loaded {len(mined_triples)} mined train triples from {triples_cache}")
        else:
            qr_rows = list(
                zip(qr_tr["query-id"].astype(str), qr_tr["corpus-id"].astype(str), qr_tr["score"].astype(int))
            )
            rng_tr = np.random.default_rng(args.seed)
            rng_tr.shuffle(qr_rows)

            mined_triples: List[Tuple[str, str, str, List[str]]] = []
            used_train_docs = set()
            used_train_qids = set()

            for qid, cid, sc in qr_rows:
                if qid in forbidden_qids or qid in used_train_qids or qid not in qt_map:
                    continue
                if cid not in parsed_doc_map or cid in forbidden_docs or sc <= 0:
                    continue
                qtxt = qt_map[qid]
                cands = [
                    r.doc_id
                    for r in p_bm25f.search(qtxt, top_k=15, query_id=qid)
                    if r.doc_id != cid and r.doc_id in parsed_doc_map and r.doc_id not in forbidden_docs
                ]
                if len(cands) < 2:
                    continue
                negs = [cands[0], cands[min(3, len(cands) - 1)]]
                mined_triples.append((qid, qtxt, cid, negs))
                used_train_qids.add(qid)
                used_train_docs.add(cid)
                used_train_docs.update(negs)
                if len(mined_triples) >= args.lora_train_queries:
                    break
            triples_cache.write_bytes(pickle.dumps((mined_triples, used_train_docs, used_train_qids)))

        assert len(used_train_docs & test_gold_docs) == 0, "LEAKAGE: Train docs overlap Test gold docs!"
        assert len(used_train_docs & dev_gold_docs) == 0, "LEAKAGE: Train docs overlap Dev gold docs!"
        assert len(used_train_qids & forbidden_qids) == 0, "LEAKAGE: Train qids overlap Dev/Test qids!"
        print(f"  [Leakage Check PASS] {len(mined_triples)} train queries, {len(used_train_docs)} unique docs | Overlap=0")

        lora_meta.update(
            {
                "n_train_queries": len(mined_triples),
                "n_train_pairs": len(mined_triples) * 3,
                "n_unique_train_docs": len(used_train_docs),
                "epochs": args.lora_epochs,
                "overlap_test_docs": 0,
                "overlap_dev_test_qids": 0,
            }
        )

        lora_dev_by_mode: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        lora_test_by_mode: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        plan_cache_tr: Dict[str, object] = {}

        for mode, label, fused_prefix, eff_label, ckpt_name in [
            ("raw", "CoG-TabIR LoRA (Raw Full MD)", "CoG-TabIR LoRA (Raw Full MD + S1", "LoRA: Raw MD", "lora_v3_raw_md"),
            ("adarow_md", "CoG-TabIR LoRA (AdaRow-MD)", "CoG-TabIR LoRA (AdaRow-MD + S1", "LoRA: AdaRow-MD", "lora_v3_adarow_md"),
            ("adarow_md_val", "CoG-TabIR LoRA (AdaRow-MD+Val)", "CoG-TabIR LoRA (AdaRow-MD+Val + S1", "LoRA: AdaRow+Val", "lora_v3_adarow_val"),
        ]:
            train_examples: List[Tuple[str, str, float]] = []
            for qid, qtxt, pos_id, neg_ids in mined_triples:
                pos_ev = build_evidence_text(
                    pos_id, qtxt, qid, raw_doc_map, parsed_doc_map, doc_int_map,
                    struct_index, qp_struct, args.top_m_rows, args.ada_max_chars, mode=mode, plan_cache=plan_cache_tr,
                )
                train_examples.append((qtxt, pos_ev, 1.0))
                for nid in neg_ids:
                    neg_ev = build_evidence_text(
                        nid, qtxt, qid, raw_doc_map, parsed_doc_map, doc_int_map,
                        struct_index, qp_struct, args.top_m_rows, args.ada_max_chars, mode=mode, plan_cache=plan_cache_tr,
                    )
                    train_examples.append((qtxt, neg_ev, 0.0))

            ckpt_dir = out_dir / "lora_ckpts" / ckpt_name
            lora_dir_by_mode[mode] = ckpt_dir
            lora_rr = train_lora_reranker(
                base_model_name="BAAI/bge-reranker-v2-m3",
                train_examples=train_examples,
                train_doc_ids=used_train_docs,
                test_doc_ids=test_gold_docs,
                output_dir=ckpt_dir,
                epochs=args.lora_epochs,
                batch_size=args.lora_batch_size,
                grad_accum_steps=2,
                lr=args.lora_lr,
                max_length=512,
                seed=args.seed,
                eval_batch_size=args.rerank_batch_size,
            )
            r_dev_l, _ = run_stage2_rerank(
                lora_rr, s1_zs_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=mode,
            )
            r_test_l, eff_l = run_stage2_rerank(
                lora_rr, s1_zs_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=mode,
            )
            all_rankings_dev[label] = r_dev_l
            all_rankings_test[label] = r_test_l
            lora_dev_by_mode[mode] = r_dev_l
            lora_test_by_mode[mode] = r_test_l
            eff_l["variant"] = eff_label
            eff_l["model_name"] = label
            eff_rows.append(eff_l)

            # SYMMETRIC + S1 beta fusion for EVERY LoRA variant (including Raw Full MD!)
            b_l, b_l_map, _ = calibrate_stage2_beta_on_dev(s1_zs_dev, r_dev_l, bench.dev_qrels, candidate_k=args.candidate_k)
            lora_betas[mode] = b_l
            f_lbl = f"{fused_prefix} β={b_l:.2f})"
            lora_fused_labels[mode] = f_lbl
            all_rankings_dev[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_dev[q], r_dev_l[q], args.candidate_k, b_l) for q in dev_qids}
            all_rankings_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_test[q], r_test_l[q], args.candidate_k, b_l) for q in test_qids}
            print(f"  {label:40s} | tok={eff_l['mean_tokens']:.1f} | ms/q={eff_l['ms_per_query']:.1f} | Dev beta={b_l:.2f} -> {b_l_map:.4f}")

            # Protocol B (8,936 docs) evaluation for AdaRow-MD LoRA
            if mode == "adarow_md":
                r_icisn_l, _ = run_stage2_rerank(
                    lora_rr, s1_zs_icisn, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                    struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=mode,
                )
                icisn_rankings_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_icisn[q], r_icisn_l[q], args.candidate_k, b_l) for q in test_qids}

            del lora_rr
            _cleanup_gpu()

        # Peak SOTA Ceiling: GreenNode-VN Stage 1 + Best AdaRow LoRA (+ Protocol B!)
        best_ada_mode = max(["adarow_md", "adarow_md_val"], key=lambda m: compute_dev_map(lora_dev_by_mode[m], bench.dev_qrels))
        lora_meta["best_adarow_mode_on_dev"] = best_ada_mode
        lora_meta["lora_betas_dev"] = lora_betas

        if s1_gn_dev is not None and s1_gn_test is not None and s1_gn_icisn is not None:
            print(f"  [Peak Ceiling] Reranking (P-BM25F + GreenNode-VN) Top-{args.candidate_k} with LoRA ({best_ada_mode})...")
            best_rr = CrossEncoderReranker(str(lora_dir_by_mode[best_ada_mode]), max_length=512, batch_size=args.rerank_batch_size)
            gn_s2_dev, _ = run_stage2_rerank(best_rr, s1_gn_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=best_ada_mode)
            gn_s2_test, _ = run_stage2_rerank(best_rr, s1_gn_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=best_ada_mode)
            gn_s2_icisn, _ = run_stage2_rerank(best_rr, s1_gn_icisn, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, args.top_m_rows, args.ada_max_chars, mode=best_ada_mode)
            beta_gn, beta_gn_map, _ = calibrate_stage2_beta_on_dev(s1_gn_dev, gn_s2_dev, bench.dev_qrels, candidate_k=args.candidate_k)
            peak_lbl = f"CoG-TabIR + GreenNode-VN S1 (LoRA {best_ada_mode}, β={beta_gn:.2f})"
            all_rankings_dev[peak_lbl] = {q: fuse_stage1_stage2_candidates(s1_gn_dev[q], gn_s2_dev[q], args.candidate_k, beta_gn) for q in dev_qids}
            all_rankings_test[peak_lbl] = {q: fuse_stage1_stage2_candidates(s1_gn_test[q], gn_s2_test[q], args.candidate_k, beta_gn) for q in test_qids}
            icisn_rankings_test[peak_lbl] = {q: fuse_stage1_stage2_candidates(s1_gn_icisn[q], gn_s2_icisn[q], args.candidate_k, beta_gn) for q in test_qids}
            print(f"  Peak Ceiling Dev MAP (beta={beta_gn:.2f}) = {beta_gn_map:.4f}")
            del best_rr
            _cleanup_gpu()

    # 8. Evaluate ALL models on Protocol A (44,678 docs), Protocol B (8,936 docs), Length Buckets & High-ICF
    print("\n[8/9] Evaluating Protocol A (44,678 docs), Protocol B (8,936 docs), Length Buckets & Significance...")
    high_icf_qids = {
        qid
        for qid, qtxt, _ in bench.test_queries
        if any(struct_index.compute_value_icf(vc) >= 1.2 for vc in qp_struct.analyze(qtxt, query_id=qid).value_constraints)
    }

    summary_rows = []
    per_q_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    by_cat_map = {}
    for label in all_rankings_test:
        tau = calibrate_tau_ranked(all_rankings_dev[label], bench.dev_qrels)
        summ, pq, bcat = eval_ranked_lists(label, all_rankings_test[label], bench.test_queries, bench.test_qrels, tau=tau)
        summary_rows.append(summ)
        per_q_map[label] = pq
        by_cat_map[label] = bcat
        for er in eff_rows:
            if er["model_name"] == label:
                er["MAP"] = summ["MAP"]
        print(
            f"  [44.6K] {label:50s} | MAP={summ['MAP']:.4f} | F1={summ['F1']:.4f} | "
            f"P@1={summ['P@1']:.4f} | R@5={summ['R@5']:.4f} | R@10={summ['R@10']:.4f} | NDCG@10={summ['NDCG@10']:.4f}"
        )

    icisn_rows = []
    for label in icisn_rankings_test:
        summ_b, _, _ = eval_ranked_lists(label, icisn_rankings_test[label], bench.test_queries, bench.test_qrels, tau=0.95)
        icisn_rows.append(summ_b)
        print(
            f"  [8.9K ] {label:50s} | MAP={summ_b['MAP']:.4f} | Hit@1={summ_b['P@1']*100:5.2f}% | "
            f"Hit@5={summ_b['R@5']*100:5.2f}% | Hit@10={summ_b['R@10']*100:5.2f}% | Hit@20={summ_b['R@20']*100:5.2f}%"
        )

    # Stratified Long-Table Stress Test + High-ICF Breakdown
    long_table_rows: List[Dict] = []
    bucket_defs = [
        (f"Short <=300\n(n={len(qids_short)})", qids_short),
        (f"Med 301-512\n(n={len(qids_med)})", qids_med),
        (f"Long >512\n(n={len(qids_long)})", qids_long),
        (f"High-ICF\n(n={len(high_icf_qids)})", high_icf_qids),
    ]
    key_compare_models = [
        m for m in [
            "S1-ZS + Reranker-ZS (Raw Full MD)",
            "S1-ZS + Reranker-ZS (AdaRow-MD)",
            lora_fused_labels.get("raw"),
            lora_fused_labels.get("adarow_md"),
            lora_fused_labels.get("adarow_md_val"),
        ]
        if m and m in per_q_map
    ]
    for mn in key_compare_models:
        short_lbl = mn.replace("S1-ZS + Reranker-ZS ", "ZS ").replace("CoG-TabIR LoRA ", "LoRA ")
        for b_lbl, qset in bucket_defs:
            if not qset:
                continue
            vals_m = [per_q_map[mn][q]["MAP"] for q in qset if q in per_q_map[mn]]
            vals_p1 = [per_q_map[mn][q]["P@1"] for q in qset if q in per_q_map[mn]]
            long_table_rows.append({
                "model": short_lbl,
                "full_model": mn,
                "bucket": b_lbl,
                "n": len(vals_m),
                "MAP": round(float(np.mean(vals_m)), 4),
                "P@1": round(float(np.mean(vals_p1)), 4),
            })

    # Significance Tests (Full + Symmetric Raw vs AdaRow on ALL, LONG>512, and High-ICF!)
    sig_tests = []
    primary_prop = lora_fused_labels.get("adarow_md") or f"CoG-TabIR ZS (AdaRow-MD + S1 β={zs_betas['adarow_md']:.2f})"
    for base in [k for k in per_q_map if k != primary_prop]:
        sig_tests.append(sig_test_pair(primary_prop, per_q_map[primary_prop], base, per_q_map[base], subset_label="ALL"))

    targeted_sigs = [
        ("S1-ZS + Reranker-ZS (AdaRow-MD)", "S1-ZS + Reranker-ZS (Raw Full MD)", None, "ALL"),
        ("S1-ZS + Reranker-ZS (AdaRow-MD)", "S1-ZS + Reranker-ZS (Raw Full MD)", qids_long, "LONG>512"),
        ("S1-ZS + Reranker-ZS (AdaRow-MD)", "S1-ZS + Reranker-ZS (Fixed Φ_Row KV)", None, "ALL"),
        ("CoG-TabIR LoRA (AdaRow-MD)", "CoG-TabIR LoRA (Raw Full MD)", None, "ALL"),
        ("CoG-TabIR LoRA (AdaRow-MD)", "CoG-TabIR LoRA (Raw Full MD)", qids_long, "LONG>512"),
        ("CoG-TabIR LoRA (AdaRow-MD+Val)", "CoG-TabIR LoRA (AdaRow-MD)", high_icf_qids, "High-ICF"),
        (lora_fused_labels.get("adarow_md", ""), lora_fused_labels.get("raw", ""), None, "ALL"),
        (lora_fused_labels.get("adarow_md", ""), lora_fused_labels.get("raw", ""), qids_long, "LONG>512"),
        (lora_fused_labels.get("adarow_md_val", ""), lora_fused_labels.get("raw", ""), high_icf_qids, "High-ICF"),
    ]
    if s1_gn_label and gn_label:
        targeted_sigs.append((s1_gn_label, gn_label, None, "ALL"))
    for a_lbl, b_lbl, qf, slbl in targeted_sigs:
        if a_lbl in per_q_map and b_lbl in per_q_map:
            sig_tests.append(sig_test_pair(a_lbl, per_q_map[a_lbl], b_lbl, per_q_map[b_lbl], qids_filter=qf, subset_label=slbl))

    # 9. Cross-Benchmark Zero-Shot Generalization (FeTaQA TACL 2022 + Open-ViTabQA KBS 2025)
    print("\n[9/9] Cross-Benchmark Zero-Shot Generalization...")
    fetaqa_report = None
    if not args.skip_fetaqa:
        try:
            fq_bench = load_fetaqa_benchmark(max_test_queries=500, seed=args.seed)
            fetaqa_report = evaluate_zero_shot_benchmark(
                fq_bench, ml, args.bge_batch_size, args.rerank_batch_size,
                args.candidate_k, args.top_m_rows, args.ada_max_chars,
                best_alpha_zs, zs_betas["adarow_md"],
                lora_adarow_dir=lora_dir_by_mode.get("adarow_md"),
                lora_raw_dir=lora_dir_by_mode.get("raw"),
            )
        except Exception as exc:
            print(f"  [WARN] FeTaQA zero-shot skipped: {exc}")

    openvitabqa_report = None
    if args.openvitabqa_dir is not None and args.openvitabqa_dir.exists():
        try:
            ov_bench = load_open_vitabqa_benchmark(args.openvitabqa_dir, max_test_queries=500, seed=args.seed)
            openvitabqa_report = evaluate_zero_shot_benchmark(
                ov_bench, ml, args.bge_batch_size, args.rerank_batch_size,
                args.candidate_k, args.top_m_rows, args.ada_max_chars,
                best_alpha_zs, zs_betas["adarow_md"],
                lora_adarow_dir=lora_dir_by_mode.get("adarow_md"),
                lora_raw_dir=lora_dir_by_mode.get("raw"),
            )
        except Exception as exc:
            print(f"  [WARN] Open-ViTabQA zero-shot skipped: {exc}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "cog_tabir_gntrvn_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(icisn_rows).to_csv(out_dir / "cog_tabir_icisn_8936_metrics.csv", index=False, encoding="utf-8-sig")

    plot_gpu_figures(summary_df, ann_rows, eff_rows, long_table_rows, icisn_rows, fig_dir, candidate_k=args.candidate_k)

    report = {
        "suite_version": "v3_adarow_paper_grade",
        "benchmark_name": bench.name,
        "seed": args.seed,
        "bge_max_length": ml,
        "candidate_k": args.candidate_k,
        "top_m_rows": args.top_m_rows,
        "ada_max_chars": args.ada_max_chars,
        "greennode_sota_model": gn_model_used,
        "icisn_test_corpus_size": len(icisn_doc_ids),
        "gold_token_bucket_counts": {"short_le_300": len(qids_short), "med_301_512": len(qids_med), "long_gt_512": len(qids_long)},
        "convex_alpha_dev_zs": {"best_alpha": best_alpha_zs, "history": alpha_hist_zs},
        "convex_alpha_dev_gn": {"best_alpha": best_alpha_gn, "history": alpha_hist_gn},
        "zs_betas_dev": zs_betas,
        "lora_metadata": lora_meta,
        "summary_table": summary_rows,
        "icisn_8936_protocol_table": icisn_rows,
        "long_table_stress_test": long_table_rows,
        "by_category": by_cat_map,
        "high_icf_n": len(high_icf_qids),
        "significance_tests": sig_tests,
        "faiss_ivf_vs_hnsw": ann_rows,
        "row_pruning_efficiency": eff_rows,
        "fetaqa_zero_shot": fetaqa_report,
        "open_vitabqa_zero_shot": openvitabqa_report,
    }
    (out_dir / "cog_tabir_full_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = out_dir / "kaggle_results_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in [
            out_dir / "cog_tabir_full_report.json",
            out_dir / "cog_tabir_gntrvn_metrics.csv",
            out_dir / "cog_tabir_icisn_8936_metrics.csv",
            *sorted(fig_dir.glob("fig*.png")),
        ]:
            if fp.exists():
                zf.write(fp, fp.relative_to(out_dir).as_posix())
    print(f"\n=== DONE! Download bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB) ===")


if __name__ == "__main__":
    main()
