"""TREC-Standard IR Evaluation: Full-Result MAP, P, R, F1, Graded NDCG & Significance Tests (Huy).

Complies strictly with CS419 mandatory requirements:
  1. Exact MAP over the FULL retrieved ranked list (not truncated to top-10!).
  2. Exact Precision (P), Recall (R), F1 over the COMPLETE returned result set D'_q
     (calibrated cleanly via score-ratio cutoff tau on Dev / 5-fold CV — zero Test leakage!),
     alongside mean retrieved set size |D'_q|.
  3. Supplemental ranking metrics: P@1, P@5, P@10, R@5, R@10, MRR@10, NDCG@5, NDCG@10.
  4. Stratified Query-Type Breakdown (value_numeric / structural / text_only).
  5. Paired t-test & Wilcoxon Signed-Rank Test (p-values) + Automated Error Analysis.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from vn_table_ir.models.base import BaseRetriever
from vn_table_ir.schemas import SearchResult


def precision_set(retrieved_ids: Sequence[str], rel_map: Dict[str, int]) -> float:
    if not retrieved_ids:
        return 0.0
    hits = sum(1 for d in retrieved_ids if rel_map.get(d, 0) > 0)
    return hits / len(retrieved_ids)


def recall_set(retrieved_ids: Sequence[str], rel_map: Dict[str, int]) -> float:
    total_rel = sum(1 for v in rel_map.values() if v > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for d in retrieved_ids if rel_map.get(d, 0) > 0)
    return hits / total_rel


def f1_set(retrieved_ids: Sequence[str], rel_map: Dict[str, int]) -> float:
    p = precision_set(retrieved_ids, rel_map)
    r = recall_set(retrieved_ids, rel_map)
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def precision_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for d in ranked_doc_ids[:k] if rel_map.get(d, 0) > 0)
    return hits / k


def recall_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    total_rel = sum(1 for v in rel_map.values() if v > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for d in ranked_doc_ids[:k] if rel_map.get(d, 0) > 0)
    return hits / total_rel


def f1_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    p = precision_at_k(ranked_doc_ids, rel_map, k)
    r = recall_at_k(ranked_doc_ids, rel_map, k)
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def reciprocal_rank_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    for idx, d in enumerate(ranked_doc_ids[:k], start=1):
        if rel_map.get(d, 0) > 0:
            return 1.0 / idx
    return 0.0


def average_precision(
    ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], max_k: Optional[int] = None
) -> float:
    """Exact Average Precision over the full ranked list (or up to max_k if provided)."""
    total_rel = sum(1 for v in rel_map.values() if v > 0)
    if total_rel == 0:
        return 0.0
    seq = ranked_doc_ids if max_k is None else ranked_doc_ids[:max_k]
    hits = 0
    ap_sum = 0.0
    for idx, d in enumerate(seq, start=1):
        if rel_map.get(d, 0) > 0:
            hits += 1
            ap_sum += hits / idx
    return ap_sum / total_rel


def ndcg_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    """Standard graded NDCG@k with exponential gain (2^rel - 1) / log2(rank + 1)."""
    dcg = 0.0
    for idx, d in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_map.get(d, 0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 1.0)

    ideal_rels = sorted((v for v in rel_map.values() if v > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum(
        (2.0 ** rel - 1.0) / math.log2(idx + 1.0)
        for idx, rel in enumerate(ideal_rels, start=1)
    )
    return dcg / idcg if idcg > 0.0 else 0.0


def filter_retrieved_set(
    results: Sequence[SearchResult],
    score_ratio_tau: Optional[float],
    max_set_size: int = 50,
) -> List[str]:
    """Select the program's returned result set D'_q using score-ratio threshold tau in (0, 1].

    Handles both positive scores (VSM, BM25, BM25F, TSV-BM25) and negative log-likelihood
    scores (QL-Dirichlet) seamlessly via ratio-to-best normalization.
    Always returns at least the top-1 document if results is non-empty.
    """
    if not results:
        return []
    if score_ratio_tau is None or score_ratio_tau <= 0.0:
        return [r.doc_id for r in results[:max_set_size]]

    s_max = results[0].score
    s_min = results[-1].score
    selected: List[str] = [results[0].doc_id]

    if s_max > 0.0 and s_min >= 0.0:
        thresh = score_ratio_tau * s_max
        for r in results[1:max_set_size]:
            if r.score >= thresh:
                selected.append(r.doc_id)
            else:
                break
    else:
        # Negative log-likelihood (QL-Dirichlet): min-max ratio over top candidates
        span = max(s_max - s_min, 1e-9)
        for r in results[1:max_set_size]:
            rel_norm = (r.score - s_min) / span
            if rel_norm >= score_ratio_tau:
                selected.append(r.doc_id)
            else:
                break
    return selected


def calibrate_tau_for_f1(
    cached_results: Sequence[Tuple[str, List[SearchResult]]],
    qrels: Dict[str, Dict[str, int]],
    tau_grid: Sequence[float] = (0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.90, 0.94, 0.97),
    max_set_size: int = 50,
) -> Tuple[float, float]:
    """Select the score-ratio threshold tau maximizing Macro-F1 on a Dev/Validation fold."""
    best_tau = 0.75
    best_f1 = -1.0
    for tau in tau_grid:
        f1s = []
        for qid, res in cached_results:
            rel_map = qrels.get(qid, {})
            if not rel_map:
                continue
            ret_ids = filter_retrieved_set(res, tau, max_set_size=max_set_size)
            f1s.append(f1_set(ret_ids, rel_map))
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_tau = float(tau)
    return best_tau, best_f1


@dataclass
class EvaluationOutput:
    """Complete evaluation results for one retrieval model."""

    model_name: str
    num_queries: int
    metrics: Dict[str, float]
    by_category: Dict[str, Dict[str, float]]
    per_query_metrics: Dict[str, Dict[str, float]]
    per_query_rankings: Dict[str, List[Tuple[str, float]]]
    mean_latency_ms: float
    p95_latency_ms: float
    score_ratio_tau: Optional[float] = None
    avg_retrieved_len: float = 0.0

    def summary_row(self) -> Dict[str, float | str]:
        row: Dict[str, float | str] = {"Model": self.model_name}
        for k, v in self.metrics.items():
            row[k] = round(v, 4)
        row["Avg_Ret"] = round(self.avg_retrieved_len, 2)
        row["Mean_ms"] = round(self.mean_latency_ms, 2)
        row["P95_ms"] = round(self.p95_latency_ms, 2)
        return row


def evaluate_retriever(
    retriever: BaseRetriever,
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    top_k: int = 100,
    score_ratio_tau: Optional[float] = None,
    max_set_size: int = 50,
    per_query_tau: Optional[Dict[str, float]] = None,
) -> EvaluationOutput:
    """Run retriever on all queries and compute:
      - Mandatory CS419 metrics on full output: MAP (full ranked list), P, R, F1 (complete returned set D'_q)
      - Supplemental metrics: P@1, P@5, P@10, R@5, R@10, MRR@10, NDCG@5, NDCG@10
      - Latency (Mean, P95 ms) & Stratified Query-Category Breakdown.
    """
    per_q: Dict[str, Dict[str, float]] = {}
    per_q_rank: Dict[str, List[Tuple[str, float]]] = {}
    cat_buckets: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    latencies_ms: List[float] = []
    ret_lens: List[int] = []

    metric_names = [
        "MAP",
        "P",
        "R",
        "F1",
        "P@1",
        "P@5",
        "P@10",
        "R@5",
        "R@10",
        "MRR@10",
        "NDCG@5",
        "NDCG@10",
    ]

    for qid, qtext, qcat in queries:
        rel_map = qrels.get(qid, {})
        if not rel_map:
            continue

        t0 = time.perf_counter()
        results: List[SearchResult] = retriever.search(
            qtext, top_k=top_k, query_id=qid, explain=False
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ranked_ids = [r.doc_id for r in results]
        per_q_rank[qid] = [(r.doc_id, round(r.score, 5)) for r in results[:10]]

        eff_tau = per_query_tau[qid] if (per_query_tau and qid in per_query_tau) else score_ratio_tau
        returned_set = filter_retrieved_set(results, eff_tau, max_set_size=max_set_size)
        ret_lens.append(len(returned_set))

        m = {
            "MAP": average_precision(ranked_ids, rel_map, max_k=None),
            "P": precision_set(returned_set, rel_map),
            "R": recall_set(returned_set, rel_map),
            "F1": f1_set(returned_set, rel_map),
            "P@1": precision_at_k(ranked_ids, rel_map, 1),
            "P@5": precision_at_k(ranked_ids, rel_map, 5),
            "P@10": precision_at_k(ranked_ids, rel_map, 10),
            "R@5": recall_at_k(ranked_ids, rel_map, 5),
            "R@10": recall_at_k(ranked_ids, rel_map, 10),
            "MRR@10": reciprocal_rank_at_k(ranked_ids, rel_map, 10),
            "NDCG@5": ndcg_at_k(ranked_ids, rel_map, 5),
            "NDCG@10": ndcg_at_k(ranked_ids, rel_map, 10),
        }
        per_q[qid] = m
        cat_buckets[qcat].append(m)

    agg = {
        k: float(np.mean([m[k] for m in per_q.values()]))
        for k in metric_names
    }
    by_cat: Dict[str, Dict[str, float]] = {}
    for cat, mlist in cat_buckets.items():
        by_cat[cat] = {
            "count": len(mlist),
            **{k: float(np.mean([m[k] for m in mlist])) for k in metric_names},
        }

    return EvaluationOutput(
        model_name=retriever.name,
        num_queries=len(per_q),
        metrics=agg,
        by_category=by_cat,
        per_query_metrics=per_q,
        per_query_rankings=per_q_rank,
        mean_latency_ms=float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        p95_latency_ms=float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        score_ratio_tau=score_ratio_tau,
        avg_retrieved_len=float(np.mean(ret_lens)) if ret_lens else 0.0,
    )


def paired_significance_test(
    eval_proposed: EvaluationOutput,
    eval_baseline: EvaluationOutput,
    metric: str = "MAP",
) -> Dict[str, float | str | bool]:
    """Paired t-test and Wilcoxon Signed-Rank Test between two models over shared queries."""
    shared_qids = sorted(
        set(eval_proposed.per_query_metrics.keys()) & set(eval_baseline.per_query_metrics.keys())
    )
    a = np.array([eval_proposed.per_query_metrics[q][metric] for q in shared_qids], dtype=np.float64)
    b = np.array([eval_baseline.per_query_metrics[q][metric] for q in shared_qids], dtype=np.float64)
    diff = a - b

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    abs_gain = mean_a - mean_b
    rel_gain_pct = ((mean_a - mean_b) / mean_b * 100.0) if mean_b > 1e-12 else 0.0

    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)

    if np.allclose(diff, 0.0):
        t_stat, t_p, w_p = 0.0, 1.0, 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(diff, zero_method="wilcox")
            w_p = float(w_res.pvalue)
        except ValueError:
            w_p = 1.0

    sig_stars = "***" if t_p < 0.001 else ("**" if t_p < 0.01 else ("*" if t_p < 0.05 else "ns"))
    p_both = max(t_p, w_p)
    sig_both = "***" if p_both < 0.001 else ("**" if p_both < 0.01 else ("*" if p_both < 0.05 else "ns"))
    return {
        "proposed": eval_proposed.model_name,
        "baseline": eval_baseline.model_name,
        "metric": metric,
        "n_queries": len(shared_qids),
        "proposed_mean": round(mean_a, 4),
        "baseline_mean": round(mean_b, 4),
        "abs_gain": round(abs_gain, 4),
        "rel_gain_pct": round(rel_gain_pct, 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "t_statistic": round(t_stat, 4),
        "t_pvalue": float(f"{t_p:.3e}"),
        "wilcoxon_pvalue": float(f"{w_p:.3e}"),
        "significant_005": bool(t_p < 0.05),
        "both_significant_005": bool(p_both < 0.05),
        "significance": sig_stars,
        "significance_both": sig_both,
    }


def apply_holm_bonferroni(
    sig_rows: Sequence[Dict],
    t_key: str = "t_pvalue",
    w_key: str = "wilcoxon_pvalue",
) -> List[Dict]:
    """Apply step-down Holm-Bonferroni multiple-testing correction across a family of comparisons.

    Adds `t_pvalue_holm`, `wilcoxon_pvalue_holm`, and conservative `significance_holm`
    requiring BOTH adjusted Student's t-test AND adjusted Wilcoxon p-values to pass alpha.
    """
    rows = [dict(r) for r in sig_rows]
    m = len(rows)
    if m == 0:
        return rows

    def _holm_adjust(pvals: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(pvals), key=lambda x: x[1])
        adj = [1.0] * len(pvals)
        running_max = 0.0
        for rank, (orig_i, p) in enumerate(indexed):
            val = min(1.0, float(p) * (len(pvals) - rank))
            running_max = max(running_max, val)
            adj[orig_i] = running_max
        return adj

    t_adj = _holm_adjust([float(r.get(t_key, 1.0)) for r in rows])
    w_adj = _holm_adjust([float(r.get(w_key, 1.0)) for r in rows])
    for r, pt, pw in zip(rows, t_adj, w_adj):
        r["t_pvalue_holm"] = float(f"{pt:.3e}")
        r["wilcoxon_pvalue_holm"] = float(f"{pw:.3e}")
        p_cons = max(pt, pw)
        r["significance_holm"] = (
            "***" if p_cons < 0.001 else ("**" if p_cons < 0.01 else ("*" if p_cons < 0.05 else "ns"))
        )
    return rows


def extract_error_analysis(
    eval_proposed: EvaluationOutput,
    eval_baseline: EvaluationOutput,
    proposed_retriever: BaseRetriever,
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    doc_text_map: Dict[str, str],
    top_n: int = 5,
) -> Dict[str, List[Dict]]:
    """Extract Top-N real Win Cases and Top-N real Failure Cases with full score breakdowns."""
    q_info = {qid: (qtext, qcat) for qid, qtext, qcat in queries}
    diffs: List[Tuple[float, str]] = []
    failures: List[Tuple[float, str]] = []

    for qid in eval_proposed.per_query_metrics:
        if qid not in eval_baseline.per_query_metrics:
            continue
        p_ap = eval_proposed.per_query_metrics[qid]["MAP"]
        b_ap = eval_baseline.per_query_metrics[qid]["MAP"]
        diffs.append((p_ap - b_ap, qid))
        if p_ap < 0.35:
            failures.append((p_ap, qid))

    diffs.sort(key=lambda x: x[0], reverse=True)
    failures.sort(key=lambda x: x[0])

    def _describe_case(qid: str) -> Dict:
        qtext, qcat = q_info[qid]
        rel_docs = qrels[qid]
        target_doc_id = max(rel_docs.items(), key=lambda kv: kv[1])[0]

        exp_res = proposed_retriever.search(qtext, top_k=10, query_id=qid, explain=True)
        prop_rank = next((r.rank for r in exp_res if r.doc_id == target_doc_id), -1)
        base_ranks = [d for d, _ in eval_baseline.per_query_rankings.get(qid, [])]
        base_rank = (base_ranks.index(target_doc_id) + 1) if target_doc_id in base_ranks else -1

        top1 = exp_res[0] if exp_res else None
        top1_bd = None
        if top1 and top1.breakdown:
            mc = top1.breakdown.matched_cell
            top1_bd = {
                "doc_id": top1.doc_id,
                "is_relevant": rel_docs.get(top1.doc_id, 0) > 0,
                "total": round(top1.breakdown.total_score, 4),
                "base_raw": round(top1.breakdown.base_raw, 4),
                "base_norm": round(top1.breakdown.base_norm, 4),
                "struct": round(top1.breakdown.struct_score, 4),
                "value": round(top1.breakdown.value_score, 4),
                "phrase": round(top1.breakdown.phrase_score, 4),
                "matched_coord": (
                    f"Table {mc.table_id} (row={mc.best_row}, col={mc.best_col}: '{mc.header_text}')"
                    if mc
                    else "N/A"
                ),
                "matched_values": mc.matched_values if mc else [],
            }

        return {
            "query_id": qid,
            "query": qtext,
            "category": qcat,
            "target_doc_id": target_doc_id,
            "baseline_rank": base_rank if base_rank > 0 else ">10",
            "proposed_rank": prop_rank if prop_rank > 0 else ">10",
            "baseline_map": round(eval_baseline.per_query_metrics[qid]["MAP"], 4),
            "proposed_map": round(eval_proposed.per_query_metrics[qid]["MAP"], 4),
            "baseline_ndcg10": round(eval_baseline.per_query_metrics[qid]["NDCG@10"], 4),
            "proposed_ndcg10": round(eval_proposed.per_query_metrics[qid]["NDCG@10"], 4),
            "top1_explanation": top1_bd,
            "target_doc_snippet": doc_text_map.get(target_doc_id, "")[:500],
        }

    return {
        "top_wins": [_describe_case(qid) for gain, qid in diffs[:top_n] if gain > 0],
        "hard_failures": [_describe_case(qid) for _, qid in failures[:top_n]],
    }
