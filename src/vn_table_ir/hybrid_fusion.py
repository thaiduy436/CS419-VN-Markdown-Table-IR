"""Hybrid Rank & Score Fusion Utilities (CoG-TabIR Stage 1).

Implements:
  1. Reciprocal Rank Fusion (RRF, Cormack et al., SIGIR 2009) — parameter-free (k=60)
     fusion across heterogeneous sparse (BM25F / P-BM25F) and dense (BGE-M3) rankings.
  2. Convex Score Fusion (ablation comparison) with per-list min-max normalization.
  3. Leak-free Dev-split calibration for convex fusion weight alpha.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from vn_table_ir.evaluator import average_precision


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    k: int = 60,
    top_k: int = 100,
) -> List[Tuple[str, float]]:
    """Fuse multiple ranked candidate lists using standard RRF: sum_i 1 / (k + rank_i)."""
    fused: Dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        seen = set()
        rank = 0
        for doc_id, _ in rlist:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            fused[doc_id] += 1.0 / (k + rank)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def _minmax_normalize(ranked_list: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    if not ranked_list:
        return {}
    scores = [s for _, s in ranked_list]
    s_min = min(scores)
    s_max = max(scores)
    span = s_max - s_min
    if span <= 1e-12:
        return {doc_id: 1.0 for doc_id, _ in ranked_list}
    return {doc_id: (sc - s_min) / span for doc_id, sc in ranked_list}


def convex_score_fusion(
    sparse_list: Sequence[Tuple[str, float]],
    dense_list: Sequence[Tuple[str, float]],
    alpha: float = 0.5,
    top_k: int = 100,
) -> List[Tuple[str, float]]:
    """Linear convex combination: alpha * norm(dense) + (1 - alpha) * norm(sparse)."""
    sp_norm = _minmax_normalize(sparse_list)
    dn_norm = _minmax_normalize(dense_list)
    all_ids = set(sp_norm.keys()) | set(dn_norm.keys())
    scored = [
        (doc_id, alpha * dn_norm.get(doc_id, 0.0) + (1.0 - alpha) * sp_norm.get(doc_id, 0.0))
        for doc_id in all_ids
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def calibrate_convex_alpha_on_dev(
    dev_sparse: Dict[str, Sequence[Tuple[str, float]]],
    dev_dense: Dict[str, Sequence[Tuple[str, float]]],
    dev_qrels: Dict[str, Dict[str, int]],
    alphas: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    top_k: int = 100,
) -> Tuple[float, float, List[Dict[str, float]]]:
    """Select dense weight alpha in [0, 1] maximizing full-list MAP on disjoint Dev queries."""
    shared_qids = sorted(set(dev_sparse.keys()) & set(dev_dense.keys()) & set(dev_qrels.keys()))
    best_alpha = 0.5
    best_map = -1.0
    history: List[Dict[str, float]] = []

    for alpha in alphas:
        aps = []
        for qid in shared_qids:
            rel_map = dev_qrels[qid]
            if not rel_map:
                continue
            fused = convex_score_fusion(dev_sparse[qid], dev_dense[qid], alpha=alpha, top_k=top_k)
            ranked_ids = [did for did, _ in fused]
            aps.append(average_precision(ranked_ids, rel_map, max_k=None))
        mean_map = sum(aps) / max(len(aps), 1)
        history.append({"alpha": round(float(alpha), 2), "dev_map": round(mean_map, 4)})
        if mean_map > best_map:
            best_map = mean_map
            best_alpha = float(alpha)

    return best_alpha, best_map, history


def fuse_stage1_stage2_candidates(
    stage1_list: Sequence[Tuple[str, float]],
    stage2_list: Sequence[Tuple[str, float]],
    candidate_k: int,
    beta: float = 0.5,
) -> List[Tuple[str, float]]:
    """Interpolate Stage-1 and Stage-2 scores strictly within the Top-K reranked pool.

    For d in Top-K candidates:
        S_final(q, d) = (1 - beta) * norm_K(S_1(q, d)) + beta * norm_K(S_2(q, d))
    Remaining Stage-1 tail candidates [candidate_k:] keep their exact Stage-1 order below.
    """
    head_s1 = list(stage1_list[:candidate_k])
    tail_s1 = list(stage1_list[candidate_k:])
    head_ids = {d for d, _ in head_s1}
    head_s2 = [(d, sc) for d, sc in stage2_list if d in head_ids]

    s1_norm = _minmax_normalize(head_s1)
    s2_norm = _minmax_normalize(head_s2)

    fused_head = [
        (d, (1.0 - beta) * s1_norm.get(d, 0.0) + beta * s2_norm.get(d, 0.0))
        for d, _ in head_s1
    ]
    fused_head.sort(key=lambda x: x[1], reverse=True)
    tail_offset = [(d, sc - 1000.0) for d, sc in tail_s1]
    return fused_head + tail_offset


def calibrate_stage2_beta_on_dev(
    dev_stage1: Dict[str, Sequence[Tuple[str, float]]],
    dev_stage2: Dict[str, Sequence[Tuple[str, float]]],
    dev_qrels: Dict[str, Dict[str, int]],
    candidate_k: int,
    betas: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Tuple[float, float, List[Dict[str, float]]]:
    """Select single scalar Stage-2 weight beta in [0, 1] maximizing Dev MAP."""
    shared_qids = sorted(set(dev_stage1.keys()) & set(dev_stage2.keys()) & set(dev_qrels.keys()))
    best_beta = 0.5
    best_map = -1.0
    history: List[Dict[str, float]] = []

    for beta in betas:
        aps = []
        for qid in shared_qids:
            rel_map = dev_qrels[qid]
            if not rel_map:
                continue
            fused = fuse_stage1_stage2_candidates(
                dev_stage1[qid], dev_stage2[qid], candidate_k=candidate_k, beta=beta
            )
            aps.append(average_precision([did for did, _ in fused], rel_map, max_k=None))
        mean_map = sum(aps) / max(len(aps), 1)
        history.append({"beta": round(float(beta), 2), "dev_map": round(mean_map, 4)})
        if mean_map > best_map:
            best_map = mean_map
            best_beta = float(beta)

    return best_beta, best_map, history
