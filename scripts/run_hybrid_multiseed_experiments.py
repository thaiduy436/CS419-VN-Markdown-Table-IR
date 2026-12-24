"""CoG-TabIR Hybrid — Hybrid Semantic+Lexical Row Selector, Multi-Seed Stability & Holm-Bonferroni Suite.

Directly resolves every algorithmic and statistical critique raised in external peer review:
  1. Hybrid Semantic + Lexical LearnedRowSelector (in_dim=12, 462 trainable params):
     Augments the 10 coordinate/lexical features with 2 lightweight multilingual semantic signals
     (`sem_row_cosine`, `sem_row_zscore` via `intfloat/multilingual-e5-small`, 118M, 384-dim)
     to close paraphrase blind spots on ultra-long English tables (`NQ-Tables`) and separate
     statistically from pure-lexical `Heuristic AdaRow-MD`.
  2. Uncapped Row Distillation (`max_rows_per_table=0`):
     Scores ALL rows of 1,000 strictly disjoint `GN-TRVN` training tables (eliminating the 24-row cap)
     and verifies zero overlap with `Dev` and `Test` gold documents & query IDs.
  3. True Multi-Seed Variance (`seeds = 42, 123, 2026`):
     Trains and evaluates 3 independent seeds of BOTH `Lexical-Only LearnedRowSelector` (10-dim, 396 params)
     and `Hybrid Semantic+Lexical LearnedRowSelector` (12-dim, 462 params), reporting `mean ± std` across
     distillation agreement, feature importance `ΔKL`, and all downstream benchmarks.
  4. Strict Experimental Hygiene & Multiple-Testing Control:
     - ZERO test-set peeking: `GN-TRVN` `α` & `β` calibrated strictly on `Dev (300q)`;
       `FeTaQA` uses pre-specified `Hybrid α=0.50, β=0.70`;
       `NQ-Tables` uses pre-specified Symmetric `Dense bge-m3, β=0.70`.
     - Step-down Holm-Bonferroni correction (`apply_holm_bonferroni`) over EVERY benchmark's
       significance family (reporting both raw and Holm-adjusted Student t-test & Wilcoxon p-values).
     - Honest end-to-end latency: includes `RowSemanticEncoder` row-encoding overhead inside
       `end_to_end_ms_per_q`, reports BOTH `speedup_vs_raw1024` AND `speedup_vs_raw2048`,
       and uses the fixed symmetric tokenization+GPU timer in `Qwen3Reranker.score_pairs`.

Estimated runtime on Kaggle T4 x2 (with Run #4 Output attached as input cache): ~35-48 minutes, < 6 GB RAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_kaggle_gpu_experiments import (  # noqa: E402
    _cleanup_gpu,
    build_sparse_structures,
    ensure_gntrvn_files,
    eval_ranked_lists,
    sig_test_pair,
)
from vn_table_ir.data_loader import DEFAULT_GNTRVN_DIR, load_gntrvn_benchmark  # noqa: E402
from vn_table_ir.dense_indexer import (  # noqa: E402
    CrossEncoderReranker,
    DenseBiEncoder,
    Qwen3Reranker,
    RowSemanticEncoder,
    VectorIndexBenchmark,
)
from vn_table_ir.evaluator import apply_holm_bonferroni  # noqa: E402
from vn_table_ir.hybrid_fusion import (  # noqa: E402
    calibrate_convex_alpha_on_dev,
    calibrate_stage2_beta_on_dev,
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
)
from vn_table_ir.learned_row_selector import (  # noqa: E402
    FEATURE_NAMES,
    HYBRID_FEATURE_NAMES,
    LearnedRowSelector,
    append_semantic_row_features,
    extract_table_row_features,
    format_row_for_semantic_encoder,
)
from vn_table_ir.markdown_parser import MarkdownDocumentParser  # noqa: E402
from vn_table_ir.models import StructuredValueBM25FRetriever  # noqa: E402
from vn_table_ir.open_vitabqa_loader import (  # noqa: E402
    load_fetaqa_benchmark,
    load_nqtables_benchmark,
)
from vn_table_ir.table_serializer import (  # noqa: E402
    _active_columns,
    _clean_text,
    _format_row_native_md,
    build_adaptive_native_markdown,
)


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _find_cached_file(search_dirs: Sequence[Path], patterns: Sequence[str]) -> Optional[Path]:
    for d in search_dirs:
        if d is None or not d.exists():
            continue
        for pat in patterns:
            hits = sorted(d.glob(pat))
            if hits:
                return hits[0]
    return None


def _load_or_encode_bge_gntrvn(
    bench,
    raw_doc_texts: Sequence[str],
    search_dirs: Sequence[Path],
    cache_dir: Path,
    max_length: int = 1024,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_docs = len(bench.docs)
    n_dev = len(bench.dev_queries)
    n_test = len(bench.test_queries)

    d_hit = _find_cached_file(search_dirs, [f"bge_m3_docs_ml{max_length}_{n_docs}.npy", f"*bge*docs*{max_length}*{n_docs}*.npy", f"*bge*docs*_{n_docs}.npy"])
    qd_hit = _find_cached_file(search_dirs, [f"bge_m3_qdev_ml{max_length}_{n_dev}.npy", f"*bge*qdev*{max_length}*{n_dev}*.npy", f"*bge*qdev*_{n_dev}.npy"])
    qt_hit = _find_cached_file(search_dirs, [f"bge_m3_qtest_ml{max_length}_{n_test}.npy", f"*bge*qtest*{max_length}*{n_test}*.npy", f"*bge*qtest*_{n_test}.npy"])

    if d_hit and qd_hit and qt_hit:
        print(f"  [Cache HIT] BGE-M3 GN-TRVN embeddings loaded from {d_hit.parent}")
        return (
            np.load(d_hit).astype(np.float32),
            np.load(qd_hit).astype(np.float32),
            np.load(qt_hit).astype(np.float32),
        )

    enc = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=max_length, batch_size=batch_size)
    if d_hit:
        print(f"  [Cache HIT] BGE-M3 GN-TRVN docs loaded from {d_hit.name}")
        d_emb = np.load(d_hit).astype(np.float32)
    else:
        print(f"  [Encode] Encoding GN-TRVN ({n_docs:,} docs) with BAAI/bge-m3...")
        d_emb = enc.encode(raw_doc_texts, is_query=False, cache_path=cache_dir / f"bge_m3_docs_ml{max_length}_{n_docs}.npy")
    if qd_hit:
        qd_emb = np.load(qd_hit).astype(np.float32)
    else:
        qd_emb = enc.encode([q[1] for q in bench.dev_queries], is_query=True, cache_path=cache_dir / f"bge_m3_qdev_ml{max_length}_{n_dev}.npy")
    if qt_hit:
        qt_emb = np.load(qt_hit).astype(np.float32)
    else:
        qt_emb = enc.encode([q[1] for q in bench.test_queries], is_query=True, cache_path=cache_dir / f"bge_m3_qtest_ml{max_length}_{n_test}.npy")
    del enc
    _cleanup_gpu()
    return d_emb, qd_emb, qt_emb


def precompute_candidate_row_semantics(
    row_sem_encoder: RowSemanticEncoder,
    queries: Sequence[Tuple[str, str, str]],
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    parsed_doc_map: Dict[str, Any],
    candidate_k: int = 30,
    max_sem_rows_per_doc: int = 512,
) -> Tuple[Dict[Tuple[str, str], Dict[Tuple[int, int], float]], Dict[str, Any]]:
    """Precompute e5-small query-row cosines ONCE per unique candidate doc across a benchmark.

    Measures exact CUDA-synchronized wall time so `sem_prep_ms_per_q` is honestly accounted for
    in `end_to_end_ms_per_q`.
    """
    _cuda_sync()
    t0 = time.perf_counter()

    # Collect unique candidate docs across Top-K of all queries
    unique_dids: List[str] = []
    seen_dids = set()
    for qid, _, _ in queries:
        for did, _ in stage1_rankings.get(qid, [])[:candidate_k]:
            if did not in seen_dids and did in parsed_doc_map:
                seen_dids.add(did)
                unique_dids.append(did)

    # Extract formatted row strings for each unique candidate doc
    doc_row_keys: Dict[str, List[Tuple[int, int]]] = {}
    doc_row_spans: Dict[str, Tuple[int, int]] = {}
    all_row_texts: List[str] = []
    capped_docs = 0

    for did in unique_dids:
        pd_doc = parsed_doc_map[did]
        if not pd_doc.tables:
            continue
        r_keys: List[Tuple[int, int]] = []
        start_ix = len(all_row_texts)
        doc_rows_added = 0
        for tbl in pd_doc.tables:
            active_cols = _active_columns(tbl)
            if not active_cols:
                continue
            for r_idx in range(tbl.num_rows):
                if max_sem_rows_per_doc > 0 and doc_rows_added >= max_sem_rows_per_doc:
                    capped_docs += 1
                    break
                r_keys.append((tbl.table_id, r_idx))
                all_row_texts.append(format_row_for_semantic_encoder(pd_doc, tbl, r_idx, active_cols))
                doc_rows_added += 1
            if max_sem_rows_per_doc > 0 and doc_rows_added >= max_sem_rows_per_doc:
                break
        if r_keys:
            doc_row_keys[did] = r_keys
            doc_row_spans[did] = (start_ix, len(all_row_texts))

    q_texts = [q[1] for q in queries]
    q_embs = row_sem_encoder.encode(q_texts, is_query=True)
    r_embs = row_sem_encoder.encode(all_row_texts, is_query=False) if all_row_texts else np.zeros((0, 384), dtype=np.float32)

    row_sem_map: Dict[Tuple[str, str], Dict[Tuple[int, int], float]] = {}
    for q_i, (qid, _, _) in enumerate(queries):
        q_vec = q_embs[q_i]
        for did, _ in stage1_rankings.get(qid, [])[:candidate_k]:
            span = doc_row_spans.get(did)
            if span is None:
                continue
            s_ix, e_ix = span
            cos_vals = r_embs[s_ix:e_ix] @ q_vec
            r_keys = doc_row_keys[did]
            row_sem_map[(qid, did)] = {k: float(v) for k, v in zip(r_keys, cos_vals)}

    _cuda_sync()
    sem_ms_total = (time.perf_counter() - t0) * 1000.0
    stats = {
        "encoder": row_sem_encoder.model_name,
        "unique_candidate_docs": len(unique_dids),
        "total_rows_encoded": len(all_row_texts),
        "capped_docs_gt_max_rows": capped_docs,
        "max_sem_rows_per_doc": max_sem_rows_per_doc,
        "sem_prep_ms_total": round(sem_ms_total, 2),
        "sem_prep_ms_per_q": round(sem_ms_total / max(len(queries), 1), 2),
    }
    return row_sem_map, stats


def run_hybrid_rerank(
    reranker,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, Any],
    doc_int_map: Dict[str, int],
    struct_idx,
    qp_struct,
    candidate_k: int = 30,
    mode: str = "raw",
    max_chars: int = 1500,
    row_selector: Optional[LearnedRowSelector] = None,
    row_sem_map: Optional[Dict[Tuple[str, str], Dict[Tuple[int, int], float]]] = None,
    sem_prep_ms_per_q: float = 0.0,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, Any]]:
    """Unified 5-mode Stage-2 reranker with symmetric CUDA-synchronized end-to-end latency."""
    assert mode in {"raw", "heuristic_adarow", "learned_lex", "semantic_only", "learned_hybrid"}

    _cuda_sync()
    t0 = time.perf_counter()

    pairs: List[Tuple[str, str]] = []
    pair_meta: List[Tuple[str, str]] = []
    pruned_tot = 0
    total_rows_tot = 0

    for qid, qtxt, _ in queries:
        cands = stage1_rankings.get(qid, [])[:candidate_k]
        plan = qp_struct.analyze(qtxt, query_id=qid) if mode != "raw" else None
        for did, _ in cands:
            if mode == "raw":
                txt = raw_doc_map.get(did, "")
            else:
                pd_doc = parsed_doc_map.get(did)
                if pd_doc is None or not pd_doc.tables:
                    txt = raw_doc_map.get(did, "")
                else:
                    r_sem = row_sem_map.get((qid, did)) if row_sem_map is not None else None
                    txt, _, _, st = build_adaptive_native_markdown(
                        parsed_doc=pd_doc,
                        index=struct_idx,
                        doc_int_id=doc_int_map.get(did, -1),
                        plan=plan,
                        max_chars=max_chars,
                        min_rows=3,
                        include_value_tags=False,
                        row_selector=(row_selector if mode in {"learned_lex", "learned_hybrid"} else None),
                        row_sem_scores=(r_sem if mode in {"semantic_only", "learned_hybrid"} else None),
                        semantic_only=(mode == "semantic_only"),
                    )
                    pruned_tot += st["pruned_rows"]
                    total_rows_tot += st["total_rows"]
            pairs.append((qtxt, txt))
            pair_meta.append((qid, did))

    scores, tele = reranker.score_pairs(pairs)
    _cuda_sync()
    rerank_wall_ms_per_q = round((time.perf_counter() - t0) * 1000.0 / max(len(queries), 1), 2)
    uses_sem = mode in {"semantic_only", "learned_hybrid"}
    e2e_ms_per_q = round(rerank_wall_ms_per_q + (sem_prep_ms_per_q if uses_sem else 0.0), 2)

    score_map: Dict[str, Dict[str, float]] = {}
    for (qid, did), sc in zip(pair_meta, scores):
        score_map.setdefault(qid, {})[did] = float(sc)

    out_rankings: Dict[str, List[Tuple[str, float]]] = {}
    for qid, _, _ in queries:
        s1 = stage1_rankings.get(qid, [])
        head = [(d, score_map.get(qid, {}).get(d, -1e9)) for d, _ in s1[:candidate_k]]
        head.sort(key=lambda x: x[1], reverse=True)
        tail = [(d, sc - 1000.0) for d, sc in s1[candidate_k:]]
        out_rankings[qid] = head + tail

    eff = {
        "mean_tokens": tele.get("mean_tokens", 0.0),
        "rerank_wall_ms_per_q": rerank_wall_ms_per_q,
        "sem_prep_ms_per_q": round(sem_prep_ms_per_q if uses_sem else 0.0, 2),
        "end_to_end_ms_per_q": e2e_ms_per_q,
        "ms_per_pair": tele.get("ms_per_pair", 0.0),
        "pruned_rows_pct": round(100.0 * pruned_tot / max(total_rows_tot, 1), 2),
    }
    return out_rankings, eff


def _aggregate_seed_dicts(seed_rows: Sequence[Dict[str, Any]], metric_keys: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(seed_rows)}
    for k in metric_keys:
        vals = [float(r[k]) for r in seed_rows if k in r]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=0)), 4)
    return out


def distill_multiseed_lex_and_hybrid(
    teacher_reranker: CrossEncoderReranker,
    row_sem_encoder: RowSemanticEncoder,
    mined_triples: Sequence[Tuple[str, str, str, List[str]]],
    parsed_doc_map: Dict[str, Any],
    doc_int_map: Dict[str, int],
    struct_idx,
    qp_struct,
    out_dir: Path,
    seeds: Sequence[int],
    max_tables: int = 1000,
    max_rows_per_table: int = 0,
    temperature: float = 2.0,
) -> Tuple[Dict[int, LearnedRowSelector], Dict[int, LearnedRowSelector], Dict[str, Any]]:
    """Uncapped multi-seed distillation producing BOTH 10-dim Lexical AND 12-dim Hybrid selectors."""
    ckpt_path = out_dir / "hybrid_distill_ckpt.json"
    if ckpt_path.exists():
        all_exist = all(
            (out_dir / f"lexical_selector_seed{s}.json").exists()
            and (out_dir / f"hybrid_selector_seed{s}.json").exists()
            for s in seeds
        )
        if all_exist:
            print(f"  [Cache HIT] Loaded all {len(seeds)}x2 multi-seed selectors from {out_dir}")
            lex_sels = {s: LearnedRowSelector.load(out_dir / f"lexical_selector_seed{s}.json") for s in seeds}
            hyb_sels = {s: LearnedRowSelector.load(out_dir / f"hybrid_selector_seed{s}.json") for s in seeds}
            return lex_sels, hyb_sels, json.loads(ckpt_path.read_text(encoding="utf-8"))

    tensor_cache = out_dir / "hybrid_distill_tensors.pkl"
    if tensor_cache.exists():
        print(f"  [Cache HIT] Loaded uncapped teacher+semantic distillation tensors from {tensor_cache}")
        cached = pickle.loads(tensor_cache.read_bytes())
        lex_samples = cached["lex_samples"]
        hyb_samples = cached["hyb_samples"]
        distill_stats = cached["distill_stats"]
    else:
        pairs_to_score: List[Tuple[str, str]] = []
        sem_row_texts: List[str] = []
        table_queries: List[str] = []
        table_spans: List[Tuple[np.ndarray, int, int]] = []
        row_counts: List[int] = []

        used = 0
        for qid, qtxt, pos_id, _ in mined_triples:
            if used >= max_tables:
                break
            pd_doc = parsed_doc_map.get(pos_id)
            if pd_doc is None or not pd_doc.tables:
                continue
            plan = qp_struct.analyze(qtxt, query_id=qid)
            row_keys, feats = extract_table_row_features(pd_doc, struct_idx, doc_int_map[pos_id], plan)
            if len(row_keys) < 2:
                continue
            if max_rows_per_table > 0 and len(row_keys) > max_rows_per_table:
                row_keys = row_keys[:max_rows_per_table]
                feats = feats[:max_rows_per_table]

            tbl_map = {t.table_id: t for t in pd_doc.tables}
            title = _clean_text(pd_doc.title, max_chars=120)
            start_ix = len(pairs_to_score)
            for tid, r_idx in row_keys:
                tbl = tbl_map[tid]
                active_cols = _active_columns(tbl)
                hdrs = [
                    (_clean_text(tbl.headers[c]).replace("|", "/") if c < len(tbl.headers) else "")
                    for c in active_cols
                ]
                hdr_md = "| " + " | ".join(hdrs) + " |\n| " + " | ".join(["---"] * len(active_cols)) + " |"
                row_md = _format_row_native_md(tbl, r_idx, active_cols, max_cell_chars=96)
                doc_str = f"{title}\n{hdr_md}\n{row_md}" if title else f"{hdr_md}\n{row_md}"
                pairs_to_score.append((qtxt, doc_str))
                sem_row_texts.append(format_row_for_semantic_encoder(pd_doc, tbl, r_idx, active_cols))
            table_queries.append(qtxt)
            table_spans.append((feats, start_ix, len(pairs_to_score)))
            row_counts.append(len(row_keys))
            used += 1

        print(
            f"  [Distill] Scoring ALL {len(pairs_to_score):,} rows across {len(table_spans):,} disjoint train tables "
            f"(max_rows_in_table={max(row_counts) if row_counts else 0}, cap={'NONE' if max_rows_per_table <= 0 else max_rows_per_table})..."
        )
        logits, tele = teacher_reranker.score_pairs(pairs_to_score)
        print(f"  [Distill] Teacher finished in {tele['total_ms']/1000.0:.1f}s (mean {tele['mean_tokens']:.1f} tok/row)")

        print(f"  [Distill] Encoding {len(table_queries):,} queries + {len(sem_row_texts):,} rows with {row_sem_encoder.model_name}...")
        t_sem = time.perf_counter()
        q_embs = row_sem_encoder.encode(table_queries, is_query=True)
        r_embs = row_sem_encoder.encode(sem_row_texts, is_query=False)
        sem_sec = round(time.perf_counter() - t_sem, 2)
        print(f"  [Distill] Semantic row encoding finished in {sem_sec:.1f}s")

        lex_samples: List[Tuple[np.ndarray, np.ndarray]] = []
        hyb_samples: List[Tuple[np.ndarray, np.ndarray]] = []
        for t_i, (feats, s_ix, e_ix) in enumerate(table_spans):
            z = np.asarray(logits[s_ix:e_ix], dtype=np.float32)
            cos_vec = (r_embs[s_ix:e_ix] @ q_embs[t_i]).astype(np.float32)
            lex_samples.append((feats, z))
            hyb_samples.append((append_semantic_row_features(feats, cos_vec), z))

        distill_stats = {
            "n_tables": len(table_spans),
            "total_rows_scored": len(pairs_to_score),
            "max_rows_in_single_table": int(max(row_counts)) if row_counts else 0,
            "tables_gt_24_rows": int(sum(1 for r in row_counts if r > 24)),
            "row_cap": ("NONE (uncapped)" if max_rows_per_table <= 0 else int(max_rows_per_table)),
            "teacher_ms": tele["total_ms"],
            "semantic_encode_sec": sem_sec,
        }
        tensor_cache.write_bytes(
            pickle.dumps({"lex_samples": lex_samples, "hyb_samples": hyb_samples, "distill_stats": distill_stats})
        )

    lex_sels: Dict[int, LearnedRowSelector] = {}
    hyb_sels: Dict[int, LearnedRowSelector] = {}
    lex_summaries: List[Dict[str, Any]] = []
    hyb_summaries: List[Dict[str, Any]] = []

    for s in seeds:
        sel_l = LearnedRowSelector(in_dim=len(FEATURE_NAMES), feature_names=FEATURE_NAMES)
        sum_l = sel_l.fit_listwise_kl(lex_samples, temperature=temperature, epochs=160, seed=s)
        sel_l.save(out_dir / f"lexical_selector_seed{s}.json")
        lex_sels[s] = sel_l
        lex_summaries.append(sum_l)

        sel_h = LearnedRowSelector(in_dim=len(HYBRID_FEATURE_NAMES), feature_names=HYBRID_FEATURE_NAMES)
        sum_h = sel_h.fit_listwise_kl(hyb_samples, temperature=temperature, epochs=160, seed=s)
        sel_h.save(out_dir / f"hybrid_selector_seed{s}.json")
        hyb_sels[s] = sel_h
        hyb_summaries.append(sum_h)
        print(
            f"    [Seed {s}] Lexical (396p): Top1={sum_l['val_teacher_top1_agreement']:.4f}, Top3={sum_l['val_teacher_top3_agreement']:.4f}, KL={sum_l['val_kl_loss']:.4f} | "
            f"Hybrid (462p): Top1={sum_h['val_teacher_top1_agreement']:.4f}, Top3={sum_h['val_teacher_top3_agreement']:.4f}, KL={sum_h['val_kl_loss']:.4f}"
        )

    # Aggregate 12-feature ΔKL importance mean ± std across seeds
    hyb_imp_agg = {}
    for fn in HYBRID_FEATURE_NAMES:
        vals = [float(sm["feature_importance_delta_kl"].get(fn, 0.0)) for sm in hyb_summaries]
        hyb_imp_agg[fn] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals, ddof=0)), 5)}

    summary_payload = {
        "seeds": list(seeds),
        "distill_stats": distill_stats,
        "lexical_10feat_396p": {
            "per_seed": lex_summaries,
            "aggregate": _aggregate_seed_dicts(
                lex_summaries, ["val_teacher_top1_agreement", "val_teacher_top3_agreement", "val_kl_loss"]
            ),
        },
        "hybrid_12feat_462p": {
            "per_seed": hyb_summaries,
            "aggregate": _aggregate_seed_dicts(
                hyb_summaries, ["val_teacher_top1_agreement", "val_teacher_top3_agreement", "val_kl_loss"]
            ),
            "feature_importance_delta_kl_mean_std": hyb_imp_agg,
        },
    }
    ckpt_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return lex_sels, hyb_sels, summary_payload


def _evaluate_5way_benchmark(
    bench_name: str,
    reranker: CrossEncoderReranker,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, Any],
    doc_int_map: Dict[str, int],
    struct_idx,
    qp_struct,
    row_sem_map: Dict[Tuple[str, str], Dict[Tuple[int, int], float]],
    sem_stats: Dict[str, Any],
    lex_sels: Dict[int, LearnedRowSelector],
    hyb_sels: Dict[int, LearnedRowSelector],
    seeds: Sequence[int],
    candidate_k: int,
    ada_max_chars: int,
    beta_s1: float,
    beta_source: str,
    long_qids: Sequence[str],
    run_oracle_pareto: bool = True,
    bs_512: int = 32,
    bs_1024: int = 16,
    bs_2048: int = 8,
) -> Dict[str, Any]:
    """Run controlled 5-way ablation + 3-seed stability + Long>512 Pareto + Holm-Bonferroni."""
    qids = [q[0] for q in queries]
    long_set = set(long_qids)
    long_queries = [q for q in queries if q[0] in long_set]
    long_qrels = {q[0]: qrels[q[0]] for q in long_queries if q[0] in qrels}
    sem_ms = float(sem_stats.get("sem_prep_ms_per_q", 0.0))

    # 1-batch warmup
    if queries:
        c0 = stage1_rankings.get(queries[0][0], [])[:2]
        if c0:
            reranker.max_length = 512
            reranker.batch_size = min(bs_512, 4)
            reranker.score_pairs([(queries[0][1], raw_doc_map.get(d, "")[:300]) for d, _ in c0])
            _cuda_sync()

    reranker.max_length = 512
    reranker.batch_size = bs_512

    primary_seed = seeds[0]
    mode_specs = [
        ("Raw Full MD @ 512", "raw", None),
        ("Heuristic Lexical AdaRow @ 512", "heuristic_adarow", None),
        (f"Lexical Learned-AdaRow @ 512 (s{primary_seed})", "learned_lex", lex_sels[primary_seed]),
        ("Semantic-Only AdaRow @ 512 (e5-small)", "semantic_only", None),
        (f"Hybrid Sem+Lex Learned-AdaRow @ 512 (s{primary_seed})", "learned_hybrid", hyb_sels[primary_seed]),
    ]

    summary_rows: List[Dict[str, Any]] = []
    pq_all: Dict[str, Dict[str, Dict[str, float]]] = {}
    pq_long: Dict[str, Dict[str, Dict[str, float]]] = {}
    raw_512_ms = None

    for label, mode, sel in mode_specs:
        rk, eff = run_hybrid_rerank(
            reranker,
            stage1_rankings,
            queries,
            raw_doc_map,
            parsed_doc_map,
            doc_int_map,
            struct_idx,
            qp_struct,
            candidate_k=candidate_k,
            mode=mode,
            max_chars=ada_max_chars,
            row_selector=sel,
            row_sem_map=row_sem_map,
            sem_prep_ms_per_q=sem_ms,
        )
        rk_s1 = {q: fuse_stage1_stage2_candidates(stage1_rankings[q], rk[q], candidate_k, beta_s1) for q in qids}
        if mode == "raw":
            raw_512_ms = eff["end_to_end_ms_per_q"]

        for tag, rk_use in [(label, rk), (f"{label} + S1", rk_s1)]:
            sm, pq, _ = eval_ranked_lists(tag, rk_use, queries, qrels, tau=0.95)
            sm_l, pq_l, _ = (
                eval_ranked_lists(tag, rk_use, long_queries, long_qrels, tau=0.95)
                if long_queries
                else ({"MAP": 0.0, "NDCG@10": 0.0}, {}, None)
            )
            sm["Long>512_MAP"] = sm_l["MAP"]
            sm["Long>512_NDCG@10"] = sm_l["NDCG@10"]
            sm.update(eff)
            summary_rows.append(sm)
            pq_all[tag] = pq
            pq_long[tag] = pq_l
            print(
                f"    [{bench_name}] {tag:55s} | MAP={sm['MAP']:.4f} | Long>512={sm['Long>512_MAP']:.4f} | "
                f"P@1={sm['P@1']:.4f} | NDCG@10={sm['NDCG@10']:.4f} | e2e={eff['end_to_end_ms_per_q']:.1f}ms/q"
            )

    # Multi-seed runs (seeds[1:]) for BOTH Lexical-Only and Hybrid Learned-AdaRow
    seed_records_lex: List[Dict[str, Any]] = []
    seed_records_hyb: List[Dict[str, Any]] = []
    # Seed 0 already ran above — extract its metrics cleanly
    for r in summary_rows:
        m_name = r.get("Model", r.get("model"))
        if m_name == f"Lexical Learned-AdaRow @ 512 (s{primary_seed})":
            seed_records_lex.append({"seed": primary_seed, "MAP": r["MAP"], "Long>512_MAP": r["Long>512_MAP"], "P@1": r["P@1"], "NDCG@10": r["NDCG@10"]})
        elif m_name == f"Lexical Learned-AdaRow @ 512 (s{primary_seed}) + S1":
            seed_records_lex[-1].update({"MAP_S1": r["MAP"], "Long>512_MAP_S1": r["Long>512_MAP"], "NDCG@10_S1": r["NDCG@10"]})
        elif m_name == f"Hybrid Sem+Lex Learned-AdaRow @ 512 (s{primary_seed})":
            seed_records_hyb.append({"seed": primary_seed, "MAP": r["MAP"], "Long>512_MAP": r["Long>512_MAP"], "P@1": r["P@1"], "NDCG@10": r["NDCG@10"]})
        elif m_name == f"Hybrid Sem+Lex Learned-AdaRow @ 512 (s{primary_seed}) + S1":
            seed_records_hyb[-1].update({"MAP_S1": r["MAP"], "Long>512_MAP_S1": r["Long>512_MAP"], "NDCG@10_S1": r["NDCG@10"]})

    for s in seeds[1:]:
        for mode_key, sel_map, rec_list in [
            ("learned_lex", lex_sels, seed_records_lex),
            ("learned_hybrid", hyb_sels, seed_records_hyb),
        ]:
            rk, _ = run_hybrid_rerank(
                reranker,
                stage1_rankings,
                queries,
                raw_doc_map,
                parsed_doc_map,
                doc_int_map,
                struct_idx,
                qp_struct,
                candidate_k=candidate_k,
                mode=mode_key,
                max_chars=ada_max_chars,
                row_selector=sel_map[s],
                row_sem_map=row_sem_map,
                sem_prep_ms_per_q=sem_ms,
            )
            rk_s1 = {q: fuse_stage1_stage2_candidates(stage1_rankings[q], rk[q], candidate_k, beta_s1) for q in qids}
            sm, _, _ = eval_ranked_lists(f"{mode_key}_s{s}", rk, queries, qrels, tau=0.95)
            sm_l, _, _ = eval_ranked_lists(f"{mode_key}_s{s}", rk, long_queries, long_qrels, tau=0.95) if long_queries else ({"MAP": 0.0}, {}, None)
            sm_s1, _, _ = eval_ranked_lists(f"{mode_key}_s{s}_S1", rk_s1, queries, qrels, tau=0.95)
            sm_s1_l, _, _ = eval_ranked_lists(f"{mode_key}_s{s}_S1", rk_s1, long_queries, long_qrels, tau=0.95) if long_queries else ({"MAP": 0.0}, {}, None)
            rec = {
                "seed": s,
                "MAP": sm["MAP"],
                "Long>512_MAP": sm_l["MAP"],
                "P@1": sm["P@1"],
                "NDCG@10": sm["NDCG@10"],
                "MAP_S1": sm_s1["MAP"],
                "Long>512_MAP_S1": sm_s1_l["MAP"],
                "NDCG@10_S1": sm_s1["NDCG@10"],
            }
            rec_list.append(rec)
            print(f"    [{bench_name} Seed {s}] {mode_key:15s} | MAP={rec['MAP']:.4f} (S1={rec['MAP_S1']:.4f}) | Long={rec['Long>512_MAP']:.4f} (S1={rec['Long>512_MAP_S1']:.4f})")

    # Optional Long > 512 Oracle Pareto (@1024 and @2048) on the exact same run for fair 1024 & 2048 speedup!
    oracle_pareto: List[Dict[str, Any]] = []
    oracle_pq: Dict[str, Dict[str, Dict[str, float]]] = {}
    if run_oracle_pareto and long_queries:
        for lbl_o, ml_o, bs_o in [("Raw Full MD @ 1024", 1024, bs_1024), ("Raw Full MD @ 2048", 2048, bs_2048)]:
            reranker.max_length = ml_o
            reranker.batch_size = bs_o
            rk_o, eff_o = run_hybrid_rerank(
                reranker,
                stage1_rankings,
                long_queries,
                raw_doc_map,
                parsed_doc_map,
                doc_int_map,
                struct_idx,
                qp_struct,
                candidate_k=candidate_k,
                mode="raw",
                max_chars=8000,
            )
            rk_o_s1 = {
                q[0]: fuse_stage1_stage2_candidates(stage1_rankings[q[0]], rk_o[q[0]], candidate_k, beta_s1)
                for q in long_queries
            }
            for tag_o, r_use in [(lbl_o, rk_o), (f"{lbl_o} + S1", rk_o_s1)]:
                smo, pqo, _ = eval_ranked_lists(tag_o, r_use, long_queries, long_qrels, tau=0.95)
                smo.update(eff_o)
                oracle_pareto.append(smo)
                oracle_pq[tag_o] = pqo
                print(
                    f"    [{bench_name} Long>512 Oracle] {tag_o:30s} | MAP={smo['MAP']:.4f} | "
                    f"NDCG@10={smo['NDCG@10']:.4f} | mean_tok={eff_o['mean_tokens']:.1f} | e2e={eff_o['end_to_end_ms_per_q']:.1f}ms/q"
                )
        reranker.max_length = 512
        reranker.batch_size = bs_512

        # Compute BOTH speedup_vs_raw1024 AND speedup_vs_raw2048 for Long>512
        ms_1024 = next((r["end_to_end_ms_per_q"] for r in oracle_pareto if r.get("Model", r.get("model")) == "Raw Full MD @ 1024"), None)
        ms_2048 = next((r["end_to_end_ms_per_q"] for r in oracle_pareto if r.get("Model", r.get("model")) == "Raw Full MD @ 2048"), None)
        for r in summary_rows:
            e2e = max(float(r.get("end_to_end_ms_per_q", 1.0)), 1e-6)
            if ms_1024:
                r["speedup_vs_raw1024"] = round(ms_1024 / e2e, 2)
            if ms_2048:
                r["speedup_vs_raw2048"] = round(ms_2048 / e2e, 2)

    # Significance test family with step-down Holm-Bonferroni correction
    hyb_lbl = f"Hybrid Sem+Lex Learned-AdaRow @ 512 (s{primary_seed})"
    lex_lbl = f"Lexical Learned-AdaRow @ 512 (s{primary_seed})"
    heur_lbl = "Heuristic Lexical AdaRow @ 512"
    sem_lbl = "Semantic-Only AdaRow @ 512 (e5-small)"
    raw_lbl = "Raw Full MD @ 512"

    sig_all_raw: List[Dict[str, Any]] = []
    for prop, base in [
        (hyb_lbl, raw_lbl),
        (hyb_lbl, heur_lbl),
        (hyb_lbl, lex_lbl),
        (hyb_lbl, sem_lbl),
        (f"{hyb_lbl} + S1", f"{raw_lbl} + S1"),
        (f"{hyb_lbl} + S1", f"{heur_lbl} + S1"),
        (f"{hyb_lbl} + S1", f"{lex_lbl} + S1"),
        (f"{hyb_lbl} + S1", f"{sem_lbl} + S1"),
    ]:
        if prop in pq_all and base in pq_all:
            sig_all_raw.append(sig_test_pair(prop, pq_all[prop], base, pq_all[base]))
    sig_all_holm = apply_holm_bonferroni(sig_all_raw)

    sig_long_raw: List[Dict[str, Any]] = []
    if long_queries:
        for prop, base in [
            (hyb_lbl, raw_lbl),
            (hyb_lbl, heur_lbl),
            (hyb_lbl, lex_lbl),
            (hyb_lbl, sem_lbl),
            (f"{hyb_lbl} + S1", f"{raw_lbl} + S1"),
            (f"{hyb_lbl} + S1", f"{heur_lbl} + S1"),
            (f"{hyb_lbl} + S1", f"{lex_lbl} + S1"),
        ]:
            if prop in pq_long and base in pq_long:
                sig_long_raw.append(sig_test_pair(prop, pq_long[prop], base, pq_long[base]))
        for o_lbl in ["Raw Full MD @ 1024", "Raw Full MD @ 2048"]:
            if o_lbl in oracle_pq and hyb_lbl in pq_long:
                sig_long_raw.append(sig_test_pair(hyb_lbl, pq_long[hyb_lbl], o_lbl, oracle_pq[o_lbl]))
            if f"{o_lbl} + S1" in oracle_pq and f"{hyb_lbl} + S1" in pq_long:
                sig_long_raw.append(
                    sig_test_pair(f"{hyb_lbl} + S1", pq_long[f"{hyb_lbl} + S1"], f"{o_lbl} + S1", oracle_pq[f"{o_lbl} + S1"])
                )
    sig_long_holm = apply_holm_bonferroni(sig_long_raw)

    multiseed_keys = ["MAP", "Long>512_MAP", "P@1", "NDCG@10", "MAP_S1", "Long>512_MAP_S1", "NDCG@10_S1"]
    return {
        "benchmark": bench_name,
        "n_queries": len(queries),
        "n_long_gt_512": len(long_queries),
        "beta_s1": beta_s1,
        "beta_source": beta_source,
        "semantic_prep_stats": sem_stats,
        "summary_table": summary_rows,
        "oracle_pareto_long_gt_512": oracle_pareto,
        "multiseed_lexical_10feat": {
            "per_seed": seed_records_lex,
            "aggregate": _aggregate_seed_dicts(seed_records_lex, multiseed_keys),
        },
        "multiseed_hybrid_12feat": {
            "per_seed": seed_records_hyb,
            "aggregate": _aggregate_seed_dicts(seed_records_hyb, multiseed_keys),
        },
        "significance_all_holm": sig_all_holm,
        "significance_long_gt_512_holm": sig_long_holm,
    }


def _run_qwen3_long_comparison(
    bench_name: str,
    qwen_reranker: Qwen3Reranker,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    long_queries: Sequence[Tuple[str, str, str]],
    long_qrels: Dict[str, Dict[str, int]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, Any],
    doc_int_map: Dict[str, int],
    struct_idx,
    qp_struct,
    row_sem_map: Dict[Tuple[str, str], Dict[Tuple[int, int], float]],
    sem_prep_ms_per_q: float,
    lex_sel: LearnedRowSelector,
    hyb_sel: LearnedRowSelector,
    candidate_k: int,
    ada_max_chars: int,
    beta_s1: float,
) -> Dict[str, Any]:
    """Cross-backbone Causal-LLM Qwen3-0.6B check with FIXED symmetric timer on Long>512."""
    if not long_queries:
        return {"skipped": True}

    # Warmup
    c0 = stage1_rankings.get(long_queries[0][0], [])[:2]
    if c0:
        qwen_reranker.max_length = 512
        qwen_reranker.batch_size = 4
        qwen_reranker.score_pairs([(long_queries[0][1], raw_doc_map.get(d, "")[:300]) for d, _ in c0])
        _cuda_sync()

    configs = [
        ("Qwen3 Raw @ 512", "raw", 512, 1500, 16, None),
        ("Qwen3 Raw @ 1024", "raw", 1024, 3500, 8, None),
        ("Qwen3 Raw @ 2048", "raw", 2048, 8000, 4, None),
        ("Qwen3 Lexical Learned-AdaRow @ 512", "learned_lex", 512, ada_max_chars, 16, lex_sel),
        ("Qwen3 Hybrid Sem+Lex Learned-AdaRow @ 512", "learned_hybrid", 512, ada_max_chars, 16, hyb_sel),
    ]
    rows: List[Dict[str, Any]] = []
    pqs: Dict[str, Dict[str, Dict[str, float]]] = {}
    lqids = [q[0] for q in long_queries]

    for lbl, mode, ml, mc, bs, sel in configs:
        qwen_reranker.max_length = ml
        qwen_reranker.batch_size = bs
        rk, eff = run_hybrid_rerank(
            qwen_reranker,
            stage1_rankings,
            long_queries,
            raw_doc_map,
            parsed_doc_map,
            doc_int_map,
            struct_idx,
            qp_struct,
            candidate_k=candidate_k,
            mode=mode,
            max_chars=mc,
            row_selector=sel,
            row_sem_map=row_sem_map,
            sem_prep_ms_per_q=sem_prep_ms_per_q,
        )
        rk_s1 = {q: fuse_stage1_stage2_candidates(stage1_rankings[q], rk[q], candidate_k, beta_s1) for q in lqids}
        for tag, r_use in [(lbl, rk), (f"{lbl} + S1", rk_s1)]:
            sm, pq, _ = eval_ranked_lists(tag, r_use, long_queries, long_qrels, tau=0.95)
            sm.update(eff)
            rows.append(sm)
            pqs[tag] = pq
            print(
                f"    [Qwen3 {bench_name} Long] {tag:48s} | MAP={sm['MAP']:.4f} | "
                f"NDCG@10={sm['NDCG@10']:.4f} | tok={eff['mean_tokens']:.1f} | e2e={eff['end_to_end_ms_per_q']:.1f}ms/q"
            )

    ms_1024 = next((r["end_to_end_ms_per_q"] for r in rows if r.get("Model", r.get("model")) == "Qwen3 Raw @ 1024"), None)
    ms_2048 = next((r["end_to_end_ms_per_q"] for r in rows if r.get("Model", r.get("model")) == "Qwen3 Raw @ 2048"), None)
    for r in rows:
        e2e = max(float(r.get("end_to_end_ms_per_q", 1.0)), 1e-6)
        if ms_1024:
            r["speedup_vs_raw1024"] = round(ms_1024 / e2e, 2)
        if ms_2048:
            r["speedup_vs_raw2048"] = round(ms_2048 / e2e, 2)

    hyb_t = "Qwen3 Hybrid Sem+Lex Learned-AdaRow @ 512"
    lex_t = "Qwen3 Lexical Learned-AdaRow @ 512"
    sig_raw = []
    for prop, base in [
        (hyb_t, "Qwen3 Raw @ 512"),
        (hyb_t, lex_t),
        (hyb_t, "Qwen3 Raw @ 1024"),
        (hyb_t, "Qwen3 Raw @ 2048"),
        (f"{hyb_t} + S1", "Qwen3 Raw @ 512 + S1"),
        (f"{hyb_t} + S1", f"{lex_t} + S1"),
        (f"{hyb_t} + S1", "Qwen3 Raw @ 1024 + S1"),
        (f"{hyb_t} + S1", "Qwen3 Raw @ 2048 + S1"),
    ]:
        if prop in pqs and base in pqs:
            sig_raw.append(sig_test_pair(prop, pqs[prop], base, pqs[base]))
    return {
        "benchmark": bench_name,
        "n_long_queries": len(long_queries),
        "timer_fixed_symmetric": True,
        "summary_table": rows,
        "significance_holm": apply_holm_bonferroni(sig_raw),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CoG-TabIR Hybrid Hybrid Semantic+Lexical & Multi-Seed Suite")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GNTRVN_DIR)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Run #4 output dir containing cached embeddings/triples")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/cog_tabir_hybrid"))
    parser.add_argument("--seeds", type=str, default="42,123,2026")
    parser.add_argument("--dev-queries", type=int, default=300)
    parser.add_argument("--test-queries", type=int, default=1000)
    parser.add_argument("--distill-tables", type=int, default=1000)
    parser.add_argument("--max-rows-per-table", type=int, default=0, help="0 = uncapped (score ALL rows)")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--ada-max-chars", type=int, default=1500)
    parser.add_argument("--row-encoder", type=str, default="intfloat/multilingual-e5-small")
    parser.add_argument("--row-encoder-bs", type=int, default=256)
    parser.add_argument("--bge-batch-size", type=int, default=32)
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--fetaqa-max-queries", type=int, default=500)
    parser.add_argument("--nq-max-corpus", type=int, default=0, help="0 = ALL 169,898 official NQ-Tables")
    parser.add_argument("--nq-max-queries", type=int, default=0, help="0 = ALL 958 official NQ-Tables test queries")
    parser.add_argument("--skip-qwen3", action="store_true")
    args = parser.parse_args()

    t_global = time.perf_counter()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    search_dirs: List[Path] = [cache_dir, args.out_dir]
    if args.cache_dir is not None:
        search_dirs.insert(0, args.cache_dir)
        if (args.cache_dir / "cache").exists():
            search_dirs.insert(0, args.cache_dir / "cache")

    print("=" * 88)
    print(f"CoG-TabIR Hybrid — Hybrid Semantic+Lexical (12-dim, 462p) + Multi-Seed ({seeds}) + Holm-Bonferroni")
    print("=" * 88)

    # ------------------------------------------------------------------
    # [0] Load GN-TRVN & Build Sparse Structures
    # ------------------------------------------------------------------
    ensure_gntrvn_files(args.data_dir)
    bench = load_gntrvn_benchmark(
        raw_dir=args.data_dir,
        n_dev_queries=args.dev_queries,
        n_test_queries=args.test_queries,
        seed=42,
    )
    doc_ids = [d[0] for d in bench.docs]
    raw_doc_texts = [d[2] for d in bench.docs]
    raw_doc_map = {d[0]: d[2] for d in bench.docs}
    dev_qids = [q[0] for q in bench.dev_queries]
    test_qids = [q[0] for q in bench.test_queries]

    _, _, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=2)
    p_bm25f = StructuredValueBM25FRetriever(
        struct_idx,
        qp_struct,
        k1=1.5,
        zone_weights=(1.0, 2.5, 1.5, 1.0),
        lam_phr=0.35,
        lam_row=0.0,
        lam_val=0.0,
        enable_phrase=True,
        enable_row=False,
        enable_value=False,
        candidate_k=150,
    )
    parsed_doc_map = {pd_d.doc_id: pd_d for pd_d in parsed_docs}
    doc_int_map = {pd_d.doc_id: i for i, pd_d in enumerate(parsed_docs)}

    # ------------------------------------------------------------------
    # [1] Part 1: Uncapped Multi-Seed Distillation (Lexical 10d vs Hybrid 12d)
    # ------------------------------------------------------------------
    print("\n[1/5] Multi-Seed Uncapped Distillation on Disjoint GN-TRVN Train Tables...")
    test_gold_docs = {d for rel in bench.test_qrels.values() for d in rel}
    dev_gold_docs = {d for rel in bench.dev_qrels.values() for d in rel}
    forbidden_docs = test_gold_docs | dev_gold_docs
    forbidden_qids = set(dev_qids) | set(test_qids)

    triples_hit = _find_cached_file(search_dirs, ["lora_triples_n1500_s42.pkl", "lora_triples_*.pkl"])
    if triples_hit is not None:
        mined_triples, used_train_docs, used_train_qids = pickle.loads(triples_hit.read_bytes())
        print(f"  [Cache HIT] Loaded {len(mined_triples)} disjoint train triples from {triples_hit}")
    else:
        q_df = pd.read_parquet(args.data_dir / "queries.parquet")
        qt_map = {str(i): str(t).strip() for i, t in zip(q_df["_id"], q_df["text"]) if isinstance(t, str)}
        qr_tr = pd.read_parquet(args.data_dir / "qrels_train.parquet")
        qr_rows = list(zip(qr_tr["query-id"].astype(str), qr_tr["corpus-id"].astype(str), qr_tr["score"].astype(int)))
        rng_tr = np.random.default_rng(42)
        rng_tr.shuffle(qr_rows)
        mined_triples = []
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
            if len(mined_triples) >= max(args.distill_tables + 200, 1500):
                break
        (cache_dir / "lora_triples_n1500_s42.pkl").write_bytes(
            pickle.dumps((mined_triples, used_train_docs, used_train_qids))
        )

    assert len(used_train_docs & test_gold_docs) == 0, "LEAKAGE: Train docs overlap Test gold docs!"
    assert len(used_train_docs & dev_gold_docs) == 0, "LEAKAGE: Train docs overlap Dev gold docs!"
    assert len(used_train_qids & forbidden_qids) == 0, "LEAKAGE: Train qids overlap Dev/Test qids!"
    print(f"  [Leakage Check PASS] {len(mined_triples)} train triples | 0 overlap with Dev/Test gold docs or qids")

    row_sem_encoder = RowSemanticEncoder(
        model_name=args.row_encoder,
        max_length=128,
        batch_size=args.row_encoder_bs,
    )
    bge_reranker = CrossEncoderReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        max_length=512,
        batch_size=args.rerank_batch_size,
    )

    lex_sels, hyb_sels, distill_report = distill_multiseed_lex_and_hybrid(
        teacher_reranker=bge_reranker,
        row_sem_encoder=row_sem_encoder,
        mined_triples=mined_triples,
        parsed_doc_map=parsed_doc_map,
        doc_int_map=doc_int_map,
        struct_idx=struct_idx,
        qp_struct=qp_struct,
        out_dir=args.out_dir,
        seeds=seeds,
        max_tables=args.distill_tables,
        max_rows_per_table=args.max_rows_per_table,
    )

    # ------------------------------------------------------------------
    # [2] Part 2: GN-TRVN 44,678 Docs — Controlled 5-Way + 3-Seed + Dev-Calibrated α/β
    # ------------------------------------------------------------------
    print("\n[2/5] GN-TRVN (44,678 docs, 1,000 Test uniform) — 5-Way Ablation + 3-Seed + Holm-Bonferroni...")
    d_bge, qd_bge, qt_bge = _load_or_encode_bge_gntrvn(
        bench, raw_doc_texts, search_dirs, cache_dir, max_length=1024, batch_size=args.bge_batch_size
    )
    vib = VectorIndexBenchmark(d_bge, doc_ids)
    sc_d, ix_d, _, _ = vib.search_flat_exact(qd_bge, top_k=100)
    gn_dense_dev = vib.to_ranked_lists(dev_qids, sc_d, ix_d)
    sc_t, ix_t, _, _ = vib.search_flat_exact(qt_bge, top_k=100)
    gn_dense_test = vib.to_ranked_lists(test_qids, sc_t, ix_t)
    del vib, d_bge, qd_bge, qt_bge
    gc.collect()

    gn_sparse_dev = {q[0]: [(r.doc_id, r.score) for r in p_bm25f.search(q[1], top_k=100, query_id=q[0])] for q in bench.dev_queries}
    gn_sparse_test = {q[0]: [(r.doc_id, r.score) for r in p_bm25f.search(q[1], top_k=100, query_id=q[0])] for q in bench.test_queries}

    # Strict Dev-only calibration of alpha (zero test peeking)
    alpha_gn, dev_map_s1, _ = calibrate_convex_alpha_on_dev(gn_sparse_dev, gn_dense_dev, bench.dev_qrels)
    print(f"  [Dev Calibration] GN-TRVN Convex alpha={alpha_gn:.2f} (Dev MAP={dev_map_s1:.4f}, ZERO test peeking)")
    gn_s1_dev = {
        q[0]: convex_score_fusion(gn_sparse_dev[q[0]], gn_dense_dev[q[0]], alpha=alpha_gn, top_k=100)
        for q in bench.dev_queries
    }
    gn_s1_test = {
        q[0]: convex_score_fusion(gn_sparse_test[q[0]], gn_dense_test[q[0]], alpha=alpha_gn, top_k=100)
        for q in bench.test_queries
    }

    # Strict Dev-only calibration of beta_s1 on Raw@512 Dev queries (applied identically to all 5 modes!)
    gn_dev_raw_rk, _ = run_hybrid_rerank(
        bge_reranker,
        gn_s1_dev,
        bench.dev_queries,
        raw_doc_map,
        parsed_doc_map,
        doc_int_map,
        struct_idx,
        qp_struct,
        candidate_k=args.candidate_k,
        mode="raw",
        max_chars=args.ada_max_chars,
    )
    beta_gn, dev_map_s2, _ = calibrate_stage2_beta_on_dev(
        gn_s1_dev, gn_dev_raw_rk, bench.dev_qrels, candidate_k=args.candidate_k
    )
    print(f"  [Dev Calibration] GN-TRVN Stage-2 beta={beta_gn:.2f} (Dev MAP={dev_map_s2:.4f}, fixed identically across all 5 modes)")

    # Exact Long > 512 identification using BGE tokenizer on (query, raw_doc) — exact match to Pareto (n=211)
    gn_long_qids = [
        q[0]
        for q in bench.test_queries
        if any(
            len(bge_reranker.tokenizer(q[1], raw_doc_map.get(d, ""), truncation=False, add_special_tokens=True)["input_ids"]) > 512
            for d in bench.test_qrels.get(q[0], {})
        )
    ]
    print(f"  [GN-TRVN Long>512] Found {len(gn_long_qids)}/{len(bench.test_queries)} test queries with gold doc > 512 tokens")

    gn_row_sem_map, gn_sem_stats = precompute_candidate_row_semantics(
        row_sem_encoder, bench.test_queries, gn_s1_test, parsed_doc_map, candidate_k=args.candidate_k
    )
    print(f"  [GN-TRVN RowSem] {gn_sem_stats}")

    gn_report = _evaluate_5way_benchmark(
        bench_name="GN-TRVN (44.6K)",
        reranker=bge_reranker,
        stage1_rankings=gn_s1_test,
        queries=bench.test_queries,
        qrels=bench.test_qrels,
        raw_doc_map=raw_doc_map,
        parsed_doc_map=parsed_doc_map,
        doc_int_map=doc_int_map,
        struct_idx=struct_idx,
        qp_struct=qp_struct,
        row_sem_map=gn_row_sem_map,
        sem_stats=gn_sem_stats,
        lex_sels=lex_sels,
        hyb_sels=hyb_sels,
        seeds=seeds,
        candidate_k=args.candidate_k,
        ada_max_chars=args.ada_max_chars,
        beta_s1=beta_gn,
        beta_source="dev_calibrated_on_raw512_300q",
        long_qids=gn_long_qids,
        run_oracle_pareto=True,
        bs_512=args.rerank_batch_size,
        bs_1024=max(8, args.rerank_batch_size // 2),
        bs_2048=max(4, args.rerank_batch_size // 4),
    )
    gn_report["alpha_s1_dev_calibrated"] = alpha_gn
    (args.out_dir / "hybrid_gntrvn_ckpt.json").write_text(json.dumps(gn_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Keep GN-TRVN Long>512 subset handy if Qwen3 runs later
    gn_long_queries = [q for q in bench.test_queries if q[0] in set(gn_long_qids)]
    gn_long_qrels = {q[0]: bench.test_qrels[q[0]] for q in gn_long_queries}
    gn_long_s1 = {q[0]: gn_s1_test[q[0]] for q in gn_long_queries}
    gn_long_sem_map = {k: v for k, v in gn_row_sem_map.items() if k[0] in set(gn_long_qids)}
    gn_long_raw_map = {d: raw_doc_map[d] for q in gn_long_queries for d, _ in gn_long_s1[q[0]][: args.candidate_k] if d in raw_doc_map}
    gn_long_parsed_map = {d: parsed_doc_map[d] for d in gn_long_raw_map if d in parsed_doc_map}
    gn_long_doc_int = {d: doc_int_map[d] for d in gn_long_raw_map if d in doc_int_map}
    del gn_row_sem_map, gn_s1_dev, gn_s1_test, gn_sparse_dev, gn_sparse_test, gn_dense_dev, gn_dense_test
    gc.collect()

    # ------------------------------------------------------------------
    # [3] Part 3: Cross-Lingual Zero-Shot FeTaQA (2,003 tables, 500q)
    # ------------------------------------------------------------------
    print("\n[3/5] FeTaQA (2,003 tables, 500q) — Zero-Shot Cross-Lingual 5-Way + 3-Seed + Holm-Bonferroni...")
    feta_report: Dict[str, Any] = {}
    try:
        fq_bench = load_fetaqa_benchmark(max_test_queries=args.fetaqa_max_queries, seed=42)
        fq_dids = [d[0] for d in fq_bench.docs]
        fq_raw_map = {d[0]: d[2] for d in fq_bench.docs}
        _, _, fq_sidx, fq_qp, fq_parsed = build_sparse_structures(fq_bench.docs, min_df=1)
        fq_pbm25f = StructuredValueBM25FRetriever(
            fq_sidx, fq_qp, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
            lam_phr=0.35, lam_row=0.0, lam_val=0.0,
            enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        )
        fq_parsed_map = {p.doc_id: p for p in fq_parsed}
        fq_int_map = {p.doc_id: i for i, p in enumerate(fq_parsed)}

        # Pre-specified deterministic Stage-1: Hybrid alpha=0.50 (ZERO test peeking!)
        fq_d_hit = _find_cached_file(search_dirs, [f"fetaqa_bge_d_{len(fq_dids)}.npy", f"*fetaqa*bge*d*{len(fq_dids)}*.npy"])
        fq_q_hit = _find_cached_file(search_dirs, [f"fetaqa_bge_q_{len(fq_bench.test_queries)}.npy", f"*fetaqa*bge*q*{len(fq_bench.test_queries)}*.npy"])
        if fq_d_hit and fq_q_hit:
            fq_d_emb = np.load(fq_d_hit).astype(np.float32)
            fq_q_emb = np.load(fq_q_hit).astype(np.float32)
        else:
            bge_enc = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=512, batch_size=args.bge_batch_size)
            fq_d_emb = bge_enc.encode([d[2] for d in fq_bench.docs], is_query=False, cache_path=cache_dir / f"fetaqa_bge_d_{len(fq_dids)}.npy")
            fq_q_emb = bge_enc.encode([q[1] for q in fq_bench.test_queries], is_query=True, cache_path=cache_dir / f"fetaqa_bge_q_{len(fq_bench.test_queries)}.npy")
            del bge_enc
            _cleanup_gpu()

        fq_vib = VectorIndexBenchmark(fq_d_emb, fq_dids)
        fq_sc, fq_ix, _, _ = fq_vib.search_flat_exact(fq_q_emb, top_k=100)
        fq_dn_map = fq_vib.to_ranked_lists([q[0] for q in fq_bench.test_queries], fq_sc, fq_ix)
        fq_s1: Dict[str, List[Tuple[str, float]]] = {}
        for q in fq_bench.test_queries:
            sp_r = [(r.doc_id, r.score) for r in fq_pbm25f.search(q[1], top_k=100, query_id=q[0])]
            fq_s1[q[0]] = convex_score_fusion(sp_r, fq_dn_map[q[0]], alpha=0.50, top_k=100)
        del fq_vib, fq_d_emb, fq_q_emb, fq_dn_map

        fq_long_qids = [
            q[0]
            for q in fq_bench.test_queries
            if any(
                len(bge_reranker.tokenizer(q[1], fq_raw_map.get(d, ""), truncation=False, add_special_tokens=True)["input_ids"]) > 512
                for d in fq_bench.test_qrels.get(q[0], {})
            )
        ]
        fq_row_sem_map, fq_sem_stats = precompute_candidate_row_semantics(
            row_sem_encoder, fq_bench.test_queries, fq_s1, fq_parsed_map, candidate_k=args.candidate_k
        )
        print(f"  [FeTaQA RowSem] {fq_sem_stats} | Long>512={len(fq_long_qids)}")

        feta_report = _evaluate_5way_benchmark(
            bench_name="FeTaQA (2K)",
            reranker=bge_reranker,
            stage1_rankings=fq_s1,
            queries=fq_bench.test_queries,
            qrels=fq_bench.test_qrels,
            raw_doc_map=fq_raw_map,
            parsed_doc_map=fq_parsed_map,
            doc_int_map=fq_int_map,
            struct_idx=fq_sidx,
            qp_struct=fq_qp,
            row_sem_map=fq_row_sem_map,
            sem_stats=fq_sem_stats,
            lex_sels=lex_sels,
            hyb_sels=hyb_sels,
            seeds=seeds,
            candidate_k=args.candidate_k,
            ada_max_chars=args.ada_max_chars,
            beta_s1=0.70,
            beta_source="prespecified_constant_no_dev_split",
            long_qids=fq_long_qids,
            run_oracle_pareto=False,
            bs_512=args.rerank_batch_size,
        )
        (args.out_dir / "hybrid_fetaqa_ckpt.json").write_text(json.dumps(feta_report, ensure_ascii=False, indent=2), encoding="utf-8")
        del fq_bench, fq_parsed, fq_parsed_map, fq_sidx, fq_row_sem_map, fq_s1
        gc.collect()
    except Exception as exc:
        print(f"  [FeTaQA WARN] Failed: {exc}")
        traceback.print_exc()
        feta_report = {"error": str(exc)}

    # ------------------------------------------------------------------
    # [4] Part 4: Full Official NQ-Tables (169,898 tables, 958q, 419 Long>512)
    # ------------------------------------------------------------------
    print("\n[4/5] Full Official NQ-Tables (169,898 tables, 958q) — Hybrid Semantic+Lexical vs Raw@2048...")
    nq_report: Dict[str, Any] = {}
    nq_long_queries: List[Tuple[str, str, str]] = []
    nq_long_qrels: Dict[str, Dict[str, int]] = {}
    nq_long_s1: Dict[str, List[Tuple[str, float]]] = {}
    nq_long_sem_map: Dict[Tuple[str, str], Dict[Tuple[int, int], float]] = {}
    nq_long_raw_map: Dict[str, str] = {}
    nq_long_parsed_map: Dict[str, Any] = {}
    nq_long_doc_int: Dict[str, int] = {}
    nq_cand_sidx = None
    nq_cand_qp = None
    nq_sem_ms = 0.0

    try:
        nq_bench = load_nqtables_benchmark(
            max_corpus_docs=args.nq_max_corpus,
            max_test_queries=args.nq_max_queries,
            seed=42,
        )
        nq_dids = [d[0] for d in nq_bench.docs]
        nq_raw_map = {d[0]: d[2] for d in nq_bench.docs}
        print(f"  [NQ-Tables] Loaded {len(nq_dids):,} docs, {len(nq_bench.test_queries)} test queries")

        # Pre-specified deterministic Symmetric Stage-1: Dense BGE-M3 (ZERO test peeking!)
        nq_d_hit = _find_cached_file(search_dirs, [f"nqtables_bge_d_{len(nq_dids)}.npy", f"*nqtables*bge*d*{len(nq_dids)}*.npy", f"*nqtables*bge*d*.npy"])
        nq_q_hit = _find_cached_file(search_dirs, [f"nqtables_bge_q_{len(nq_bench.test_queries)}.npy", f"*nqtables*bge*q*{len(nq_bench.test_queries)}*.npy", f"*nqtables*bge*q*.npy"])
        if nq_d_hit and nq_q_hit and np.load(nq_d_hit, mmap_mode="r").shape[0] == len(nq_dids):
            print(f"  [Cache HIT] Loaded NQ-Tables BGE-M3 embeddings from {nq_d_hit.parent}")
            nq_d_emb = np.load(nq_d_hit).astype(np.float32)
            nq_q_emb = np.load(nq_q_hit).astype(np.float32)
        else:
            print(f"  [Encode] Encoding {len(nq_dids):,} NQ-Tables docs with BAAI/bge-m3...")
            bge_enc = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=512, batch_size=max(args.bge_batch_size, 64))
            nq_d_emb = bge_enc.encode([d[2] for d in nq_bench.docs], is_query=False, cache_path=cache_dir / f"nqtables_bge_d_{len(nq_dids)}.npy")
            nq_q_emb = bge_enc.encode([q[1] for q in nq_bench.test_queries], is_query=True, cache_path=cache_dir / f"nqtables_bge_q_{len(nq_bench.test_queries)}.npy")
            del bge_enc
            _cleanup_gpu()

        nq_vib = VectorIndexBenchmark(nq_d_emb, nq_dids)
        nq_sc, nq_ix, _, _ = nq_vib.search_flat_exact(nq_q_emb, top_k=100)
        nq_s1 = nq_vib.to_ranked_lists([q[0] for q in nq_bench.test_queries], nq_sc, nq_ix)
        del nq_vib, nq_d_emb, nq_q_emb
        gc.collect()

        # Verify Stage-1 R@30 honestly
        s1_r30 = float(
            np.mean(
                [
                    1.0 if any(d in nq_bench.test_qrels[q[0]] for d, _ in nq_s1[q[0]][: args.candidate_k]) else 0.0
                    for q in nq_bench.test_queries
                ]
            )
        )
        print(f"  [NQ-Tables Symmetric Stage-1] Dense BGE-M3 R@{args.candidate_k} = {s1_r30:.4f} (pre-specified, ZERO peeking)")

        # Parse ONLY unique candidate docs (Top-K) to keep RAM < 3 GB on 169.9K corpus!
        cand_did_set = {d for q in nq_bench.test_queries for d, _ in nq_s1[q[0]][: args.candidate_k]}
        cand_docs_tuple = [d for d in nq_bench.docs if d[0] in cand_did_set]
        print(f"  [NQ-Tables] Parsing {len(cand_docs_tuple):,} unique candidate tables (out of {len(nq_dids):,})...")
        _, _, nq_cand_sidx, nq_cand_qp, nq_parsed = build_sparse_structures(cand_docs_tuple, min_df=1)
        nq_parsed_map = {p.doc_id: p for p in nq_parsed}
        nq_int_map = {p.doc_id: i for i, p in enumerate(nq_parsed)}

        nq_long_qids = [
            q[0]
            for q in nq_bench.test_queries
            if any(
                len(bge_reranker.tokenizer(q[1], nq_raw_map.get(d, ""), truncation=False, add_special_tokens=True)["input_ids"]) > 512
                for d in nq_bench.test_qrels.get(q[0], {})
            )
        ]
        nq_row_sem_map, nq_sem_stats = precompute_candidate_row_semantics(
            row_sem_encoder, nq_bench.test_queries, nq_s1, nq_parsed_map, candidate_k=args.candidate_k
        )
        nq_sem_ms = float(nq_sem_stats["sem_prep_ms_per_q"])
        print(f"  [NQ-Tables RowSem] {nq_sem_stats} | Long>512={len(nq_long_qids)}")

        nq_report = _evaluate_5way_benchmark(
            bench_name="NQ-Tables (169.9K)",
            reranker=bge_reranker,
            stage1_rankings=nq_s1,
            queries=nq_bench.test_queries,
            qrels=nq_bench.test_qrels,
            raw_doc_map=nq_raw_map,
            parsed_doc_map=nq_parsed_map,
            doc_int_map=nq_int_map,
            struct_idx=nq_cand_sidx,
            qp_struct=nq_cand_qp,
            row_sem_map=nq_row_sem_map,
            sem_stats=nq_sem_stats,
            lex_sels=lex_sels,
            hyb_sels=hyb_sels,
            seeds=seeds,
            candidate_k=args.candidate_k,
            ada_max_chars=args.ada_max_chars,
            beta_s1=0.70,
            beta_source="prespecified_constant_no_dev_split",
            long_qids=nq_long_qids,
            run_oracle_pareto=True,
            bs_512=args.rerank_batch_size,
            bs_1024=max(8, args.rerank_batch_size // 2),
            bs_2048=max(4, args.rerank_batch_size // 4),
        )
        nq_report["stage1_dense_r_at_k"] = round(s1_r30, 4)
        (args.out_dir / "hybrid_nqtables_ckpt.json").write_text(json.dumps(nq_report, ensure_ascii=False, indent=2), encoding="utf-8")

        # Keep NQ Long>512 subset for Qwen3
        nq_lset = set(nq_long_qids)
        nq_long_queries = [q for q in nq_bench.test_queries if q[0] in nq_lset]
        nq_long_qrels = {q[0]: nq_bench.test_qrels[q[0]] for q in nq_long_queries}
        nq_long_s1 = {q[0]: nq_s1[q[0]] for q in nq_long_queries}
        nq_long_sem_map = {k: v for k, v in nq_row_sem_map.items() if k[0] in nq_lset}
        nq_long_raw_map = {d: nq_raw_map[d] for q in nq_long_queries for d, _ in nq_long_s1[q[0]][: args.candidate_k] if d in nq_raw_map}
        nq_long_parsed_map = {d: nq_parsed_map[d] for d in nq_long_raw_map if d in nq_parsed_map}
        nq_long_doc_int = {d: nq_int_map[d] for d in nq_long_raw_map if d in nq_int_map}
        del nq_bench, nq_raw_map, nq_parsed, nq_parsed_map, nq_row_sem_map, nq_s1
        gc.collect()
    except Exception as exc:
        print(f"  [NQ-Tables WARN] Failed: {exc}")
        traceback.print_exc()
        nq_report = {"error": str(exc)}

    # Free BGE reranker + row semantic encoder before loading Qwen3-0.6B
    del bge_reranker, row_sem_encoder
    _cleanup_gpu()

    # ------------------------------------------------------------------
    # [5] Part 5: Cross-Backbone Qwen3-Reranker-0.6B (FIXED Symmetric Timer!)
    # ------------------------------------------------------------------
    qwen3_report: Dict[str, Any] = {"skipped": bool(args.skip_qwen3)}
    if not args.skip_qwen3:
        print("\n[5/5] Qwen3-Reranker-0.6B Cross-Backbone Long>512 Check (Fixed Symmetric Timer)...")
        try:
            qwen_rr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=16)
            primary_seed = seeds[0]
            qwen3_report = {
                "timer_fixed_symmetric": True,
                "gntrvn_long": _run_qwen3_long_comparison(
                    "GN-TRVN",
                    qwen_rr,
                    gn_long_s1,
                    gn_long_queries,
                    gn_long_qrels,
                    gn_long_raw_map,
                    gn_long_parsed_map,
                    gn_long_doc_int,
                    struct_idx,
                    qp_struct,
                    gn_long_sem_map,
                    float(gn_sem_stats["sem_prep_ms_per_q"]),
                    lex_sels[primary_seed],
                    hyb_sels[primary_seed],
                    args.candidate_k,
                    args.ada_max_chars,
                    beta_gn,
                ),
                "nqtables_long": (
                    _run_qwen3_long_comparison(
                        "NQ-Tables",
                        qwen_rr,
                        nq_long_s1,
                        nq_long_queries,
                        nq_long_qrels,
                        nq_long_raw_map,
                        nq_long_parsed_map,
                        nq_long_doc_int,
                        nq_cand_sidx,
                        nq_cand_qp,
                        nq_long_sem_map,
                        nq_sem_ms,
                        lex_sels[primary_seed],
                        hyb_sels[primary_seed],
                        args.candidate_k,
                        args.ada_max_chars,
                        0.70,
                    )
                    if nq_long_queries
                    else {"skipped": True}
                ),
            }
            (args.out_dir / "hybrid_qwen3_ckpt.json").write_text(
                json.dumps(qwen3_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            del qwen_rr
            _cleanup_gpu()
        except Exception as exc:
            print(f"  [Qwen3 WARN] Failed: {exc}")
            traceback.print_exc()
            qwen3_report = {"error": str(exc)}

    # ------------------------------------------------------------------
    # Save Master Report & Zip Results Bundle
    # ------------------------------------------------------------------
    total_min = round((time.perf_counter() - t_global) / 60.0, 2)
    full_report = {
        "suite": "CoG-TabIR Hybrid — Hybrid Semantic+Lexical + Multi-Seed + Holm-Bonferroni",
        "elapsed_minutes": total_min,
        "config": {
            "seeds": seeds,
            "distill_tables": args.distill_tables,
            "max_rows_per_table": args.max_rows_per_table,
            "candidate_k": args.candidate_k,
            "ada_max_chars": args.ada_max_chars,
            "row_encoder": args.row_encoder,
            "zero_test_peeking": True,
            "qwen3_timer_fixed_symmetric": True,
        },
        "part1_distillation": distill_report,
        "part2_gntrvn": gn_report,
        "part3_fetaqa": feta_report,
        "part4_nqtables": nq_report,
        "part5_qwen3_long": qwen3_report,
    }
    report_path = args.out_dir / "hybrid_multiseed_report.json"
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = args.out_dir / "kaggle_hybrid_results_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(args.out_dir.glob("*.json")):
            zf.write(fn, arcname=fn.name)
    print("\n" + "=" * 88)
    print(f"ALL DONE in {total_min:.2f} min! Master report: {report_path}")
    print(f"Downloadable bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 88)


if __name__ == "__main__":
    main()
