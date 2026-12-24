"""CoG-TabIR — Pareto Context-Length (512/1024/2048) & NQ-Tables Symmetry Suite.

Directly resolves the #1 Reviewer #2 critique for Top-Tier Q1 (IPM/KBS) & Rank-A (SIGIR/ACL/CIKM):
  "Both bge-reranker-v2-m3 and Qwen3-Reranker-0.6B support up to 8,192 tokens. How does
   Learned-AdaRow-MD @ 512 compare against feeding the UNTRUNCATED full Markdown table at
   max_length=1024 and max_length=2048 in Accuracy vs GPU Latency (Pareto Frontier)?"

Three surgical experiments (~18-28 min total on Kaggle T4 x2 when Run #4/#5 caches attached):
  Part 1 — GN-TRVN Long > 512 Tables (n=211, 100% Untruncated Oracle at max_length=2048):
      * Evaluates BOTH Encoder (`BAAI/bge-reranker-v2-m3`) AND Causal-LLM (`Qwen/Qwen3-Reranker-0.6B`)
        at {Raw@512, Raw@1024, Raw@2048, Learned-AdaRow@512 (750c), Learned-AdaRow@512 (1500c)}
        (both standalone and +S1 residual fusion) with CUDA-synchronized ms/query latency,
        exact mean/p95 tokens, speedup vs Raw@2048, and paired significance vs Raw@512/@1024/@2048.
  Part 2 — NQ-Tables (ALL 169,898 tables, 958 test queries, 419 Long > 512):
      * Symmetric Dense Stage-1 (`Dense: bge-m3 (512)`, R@30=92.38%, matching Qwen3's Dense Stage-1!)
        evaluating all 958 queries (`Raw@512`, `Heuristic@512`, `Learned@512`, standalone & +S1),
      * Plus full Pareto Frontier on NQ-Tables Long > 512 (n=419) across
        {Raw@512, Raw@1024, Raw@2048, Learned-AdaRow@512 (750c), Learned-AdaRow@512 (1500c)}.
  Part 3 — Automatic Qualitative Error & Win/Loss Case Analysis:
      * Extracts Top-10 real Wins and Top-10 real Losses of Learned-AdaRow@512 vs Raw@512 and
        Raw@2048 on both GN-TRVN and NQ-Tables for the paper's Error Analysis section.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from run_main_gpu_experiments import (  # noqa: E402
    run_stage2_rerank,
)
from vn_table_ir.data_loader import DEFAULT_GNTRVN_DIR, load_gntrvn_benchmark  # noqa: E402
from vn_table_ir.dense_indexer import (  # noqa: E402
    CrossEncoderReranker,
    DenseBiEncoder,
    Qwen3BiEncoder,
    Qwen3Reranker,
    VectorIndexBenchmark,
)
from vn_table_ir.hybrid_fusion import (  # noqa: E402
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
)
from vn_table_ir.learned_row_selector import LearnedRowSelector  # noqa: E402
from vn_table_ir.models import StructuredValueBM25FRetriever  # noqa: E402
from vn_table_ir.open_vitabqa_loader import load_nqtables_benchmark  # noqa: E402


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _find_cached_file(cache_dir: Path, patterns: Sequence[str]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(cache_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def _run_pareto_curve(
    reranker,
    backbone_name: str,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, Any],
    doc_int_map: Dict[str, int],
    struct_idx,
    qp_struct,
    row_selector: LearnedRowSelector,
    candidate_k: int,
    beta_s1: float,
    bs_512: int,
    bs_1024: int,
    bs_2048: int,
    is_causal: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, List[Tuple[str, float]]]], Dict[str, Dict[str, Dict[str, float]]]]:
    """Run hardware-synchronized Pareto points: Raw@{512,1024,2048} vs Learned-AdaRow@512 ({750,1500}c)."""
    # 1-batch warmup so CUDA kernels & cuBLAS handles are initialized before timing
    if queries:
        q0 = queries[0]
        c0 = stage1_rankings.get(q0[0], [])[:2]
        if c0:
            reranker.max_length = 512
            reranker.batch_size = min(bs_512, 4)
            reranker.score_pairs([(q0[1], raw_doc_map.get(d, "")[:300]) for d, _ in c0])
            _cuda_sync()

    configs = [
        ("Raw Full MD @ 512", "raw", 512, 1500, bs_512),
        ("Raw Full MD @ 1024", "raw", 1024, 3500, bs_1024),
        ("Raw Full MD @ 2048", "raw", 2048, 8000, bs_2048),
        ("Learned-AdaRow @ 512 (750c)", "learned_adarow", 512, 750, bs_512),
        ("Learned-AdaRow @ 512 (1500c)", "learned_adarow", 512, 1500, bs_512),
    ]

    rows: List[Dict[str, Any]] = []
    rankings_out: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    pq_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    qids = [q[0] for q in queries]

    for label, mode, ml, mc, bs in configs:
        reranker.max_length = ml
        reranker.batch_size = bs
        _cuda_sync()
        t0 = time.perf_counter()
        rk, eff = run_stage2_rerank(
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
            max_chars=mc,
            row_selector=row_selector,
        )
        _cuda_sync()
        wall_ms_per_q = round((time.perf_counter() - t0) * 1000.0 / max(len(queries), 1), 2)

        rk_s1 = {
            q: fuse_stage1_stage2_candidates(stage1_rankings[q], rk[q], candidate_k, beta_s1)
            for q in qids
        }
        summ, pq, _ = eval_ranked_lists(label, rk, queries, qrels, tau=0.95)
        summ_s1, pq_s1, _ = eval_ranked_lists(f"{label} + S1", rk_s1, queries, qrels, tau=0.95)

        rankings_out[label] = rk
        rankings_out[f"{label} + S1"] = rk_s1
        pq_out[label] = pq
        pq_out[f"{label} + S1"] = pq_s1

        row = {
            "backbone": backbone_name,
            "variant": label,
            "mode": mode,
            "max_length": ml,
            "max_chars": mc,
            "mean_tokens": eff["mean_tokens"],
            "prep_ms_per_q": eff["prep_ms_per_query"],
            "gpu_ms_per_q": eff["gpu_ms_per_query"],
            "wall_ms_per_q": wall_ms_per_q,
            "MAP": summ["MAP"],
            "P@1": summ["P@1"],
            "R@5": summ["R@5"],
            "R@10": summ["R@10"],
            "NDCG@10": summ["NDCG@10"],
            "MAP_plus_S1": summ_s1["MAP"],
            "P@1_plus_S1": summ_s1["P@1"],
            "NDCG@10_plus_S1": summ_s1["NDCG@10"],
            "beta_s1": beta_s1,
        }
        rows.append(row)
        print(
            f"  [{backbone_name:11s}] {label:30s} | tok={row['mean_tokens']:6.1f} | gpu={row['gpu_ms_per_q']:7.1f}ms "
            f"| MAP={row['MAP']:.4f} (+S1:{row['MAP_plus_S1']:.4f}) | P@1={row['P@1']:.4f}"
        )

    # Annotate exact speedup vs Raw Full MD @ 2048
    ref_2048 = next((r for r in rows if r["variant"] == "Raw Full MD @ 2048"), None)
    if ref_2048 and ref_2048["wall_ms_per_q"] > 0:
        for r in rows:
            r["speedup_vs_raw2048"] = round(ref_2048["wall_ms_per_q"] / max(r["wall_ms_per_q"], 1e-6), 2)
            r["gpu_speedup_vs_raw2048"] = round(ref_2048["gpu_ms_per_q"] / max(r["gpu_ms_per_q"], 1e-6), 2)

    sigs: List[Dict[str, Any]] = []
    for prop, base in [
        ("Learned-AdaRow @ 512 (1500c)", "Raw Full MD @ 512"),
        ("Learned-AdaRow @ 512 (1500c)", "Raw Full MD @ 1024"),
        ("Learned-AdaRow @ 512 (1500c)", "Raw Full MD @ 2048"),
        ("Learned-AdaRow @ 512 (750c)", "Raw Full MD @ 512"),
        ("Learned-AdaRow @ 512 (750c)", "Raw Full MD @ 2048"),
        ("Learned-AdaRow @ 512 (1500c) + S1", "Raw Full MD @ 512 + S1"),
        ("Learned-AdaRow @ 512 (1500c) + S1", "Raw Full MD @ 1024 + S1"),
        ("Learned-AdaRow @ 512 (1500c) + S1", "Raw Full MD @ 2048 + S1"),
    ]:
        if prop in pq_out and base in pq_out:
            sigs.append(sig_test_pair(prop, pq_out[prop], base, pq_out[base], subset_label=f"{backbone_name}_LONG>512"))

    return rows, sigs, rankings_out, pq_out


def _extract_qualitative_cases(
    benchmark_name: str,
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    raw_doc_map: Dict[str, str],
    gold_tok_lens: Dict[str, int],
    rk_learned: Dict[str, List[Tuple[str, float]]],
    rk_raw512: Dict[str, List[Tuple[str, float]]],
    rk_raw2048: Dict[str, List[Tuple[str, float]]],
    top_n: int = 10,
) -> Dict[str, Any]:
    """Extract real Top-N wins & losses of Learned-AdaRow@512 vs Raw@512 and Raw@2048."""
    def _rank_of(rlist: Sequence[Tuple[str, float]], golds: Set[str]) -> int:
        for i, (did, _) in enumerate(rlist, start=1):
            if did in golds:
                return i
        return 999

    records = []
    for qid, qtxt, _ in queries:
        golds = set(qrels.get(qid, {}).keys())
        if not golds:
            continue
        gd = next(iter(golds))
        r_lrn = _rank_of(rk_learned.get(qid, []), golds)
        r_512 = _rank_of(rk_raw512.get(qid, []), golds)
        r_2048 = _rank_of(rk_raw2048.get(qid, []), golds)
        ap_lrn = (1.0 / r_lrn) if r_lrn < 999 else 0.0
        ap_512 = (1.0 / r_512) if r_512 < 999 else 0.0
        ap_2048 = (1.0 / r_2048) if r_2048 < 999 else 0.0
        raw_txt = raw_doc_map.get(gd, "")
        records.append(
            {
                "qid": qid,
                "query": qtxt,
                "gold_doc_id": gd,
                "gold_xlmr_tokens": int(gold_tok_lens.get(qid, 0)),
                "gold_chars": len(raw_txt),
                "gold_num_lines": raw_txt.count("\n") + 1,
                "rank_raw512": r_512,
                "rank_raw2048": r_2048,
                "rank_learned512": r_lrn,
                "delta_ap_vs_raw512": round(ap_lrn - ap_512, 4),
                "delta_ap_vs_raw2048": round(ap_lrn - ap_2048, 4),
                "gold_preview": raw_txt[:260].replace("\n", " "),
            }
        )

    wins_vs_512 = sorted([r for r in records if r["delta_ap_vs_raw512"] > 0], key=lambda x: -x["delta_ap_vs_raw512"])[:top_n]
    losses_vs_512 = sorted([r for r in records if r["delta_ap_vs_raw512"] < 0], key=lambda x: x["delta_ap_vs_raw512"])[:top_n]
    wins_vs_2048 = sorted([r for r in records if r["delta_ap_vs_raw2048"] > 0], key=lambda x: -x["delta_ap_vs_raw2048"])[:top_n]
    losses_vs_2048 = sorted([r for r in records if r["delta_ap_vs_raw2048"] < 0], key=lambda x: x["delta_ap_vs_raw2048"])[:top_n]

    return {
        "benchmark": benchmark_name,
        "total_long_queries": len(records),
        "wins_vs_raw512_count": sum(1 for r in records if r["delta_ap_vs_raw512"] > 0),
        "losses_vs_raw512_count": sum(1 for r in records if r["delta_ap_vs_raw512"] < 0),
        "wins_vs_raw2048_count": sum(1 for r in records if r["delta_ap_vs_raw2048"] > 0),
        "losses_vs_raw2048_count": sum(1 for r in records if r["delta_ap_vs_raw2048"] < 0),
        "top_wins_vs_raw512": wins_vs_512,
        "top_losses_vs_raw512": losses_vs_512,
        "top_wins_vs_raw2048": wins_vs_2048,
        "top_losses_vs_raw2048": losses_vs_2048,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CoG-TabIR — Pareto 512/1024/2048 & NQ-Tables Symmetry Suite")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GNTRVN_DIR)
    parser.add_argument("--selector-path", type=Path, default=PROJECT_ROOT / "results" / "gpu_main" / "learned_row_selector.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "gpu_pareto")
    parser.add_argument("--dev-queries", type=int, default=300)
    parser.add_argument("--test-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--bge-batch-512", type=int, default=32)
    parser.add_argument("--bge-batch-1024", type=int, default=16)
    parser.add_argument("--bge-batch-2048", type=int, default=8)
    parser.add_argument("--qwen3-batch-512", type=int, default=16)
    parser.add_argument("--qwen3-batch-1024", type=int, default=8)
    parser.add_argument("--qwen3-batch-2048", type=int, default=4)
    parser.add_argument("--skip-qwen3-pareto", action="store_true")
    parser.add_argument("--skip-nqtables", action="store_true")
    parser.add_argument("--nq-max-corpus", type=int, default=0)
    parser.add_argument("--nq-max-queries", type=int, default=0)
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("CoG-TabIR — Pareto Context-Length (512/1024/2048) & NQ-Tables Symmetry Verification")
    print("=" * 94)

    if not args.selector_path.exists():
        raise FileNotFoundError(f"Missing pre-distilled LearnedRowSelector at {args.selector_path}")
    row_selector = LearnedRowSelector.load(args.selector_path)
    print(f"[Loaded] LearnedRowSelector ({args.selector_path.name}, 396 params)")

    # =========================================================================
    # PART 1: GN-TRVN Long > 512 Pareto Frontier (BGE + Qwen3, 512 / 1024 / 2048)
    # =========================================================================
    gn_ckpt = out_dir / "pareto_gntrvn_ckpt.json"
    if gn_ckpt.exists():
        print(f"\n[Part 1/2 — Cache HIT] Loaded GN-TRVN Pareto checkpoint from {gn_ckpt.name}")
        gn_pareto = json.loads(gn_ckpt.read_text(encoding="utf-8"))
    else:
        print("\n[Part 1/2] GN-TRVN Long > 512 Pareto Frontier (Raw@512/1024/2048 vs Learned-AdaRow@512)...")
        ensure_gntrvn_files(args.data_dir)
        bench = load_gntrvn_benchmark(
            raw_dir=args.data_dir,
            n_dev_queries=args.dev_queries,
            n_test_queries=args.test_queries,
            seed=args.seed,
        )
        doc_ids = [d[0] for d in bench.docs]
        raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
        raw_texts = [raw_doc_map[did] for did in doc_ids]
        test_qids = [q[0] for q in bench.test_queries]
        test_qtexts = [q[1] for q in bench.test_queries]

        # Sparse P-BM25F (exact match to previous)
        _, _, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=2)
        doc_int_map = {d.doc_id: i for i, d in enumerate(parsed_docs)}
        parsed_doc_map = {d.doc_id: d for d in parsed_docs}

        sp_file = _find_cached_file(cache_dir, [f"sp_pbm25f_q3_{len(doc_ids)}_*.pkl", f"sp_pbm25f_pareto_{len(doc_ids)}.pkl"])
        if sp_file is not None:
            loaded_sp = pickle.loads(sp_file.read_bytes())
            p_test = loaded_sp[1] if isinstance(loaded_sp, tuple) and len(loaded_sp) >= 2 else loaded_sp
            print(f"  [Cache HIT] Loaded P-BM25F test rankings from {sp_file.name}")
        else:
            p_bm25f = StructuredValueBM25FRetriever(
                struct_idx, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
                lam_phr=0.35, lam_row=0.0, lam_val=0.0,
                enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
            )
            p_test = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
            (cache_dir / f"sp_pbm25f_pareto_{len(doc_ids)}.pkl").write_bytes(pickle.dumps(p_test))

        # Exact XLM-R token length check on gold docs (exact 211 Long >512 queries!)
        from transformers import AutoTokenizer

        xlmr_tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
        gold_tok_lens: Dict[str, int] = {}
        for qid, qtxt, _ in bench.test_queries:
            gd = next(iter(bench.test_qrels[qid].keys()))
            gold_tok_lens[qid] = len(xlmr_tok(qtxt, raw_doc_map[gd], truncation=False, add_special_tokens=True)["input_ids"])
        del xlmr_tok

        long_qids = [q for q in test_qids if gold_tok_lens.get(q, 0) > 512]
        long_q_set = set(long_qids)
        long_queries = [q for q in bench.test_queries if q[0] in long_q_set]
        long_qrels = {q: bench.test_qrels[q] for q in long_qids}
        gt_lens_long = [gold_tok_lens[q] for q in long_qids]
        pct_gt_1024 = round(100.0 * sum(1 for x in gt_lens_long if x > 1024) / max(len(gt_lens_long), 1), 2)
        pct_gt_2048 = round(100.0 * sum(1 for x in gt_lens_long if x > 2048) / max(len(gt_lens_long), 1), 2)
        print(
            f"  [GN-TRVN Long>512] n={len(long_queries)} | mean={np.mean(gt_lens_long):.1f} tok "
            f"| p95={np.percentile(gt_lens_long, 95):.0f} | max={max(gt_lens_long)} | >1024: {pct_gt_1024}% | >2048: {pct_gt_2048}%"
        )

        # Stage-1 BGE-M3 Hybrid (exact alpha=0.20 from baseline Dev calibration)
        bge_d_cache = _find_cached_file(cache_dir, [f"bge_m3_docs_ml1024_{len(doc_ids)}.npy", f"*bge*docs*1024*{len(doc_ids)}*.npy"])
        bge_q_cache = _find_cached_file(cache_dir, [f"bge_m3_qtest_ml1024_{len(test_qids)}.npy", f"*bge*qtest*1024*{len(test_qids)}*.npy"])
        if bge_d_cache and bge_q_cache:
            print(f"  [Cache HIT] Loaded bge-m3 embeddings from {bge_d_cache.name}")
            bge_d = np.load(bge_d_cache)
            bge_qt = np.load(bge_q_cache)
        else:
            bge_enc = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=1024, batch_size=32)
            bge_d = bge_enc.encode(raw_texts, is_query=False, cache_path=cache_dir / f"bge_m3_docs_ml1024_{len(doc_ids)}.npy")
            bge_qt = bge_enc.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"bge_m3_qtest_ml1024_{len(test_qids)}.npy")
            del bge_enc
            _cleanup_gpu()
        vidx = VectorIndexBenchmark(bge_d, doc_ids)
        sc, ix, _, _ = vidx.search_flat_exact(bge_qt, top_k=100)
        dn_bge = vidx.to_ranked_lists(test_qids, sc, ix)
        s1_bge_long = {q: convex_score_fusion(p_test[q], dn_bge[q], alpha=0.20, top_k=100) for q in long_qids}
        del bge_d, bge_qt, vidx, dn_bge
        gc.collect()

        # 1A. Pareto Curve on BGE-Reranker-v2-m3 (Encoder)
        print("\n  [1A] Running Pareto Curve for BGE-Reranker-v2-m3 (512 / 1024 / 2048)...")
        bge_rr = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=args.bge_batch_512)
        bge_rows, bge_sigs, bge_rks, _ = _run_pareto_curve(
            reranker=bge_rr,
            backbone_name="BGE-v2-m3",
            stage1_rankings=s1_bge_long,
            queries=long_queries,
            qrels=long_qrels,
            raw_doc_map=raw_doc_map,
            parsed_doc_map=parsed_doc_map,
            doc_int_map=doc_int_map,
            struct_idx=struct_idx,
            qp_struct=qp_struct,
            row_selector=row_selector,
            candidate_k=args.candidate_k,
            beta_s1=0.70,
            bs_512=args.bge_batch_512,
            bs_1024=args.bge_batch_1024,
            bs_2048=args.bge_batch_2048,
        )
        gn_cases_bge = _extract_qualitative_cases(
            "GN-TRVN Long>512 (BGE-v2-m3)",
            long_queries,
            long_qrels,
            raw_doc_map,
            gold_tok_lens,
            bge_rks["Learned-AdaRow @ 512 (1500c)"],
            bge_rks["Raw Full MD @ 512"],
            bge_rks["Raw Full MD @ 2048"],
            top_n=10,
        )
        del bge_rr
        _cleanup_gpu()

        # 1B. Pareto Curve on Qwen3-Reranker-0.6B (Causal-LLM)
        q3_rows: List[Dict[str, Any]] = []
        q3_sigs: List[Dict[str, Any]] = []
        gn_cases_q3 = None
        if not args.skip_qwen3_pareto:
            q3_d_cache = _find_cached_file(cache_dir, [f"qwen3_06b_docs_ml1024_{len(doc_ids)}.npy", f"*qwen3*docs*1024*{len(doc_ids)}*.npy"])
            q3_q_cache = _find_cached_file(cache_dir, [f"qwen3_06b_qtest_ml1024_{len(test_qids)}.npy", f"*qwen3*qtest*1024*{len(test_qids)}*.npy"])
            if q3_d_cache and q3_q_cache:
                print(f"\n  [Cache HIT] Loaded Qwen3-Emb embeddings from {q3_d_cache.name}")
                q3_d = np.load(q3_d_cache)
                q3_qt = np.load(q3_q_cache)
                vidx_q3 = VectorIndexBenchmark(q3_d, doc_ids)
                sc_q, ix_q, _, _ = vidx_q3.search_flat_exact(q3_qt, top_k=100)
                dn_q3 = vidx_q3.to_ranked_lists(test_qids, sc_q, ix_q)
                s1_q3_long = {q: convex_score_fusion(p_test[q], dn_q3[q], alpha=0.20, top_k=100) for q in long_qids}
                del q3_d, q3_qt, vidx_q3, dn_q3
                gc.collect()
            else:
                # Fallback to exact same S1 pool as BGE (even cleaner apples-to-apples reranker comparison!)
                print("\n  [Info] Using shared S1-BGE pool for Qwen3 Pareto (no Qwen3-Emb .npy attached -> saves 40 min!)")
                s1_q3_long = s1_bge_long

            print("  [1B] Running Pareto Curve for Qwen3-Reranker-0.6B (512 / 1024 / 2048)...")
            qrr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=args.qwen3_batch_512)
            q3_rows, q3_sigs, q3_rks, _ = _run_pareto_curve(
                reranker=qrr,
                backbone_name="Qwen3-0.6B",
                stage1_rankings=s1_q3_long,
                queries=long_queries,
                qrels=long_qrels,
                raw_doc_map=raw_doc_map,
                parsed_doc_map=parsed_doc_map,
                doc_int_map=doc_int_map,
                struct_idx=struct_idx,
                qp_struct=qp_struct,
                row_selector=row_selector,
                candidate_k=args.candidate_k,
                beta_s1=0.80,
                bs_512=args.qwen3_batch_512,
                bs_1024=args.qwen3_batch_1024,
                bs_2048=args.qwen3_batch_2048,
                is_causal=True,
            )
            gn_cases_q3 = _extract_qualitative_cases(
                "GN-TRVN Long>512 (Qwen3-0.6B)",
                long_queries,
                long_qrels,
                raw_doc_map,
                gold_tok_lens,
                q3_rks["Learned-AdaRow @ 512 (1500c)"],
                q3_rks["Raw Full MD @ 512"],
                q3_rks["Raw Full MD @ 2048"],
                top_n=10,
            )
            del qrr
            _cleanup_gpu()

        gn_pareto = {
            "benchmark": "GN-TRVN Long > 512",
            "n_long_queries": len(long_queries),
            "gold_token_stats": {
                "mean": round(float(np.mean(gt_lens_long)), 1),
                "p95": round(float(np.percentile(gt_lens_long, 95)), 1),
                "max": int(max(gt_lens_long)),
                "pct_gt_1024": pct_gt_1024,
                "pct_gt_2048": pct_gt_2048,
            },
            "bge_pareto": bge_rows,
            "qwen3_pareto": q3_rows,
            "significance_tests": bge_sigs + q3_sigs,
            "error_analysis_bge": gn_cases_bge,
            "error_analysis_qwen3": gn_cases_q3,
        }
        gn_ckpt.write_text(json.dumps(gn_pareto, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Saved] {gn_ckpt.name}")

        del bench, struct_idx, qp_struct, parsed_docs, parsed_doc_map, doc_int_map, raw_doc_map, raw_texts, p_test
        gc.collect()

    # =========================================================================
    # PART 2: NQ-Tables (169,898) Symmetric Dense Stage-1 + Long>512 Pareto (512/1024/2048)
    # =========================================================================
    nq_pareto = None
    nq_ckpt = out_dir / "pareto_nqtables_ckpt.json"
    if not args.skip_nqtables:
        if nq_ckpt.exists():
            print(f"\n[Part 2/2 — Cache HIT] Loaded NQ-Tables Pareto checkpoint from {nq_ckpt.name}")
            nq_pareto = json.loads(nq_ckpt.read_text(encoding="utf-8"))
        else:
            print("\n[Part 2/2] NQ-Tables (169,898) Symmetric Dense Stage-1 + Long > 512 Pareto (512/1024/2048)...")
            nq_bench = load_nqtables_benchmark(
                max_corpus_docs=args.nq_max_corpus,
                max_test_queries=args.nq_max_queries,
                seed=args.seed,
            )
            doc_ids = [d[0] for d in nq_bench.docs]
            doc_tuple_map = {d[0]: d for d in nq_bench.docs}
            raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in nq_bench.docs}
            raw_texts = [raw_doc_map[did] for did in doc_ids]
            qids = [q[0] for q in nq_bench.test_queries]
            qtexts = [q[1] for q in nq_bench.test_queries]

            # Symmetric Dense Stage-1 (`Dense: bge-m3 (512)`, exact R@30=92.38%!)
            nq_d_cache = _find_cached_file(cache_dir, [f"nqtables_bge_d_{len(doc_ids)}_ml512.npy", f"*nqtables*bge*d*{len(doc_ids)}*.npy"])
            nq_q_cache = _find_cached_file(cache_dir, [f"nqtables_bge_q_{len(qids)}_ml512.npy", f"*nqtables*bge*q*{len(qids)}*.npy"])
            if nq_d_cache and nq_q_cache:
                print(f"  [Cache HIT] Loaded NQ-Tables bge-m3 embeddings from {nq_d_cache.name}")
                d_emb = np.load(nq_d_cache)
                q_emb = np.load(nq_q_cache)
            else:
                bge_enc = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=512, batch_size=32)
                d_emb = bge_enc.encode(raw_texts, is_query=False, cache_path=cache_dir / f"nqtables_bge_d_{len(doc_ids)}_ml512.npy")
                q_emb = bge_enc.encode(qtexts, is_query=True, cache_path=cache_dir / f"nqtables_bge_q_{len(qids)}_ml512.npy")
                del bge_enc
                _cleanup_gpu()

            vidx = VectorIndexBenchmark(d_emb, doc_ids)
            sc, ix, _, _ = vidx.search_flat_exact(q_emb, top_k=100)
            dn_bge = vidx.to_ranked_lists(qids, sc, ix)
            del d_emb, q_emb, vidx, raw_texts
            gc.collect()

            # Candidate-only coordinate parsing (~10K unique candidate tables -> <2 GB RAM!)
            cand_set: Set[str] = set()
            for qid in qids:
                for did, _ in dn_bge.get(qid, [])[: args.candidate_k]:
                    cand_set.add(did)
                for did in nq_bench.test_qrels.get(qid, {}):
                    cand_set.add(did)
            cand_docs = [doc_tuple_map[d] for d in sorted(cand_set) if d in doc_tuple_map]
            print(f"  [Low-RAM NQ] Parsing {len(cand_docs):,}/{len(doc_ids):,} unique Stage-1 candidate tables...")
            _, _, struct_idx, qp_struct, cand_parsed = build_sparse_structures(cand_docs, min_df=1)
            doc_int_map = {d.doc_id: i for i, d in enumerate(cand_parsed)}
            parsed_doc_map = {d.doc_id: d for d in cand_parsed}
            raw_cand_map = {d: raw_doc_map[d] for d in parsed_doc_map if d in raw_doc_map}
            del cand_docs, cand_parsed, doc_tuple_map, raw_doc_map, nq_bench.docs
            gc.collect()

            bge_rr = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=args.bge_batch_512)
            gold_tok_lens: Dict[str, int] = {}
            for qid, qtxt, _ in nq_bench.test_queries:
                gd = next(iter(nq_bench.test_qrels[qid].keys()))
                gold_tok_lens[qid] = len(bge_rr.tokenizer(qtxt, raw_cand_map[gd], truncation=False, add_special_tokens=True)["input_ids"])
            long_qids = [q for q in qids if gold_tok_lens.get(q, 0) > 512]
            long_q_set = set(long_qids)
            gt_lens_long = [gold_tok_lens[q] for q in long_qids]
            pct_gt_1024 = round(100.0 * sum(1 for x in gt_lens_long if x > 1024) / max(len(gt_lens_long), 1), 2)
            pct_gt_2048 = round(100.0 * sum(1 for x in gt_lens_long if x > 2048) / max(len(gt_lens_long), 1), 2)
            print(
                f"  [NQ-Tables Long>512] n={len(long_qids)}/{len(qids)} | mean={np.mean(gt_lens_long):.1f} tok "
                f"| p95={np.percentile(gt_lens_long, 95):.0f} | max={max(gt_lens_long)} | >1024: {pct_gt_1024}% | >2048: {pct_gt_2048}%"
            )

            # 2A. Full 958-query Symmetric Dense Stage-1 evaluation (Raw@512 vs Heuristic@512 vs Learned@512)
            print("\n  [2A] Evaluating ALL 958 NQ-Tables queries on Symmetric Dense bge-m3 Stage-1...")
            sym_rows: List[Dict[str, Any]] = []
            sym_pq: Dict[str, Dict[str, Dict[str, float]]] = {}
            s_dn, pq_dn, _ = eval_ranked_lists("Dense: bge-m3 (512) [Symmetric S1]", dn_bge, nq_bench.test_queries, nq_bench.test_qrels, tau=0.95)
            s_dn["Long512_MAP"] = round(float(np.mean([pq_dn[q]["MAP"] for q in long_qids if q in pq_dn])), 4)
            sym_rows.append(s_dn)
            sym_pq[s_dn["Model"]] = pq_dn
            print(f"    {s_dn['Model']:48s} | MAP={s_dn['MAP']:.4f} | Long>512={s_dn['Long512_MAP']:.4f} | R@30={s_dn['R@30']:.4f}")

            for mode, lbl in [
                ("raw", "SymS1 + BGE-Reranker-ZS (Raw Full MD @ 512)"),
                ("heur_adarow", "SymS1 + BGE-Reranker-ZS (Heuristic AdaRow @ 512)"),
                ("learned_adarow", "SymS1 + BGE-Reranker-ZS (Learned-AdaRow @ 512)"),
            ]:
                bge_rr.max_length = 512
                bge_rr.batch_size = args.bge_batch_512
                rk, _ = run_stage2_rerank(
                    bge_rr, dn_bge, nq_bench.test_queries, raw_cand_map, parsed_doc_map, doc_int_map,
                    struct_idx, qp_struct, args.candidate_k, mode=mode, max_chars=1500, row_selector=row_selector,
                )
                rk_s1 = {q: fuse_stage1_stage2_candidates(dn_bge[q], rk[q], args.candidate_k, 0.70) for q in qids}
                for nm_i, r_i in [(lbl, rk), (f"{lbl} + S1", rk_s1)]:
                    sm, pq_i, _ = eval_ranked_lists(nm_i, r_i, nq_bench.test_queries, nq_bench.test_qrels, tau=0.95)
                    sm["Long512_MAP"] = round(float(np.mean([pq_i[q]["MAP"] for q in long_qids if q in pq_i])), 4)
                    sym_rows.append(sm)
                    sym_pq[nm_i] = pq_i
                    print(
                        f"    {nm_i:54s} | MAP={sm['MAP']:.4f} | Long>512={sm['Long512_MAP']:.4f} "
                        f"| P@1={sm['P@1']:.4f} | R@10={sm['R@10']:.4f} | NDCG@10={sm['NDCG@10']:.4f}"
                    )

            sym_sigs: List[Dict[str, Any]] = []
            for a_k, b_k in [
                ("SymS1 + BGE-Reranker-ZS (Learned-AdaRow @ 512)", "SymS1 + BGE-Reranker-ZS (Raw Full MD @ 512)"),
                ("SymS1 + BGE-Reranker-ZS (Learned-AdaRow @ 512) + S1", "SymS1 + BGE-Reranker-ZS (Raw Full MD @ 512) + S1"),
            ]:
                sym_sigs.append(sig_test_pair(a_k, sym_pq[a_k], b_k, sym_pq[b_k], subset_label="NQ_ALL"))
                sym_sigs.append(sig_test_pair(a_k, sym_pq[a_k], b_k, sym_pq[b_k], qids_filter=long_q_set, subset_label="NQ_LONG>512"))

            # 2B. Pareto Curve on NQ-Tables Long > 512 (n=419, 512 / 1024 / 2048)
            print(f"\n  [2B] Running Pareto Curve on NQ-Tables Long > 512 (n={len(long_qids)}, BGE-v2-m3 512/1024/2048)...")
            long_queries = [q for q in nq_bench.test_queries if q[0] in long_q_set]
            long_qrels = {q: nq_bench.test_qrels[q] for q in long_qids}
            long_s1 = {q: dn_bge[q] for q in long_qids}

            nq_p_rows, nq_p_sigs, nq_p_rks, _ = _run_pareto_curve(
                reranker=bge_rr,
                backbone_name="NQ-BGE-v2-m3",
                stage1_rankings=long_s1,
                queries=long_queries,
                qrels=long_qrels,
                raw_doc_map=raw_cand_map,
                parsed_doc_map=parsed_doc_map,
                doc_int_map=doc_int_map,
                struct_idx=struct_idx,
                qp_struct=qp_struct,
                row_selector=row_selector,
                candidate_k=args.candidate_k,
                beta_s1=0.70,
                bs_512=args.bge_batch_512,
                bs_1024=args.bge_batch_1024,
                bs_2048=args.bge_batch_2048,
            )
            nq_cases = _extract_qualitative_cases(
                "NQ-Tables Long>512 (BGE-v2-m3)",
                long_queries,
                long_qrels,
                raw_cand_map,
                gold_tok_lens,
                nq_p_rks["Learned-AdaRow @ 512 (1500c)"],
                nq_p_rks["Raw Full MD @ 512"],
                nq_p_rks["Raw Full MD @ 2048"],
                top_n=10,
            )
            del bge_rr
            _cleanup_gpu()

            nq_pareto = {
                "benchmark": "NQ-Tables Official (169,898 tables, Symmetric Dense S1)",
                "n_queries_all": len(qids),
                "n_long_queries": len(long_qids),
                "gold_token_stats": {
                    "mean": round(float(np.mean(gt_lens_long)), 1),
                    "p95": round(float(np.percentile(gt_lens_long, 95)), 1),
                    "max": int(max(gt_lens_long)),
                    "pct_gt_1024": pct_gt_1024,
                    "pct_gt_2048": pct_gt_2048,
                },
                "symmetric_s1_all_summary": sym_rows,
                "symmetric_s1_significance": sym_sigs,
                "bge_pareto_long512": nq_p_rows,
                "pareto_significance": nq_p_sigs,
                "error_analysis": nq_cases,
            }
            nq_ckpt.write_text(json.dumps(nq_pareto, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [Saved] {nq_ckpt.name}")

    # =========================================================================
    # FINAL MASTER REPORT & DOWNLOAD BUNDLE
    # =========================================================================
    master = {
        "suite_version": "pareto_context_and_nq_symmetry",
        "seed": args.seed,
        "candidate_k": args.candidate_k,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "gntrvn_pareto": gn_pareto,
        "nqtables_pareto": nq_pareto,
    }
    (out_dir / "pareto_master_report.json").write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    # Separate clean error analysis artifact for easy inspection when writing the paper
    err_out = {
        "gntrvn_bge": gn_pareto.get("error_analysis_bge") if gn_pareto else None,
        "gntrvn_qwen3": gn_pareto.get("error_analysis_qwen3") if gn_pareto else None,
        "nqtables_bge": nq_pareto.get("error_analysis") if nq_pareto else None,
    }
    (out_dir / "pareto_error_analysis.json").write_text(json.dumps(err_out, ensure_ascii=False, indent=2), encoding="utf-8")

    if gn_pareto:
        pd.DataFrame(gn_pareto["bge_pareto"] + gn_pareto["qwen3_pareto"]).to_csv(out_dir / "pareto_gntrvn_metrics.csv", index=False)
    if nq_pareto:
        pd.DataFrame(nq_pareto["symmetric_s1_all_summary"]).to_csv(out_dir / "nqtables_symmetric_s1_metrics.csv", index=False)
        pd.DataFrame(nq_pareto["bge_pareto_long512"]).to_csv(out_dir / "pareto_nqtables_metrics.csv", index=False)

    bundle_path = out_dir / "kaggle_pareto_results_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.glob("*.json")) + sorted(out_dir.glob("*.csv")):
            zf.write(f, arcname=f.name)

    print("\n" + "=" * 94)
    print(f"ALL PARETO & SYMMETRY EXPERIMENTS COMPLETE in {(time.perf_counter() - t_all) / 60.0:.1f} min!")
    print(f"Download bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 94)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
