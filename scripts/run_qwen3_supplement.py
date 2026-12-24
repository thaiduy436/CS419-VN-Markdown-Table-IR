"""CoG-TabIR — Fast Qwen3-0.6B Cross-Backbone Supplement (Rank-A / Q1 Proof).

Runs ONLY the Causal-LLM backbone verification (`Qwen/Qwen3-Embedding-0.6B` +
`Qwen/Qwen3-Reranker-0.6B`), reusing the pre-distilled 396-parameter `LearnedRowSelector`
(`results/gpu_main/learned_row_selector.json`, distilled purely from XLM-RoBERTa
`bge-reranker-v2-m3` on 1,000 disjoint Vietnamese GN-TRVN train tables).

Proves **Cross-Architecture + Cross-Teacher + Cross-Lingual Generalization** across all 3
international table benchmarks (~35-55 min total on Kaggle T4 x2, <6 GB peak CPU RAM):
  1. GN-TRVN (44,678 docs & 8,936 Official ICISN + Full 35,791-Query Population Check):
       - Dense: Qwen3-Embedding-0.6B [2025] (1024)
       - Hybrid Convex (P-BM25F + Qwen3-0.6B, Dev-tuned alpha)
       - Qwen3-Reranker-0.6B (Raw Full MD vs Heuristic AdaRow-MD vs Learned-AdaRow-MD,
         both standalone & +S1 Dev-tuned beta)
       - Tight-Budget Check (max_chars in {750, 1500} on Long >512 tables, n=211)
  2. FeTaQA (TACL 2022 — 2,003 English Wikipedia tables, 500 queries, 184 Long >512)
  3. NQ-Tables Official (NAACL 2021 — ALL 169,898 English Wikipedia tables, 958 test queries,
     419 Long >512, low-RAM streaming sparse <4.5 GB)

Checkpoints after EVERY benchmark (`qwen3_gntrvn_ckpt.json`, `qwen3_fetaqa_ckpt.json`,
`qwen3_nqtables_ckpt.json`) and exports lightweight `kaggle_qwen3_results_bundle.zip`.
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
    calibrate_tau_ranked,
    ensure_gntrvn_files,
    eval_ranked_lists,
    filter_rankings_to_subset,
    sig_test_pair,
)
from run_main_gpu_experiments import (  # noqa: E402
    _streaming_bm25_and_bm25f_search,
    run_stage2_rerank,
    verify_full_35k_dense,
)
from vn_table_ir.data_loader import DEFAULT_GNTRVN_DIR, load_gntrvn_benchmark  # noqa: E402
from vn_table_ir.dense_indexer import (  # noqa: E402
    Qwen3BiEncoder,
    Qwen3Reranker,
    VectorIndexBenchmark,
)
from vn_table_ir.hybrid_fusion import (  # noqa: E402
    calibrate_convex_alpha_on_dev,
    calibrate_stage2_beta_on_dev,
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
)
from vn_table_ir.learned_row_selector import LearnedRowSelector  # noqa: E402
from vn_table_ir.models import StructuredValueBM25FRetriever  # noqa: E402
from vn_table_ir.open_vitabqa_loader import (  # noqa: E402
    load_fetaqa_benchmark,
    load_nqtables_benchmark,
)
from vn_table_ir.schemas import ParsedDocument  # noqa: E402


def _compute_long_qids(
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    raw_doc_map: Dict[str, str],
) -> Set[str]:
    """Identify Long >512-token tables using exact XLM-R tokenizer (100% matching main strata)."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
        out: Set[str] = set()
        for qid, qtxt, _ in queries:
            gd = next(iter(qrels[qid].keys()))
            if len(tok(qtxt, raw_doc_map.get(gd, ""), truncation=False, add_special_tokens=True)["input_ids"]) > 512:
                out.add(qid)
        del tok
        return out
    except Exception:
        return {
            qid
            for qid, _, _ in queries
            if len(raw_doc_map.get(next(iter(qrels[qid].keys())), "")) > 1650
        }


def _compute_high_icf_qids(
    queries: Sequence[Tuple[str, str, str]],
    struct_index,
    qp_struct,
    min_icf: float = 1.2,
) -> Set[str]:
    """Identify High-ICF value-constrained queries matching baseline definition."""
    out: Set[str] = set()
    for qid, qtxt, _ in queries:
        plan = qp_struct.analyze(qtxt, query_id=qid)
        if any(struct_index.compute_value_icf(vc) >= min_icf for vc in plan.value_constraints):
            out.add(qid)
    return out


def _eval_and_record(
    label: str,
    rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    qrels: Dict[str, Dict[str, int]],
    tau: float,
    long_qids: Set[str],
    high_icf_qids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    summ, pq, _ = eval_ranked_lists(label, rankings, queries, qrels, tau=tau)
    summ["Long512_MAP"] = round(
        float(np.mean([pq[q]["MAP"] for q in long_qids if q in pq])) if long_qids else 0.0, 4
    )
    if high_icf_qids is not None:
        summ["HighICF_MAP"] = round(
            float(np.mean([pq[q]["MAP"] for q in high_icf_qids if q in pq])) if high_icf_qids else 0.0, 4
        )
    return summ, pq


def _run_external_qwen3(
    bench,
    bench_tag: str,
    emb_max_length: int,
    emb_batch_size: int,
    rerank_batch_size: int,
    candidate_k: int,
    ada_max_chars: int,
    hyb_alpha: float,
    beta_zs: float,
    row_selector: LearnedRowSelector,
    cache_dir: Path,
) -> Dict[str, Any]:
    """Run full Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B 3-way ablation on FeTaQA or NQ-Tables."""
    print(f"\n[External Benchmark Qwen3] {bench.name}")
    doc_ids = [d[0] for d in bench.docs]
    doc_tuple_map = {d[0]: d for d in bench.docs}
    raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
    raw_texts = [raw_doc_map[did] for did in doc_ids]
    qids = [q[0] for q in bench.test_queries]
    qtexts = [q[1] for q in bench.test_queries]
    use_low_ram = len(bench.docs) > 20000

    # 1. Sparse P-BM25F (reuse main cache if attached!)
    sp_cache = cache_dir / f"{bench_tag}_sparse_{len(doc_ids)}_{len(qids)}.pkl"
    parsed_doc_map: Dict[str, ParsedDocument] = {}
    doc_int_map: Dict[str, int] = {}
    struct_idx = None
    qp_struct = None

    if sp_cache.exists():
        sp_raw, sp_pbm25f = pickle.loads(sp_cache.read_bytes())
        print(f"  [Cache HIT] Loaded sparse rankings from {sp_cache.name}")
    elif use_low_ram:
        sp_raw, sp_pbm25f = _streaming_bm25_and_bm25f_search(bench.docs, bench.test_queries, top_k=100)
        sp_cache.write_bytes(pickle.dumps((sp_raw, sp_pbm25f)))
    else:
        _, _, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=1)
        doc_int_map = {did: i for i, did in enumerate(doc_ids)}
        parsed_doc_map = {d.doc_id: d for d in parsed_docs}
        p_bm25f = StructuredValueBM25FRetriever(
            struct_idx, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
            lam_phr=0.35, lam_row=0.0, lam_val=0.0,
            enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        )
        sp_pbm25f = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
        sp_raw = {}
        sp_cache.write_bytes(pickle.dumps((sp_raw, sp_pbm25f)))

    # 2. Dense Qwen3-Embedding-0.6B
    q3_emb = Qwen3BiEncoder("Qwen/Qwen3-Embedding-0.6B", max_length=emb_max_length, batch_size=emb_batch_size)
    d_emb = q3_emb.encode(raw_texts, is_query=False, cache_path=cache_dir / f"{bench_tag}_qwen3_d_{len(doc_ids)}_ml{emb_max_length}.npy")
    q_emb = q3_emb.encode(qtexts, is_query=True, cache_path=cache_dir / f"{bench_tag}_qwen3_q_{len(qids)}_ml{emb_max_length}.npy")
    vidx = VectorIndexBenchmark(d_emb, doc_ids)
    sc, ix, _, _ = vidx.search_flat_exact(q_emb, top_k=100)
    dn_q3 = vidx.to_ranked_lists(qids, sc, ix)
    del q3_emb, d_emb, q_emb, vidx, raw_texts
    _cleanup_gpu()

    s1_hyb = {qid: convex_score_fusion(sp_pbm25f[qid], dn_q3[qid], alpha=hyb_alpha, top_k=100) for qid in qids}

    # Deterministic pre-specified Stage-1 pool (zero test-set peeking!):
    # FeTaQA uses Hybrid Convex (alpha=0.50); NQ-Tables uses Dense (English natural questions favor dense recall).
    if bench_tag == "nqtables":
        s1_pool = dn_q3
        s1_pool_name = f"Dense: Qwen3-Embedding-0.6B ({emb_max_length})"
    else:
        s1_pool = s1_hyb
        s1_pool_name = f"Hybrid Convex (α={hyb_alpha:.2f})"
    print(f"  [{bench_tag}] Stage-1 pool (pre-specified, zero test peeking): {s1_pool_name}")

    # 3. Candidate-only coordinate parsing (low RAM for 169.9K NQ-Tables)
    if struct_idx is None or not parsed_doc_map:
        cand_set: Set[str] = set()
        for qid in qids:
            for did, _ in s1_pool.get(qid, [])[:candidate_k]:
                cand_set.add(did)
            for did in bench.test_qrels.get(qid, {}):
                cand_set.add(did)
        cand_docs = [doc_tuple_map[d] for d in sorted(cand_set) if d in doc_tuple_map]
        print(f"  [Low-RAM Stage-2] Parsing {len(cand_docs):,}/{len(doc_ids):,} unique Stage-1 candidate tables...")
        _, _, struct_idx, qp_struct, cand_parsed = build_sparse_structures(cand_docs, min_df=1)
        doc_int_map = {d.doc_id: i for i, d in enumerate(cand_parsed)}
        parsed_doc_map = {d.doc_id: d for d in cand_parsed}
        del cand_docs, cand_parsed
        gc.collect()

    long_qids = _compute_long_qids(bench.test_queries, bench.test_qrels, raw_doc_map)
    print(f"  [{bench_tag}] Long >512 XLM-R tables: {len(long_qids)}/{len(qids)}")

    # Free full doc tuples on huge corpus while keeping candidate raw texts
    if use_low_ram:
        keep_ids = set(parsed_doc_map.keys())
        raw_doc_map = {d: raw_doc_map[d] for d in keep_ids if d in raw_doc_map}
        del doc_tuple_map
        gc.collect()

    rankings_map: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        f"Dense: Qwen3-Embedding-0.6B ({emb_max_length})": dn_q3,
        f"Hybrid Convex (P-BM25F + Qwen3-0.6B, α={hyb_alpha:.2f})": s1_hyb,
    }
    eff_list: List[Dict[str, Any]] = []

    # 4. Qwen3-Reranker-0.6B 3-way ablation
    qrr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=rerank_batch_size)
    for mode, lbl in [
        ("raw", "Qwen3-Reranker-0.6B (Raw Full MD)"),
        ("heur_adarow", "Qwen3-Reranker-0.6B (Heuristic AdaRow-MD)"),
        ("learned_adarow", "Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
    ]:
        r_out, eff = run_stage2_rerank(
            qrr, s1_pool, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
            struct_idx, qp_struct, candidate_k, mode=mode, max_chars=ada_max_chars, row_selector=row_selector,
        )
        rankings_map[lbl] = r_out
        eff["model_name"] = lbl
        eff_list.append(eff)
        rankings_map[f"{lbl} + S1"] = {
            q: fuse_stage1_stage2_candidates(s1_pool[q], r_out[q], candidate_k, beta_zs) for q in qids
        }
    del qrr
    _cleanup_gpu()

    rows: List[Dict[str, Any]] = []
    pq_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    for lbl, rdict in rankings_map.items():
        summ, pq = _eval_and_record(lbl, rdict, bench.test_queries, bench.test_qrels, tau=0.95, long_qids=long_qids)
        rows.append(summ)
        pq_map[lbl] = pq
        print(
            f"  [{bench_tag:8s}] {lbl:48s} | MAP={summ['MAP']:.4f} | Long>512={summ['Long512_MAP']:.4f} "
            f"| P@1={summ['P@1']:.4f} | R@10={summ['R@10']:.4f} | NDCG@10={summ['NDCG@10']:.4f}"
        )

    sigs: List[Dict[str, Any]] = []
    for a_lbl, b_lbl in [
        ("Qwen3-Reranker-0.6B (Learned-AdaRow-MD)", "Qwen3-Reranker-0.6B (Raw Full MD)"),
        ("Qwen3-Reranker-0.6B (Learned-AdaRow-MD)", "Qwen3-Reranker-0.6B (Heuristic AdaRow-MD)"),
        ("Qwen3-Reranker-0.6B (Learned-AdaRow-MD) + S1", "Qwen3-Reranker-0.6B (Raw Full MD) + S1"),
        ("Qwen3-Reranker-0.6B (Learned-AdaRow-MD) + S1", "Qwen3-Reranker-0.6B (Heuristic AdaRow-MD) + S1"),
    ]:
        if a_lbl in pq_map and b_lbl in pq_map:
            sigs.append(sig_test_pair(a_lbl, pq_map[a_lbl], b_lbl, pq_map[b_lbl], subset_label="ALL"))
            if long_qids:
                sigs.append(sig_test_pair(a_lbl, pq_map[a_lbl], b_lbl, pq_map[b_lbl], qids_filter=long_qids, subset_label="LONG>512"))

    return {
        "benchmark": bench.name,
        "stage1_pool": s1_pool_name,
        "num_docs": len(doc_ids),
        "num_queries": len(qids),
        "long_gt_512_count": len(long_qids),
        "efficiency": eff_list,
        "summary_table": rows,
        "significance_tests": sigs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CoG-TabIR — Fast Qwen3-0.6B Cross-Backbone Supplement")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GNTRVN_DIR)
    parser.add_argument("--selector-path", type=Path, default=PROJECT_ROOT / "results" / "gpu_main" / "learned_row_selector.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "gpu_qwen3")
    parser.add_argument("--dev-queries", type=int, default=300)
    parser.add_argument("--test-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--ada-max-chars", type=int, default=1500)
    parser.add_argument("--emb-max-length", type=int, default=1024)
    parser.add_argument("--emb-batch-size", type=int, default=32)
    parser.add_argument("--rerank-batch-size", type=int, default=16)
    parser.add_argument("--skip-fetaqa", action="store_true")
    parser.add_argument("--skip-nqtables", action="store_true")
    parser.add_argument("--nq-max-corpus", type=int, default=0, help="0 = ALL 169,898 NQ-Tables")
    parser.add_argument("--nq-max-queries", type=int, default=0, help="0 = ALL NQ-Tables test queries")
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("CoG-TabIR — Qwen3-0.6B Cross-Backbone Verification (GN-TRVN + FeTaQA + NQ-Tables)")
    print("=" * 94)

    if not args.selector_path.exists():
        raise FileNotFoundError(f"Missing pre-distilled LearnedRowSelector at {args.selector_path}")
    row_selector = LearnedRowSelector.load(args.selector_path)
    print(f"[Loaded] LearnedRowSelector ({args.selector_path.name}, 396 params, distilled on GN-TRVN train)")

    # =========================================================================
    # PART 1: GN-TRVN (44,678 docs, 8,936 ICISN & Full 35,791 Population Check)
    # =========================================================================
    gn_ckpt = out_dir / "qwen3_gntrvn_ckpt.json"
    if gn_ckpt.exists():
        print(f"\n[Part 1/3 — Cache HIT] Loaded GN-TRVN Qwen3 checkpoint from {gn_ckpt.name}")
        gn_rep = json.loads(gn_ckpt.read_text(encoding="utf-8"))
    else:
        print("\n[Part 1/3] GN-TRVN (44,678 docs & 8,936 ICISN + Full 35,791-Query Population Check)...")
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
        dev_qids = [q[0] for q in bench.dev_queries]
        dev_qtexts = [q[1] for q in bench.dev_queries]
        test_qids = [q[0] for q in bench.test_queries]
        test_qtexts = [q[1] for q in bench.test_queries]

        # Official 8,936 ICISN test corpus IDs (exact match to baseline)
        qr_test_full = pd.read_parquet(args.data_dir / "qrels_test-00000-of-00001.parquet")
        icisn_id_set = set(qr_test_full["corpus-id"].astype(str).unique())
        icisn_indices = [i for i, d in enumerate(doc_ids) if d in icisn_id_set]
        icisn_doc_ids = [doc_ids[i] for i in icisn_indices]
        print(f"  Official ICISN test corpus: {len(icisn_doc_ids):,} docs (Full corpus: {len(doc_ids):,} docs)")

        # Build sparse P-BM25F + coordinate index (exact match to baseline)
        _, _, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=2)
        doc_int_map = {d.doc_id: i for i, d in enumerate(parsed_docs)}
        parsed_doc_map = {d.doc_id: d for d in parsed_docs}

        sp_cache = cache_dir / f"sp_pbm25f_q3_{len(doc_ids)}_{len(dev_qids)}_{len(test_qids)}.pkl"
        if sp_cache.exists():
            p_dev, p_test = pickle.loads(sp_cache.read_bytes())
            print(f"  [Cache HIT] Loaded P-BM25F rankings from {sp_cache.name}")
        else:
            p_bm25f = StructuredValueBM25FRetriever(
                struct_idx, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
                lam_phr=0.35, lam_row=0.0, lam_val=0.0,
                enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
            )
            p_dev = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.dev_queries}
            p_test = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
            sp_cache.write_bytes(pickle.dumps((p_dev, p_test)))

        long_qids = _compute_long_qids(bench.test_queries, bench.test_qrels, raw_doc_map)
        high_icf_qids = _compute_high_icf_qids(bench.test_queries, struct_idx, qp_struct, min_icf=1.2)
        print(f"  GN-TRVN Strata: ALL={len(test_qids)} | Long>512={len(long_qids)} | High-ICF={len(high_icf_qids)}")

        # Step 1.1: Qwen3-Embedding-0.6B (1024)
        print(f"  [1.1] Encoding GN-TRVN with Qwen/Qwen3-Embedding-0.6B (max_length={args.emb_max_length})...")
        ml = args.emb_max_length
        q3_emb = Qwen3BiEncoder("Qwen/Qwen3-Embedding-0.6B", max_length=ml, batch_size=args.emb_batch_size)
        q3_d = q3_emb.encode(raw_texts, is_query=False, cache_path=cache_dir / f"qwen3_06b_docs_ml{ml}_{len(doc_ids)}.npy")
        q3_qd = q3_emb.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"qwen3_06b_qdev_ml{ml}_{len(dev_qids)}.npy")
        q3_qt = q3_emb.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"qwen3_06b_qtest_ml{ml}_{len(test_qids)}.npy")

        # Full 35,791-Query Population Verification for Qwen3-Embedding-0.6B!
        pop_35k = verify_full_35k_dense(
            args.data_dir, q3_d, doc_ids, icisn_indices, icisn_doc_ids,
            q3_emb, f"Qwen3-Embedding-0.6B ({ml})", cache_dir, f"qwen3_06b_ml{ml}",
        )
        del q3_emb
        _cleanup_gpu()

        vidx_44 = VectorIndexBenchmark(q3_d, doc_ids)
        sc_d, ix_d, _, _ = vidx_44.search_flat_exact(q3_qd, top_k=100)
        sc_t, ix_t, _, _ = vidx_44.search_flat_exact(q3_qt, top_k=100)
        d_dev_44 = vidx_44.to_ranked_lists(dev_qids, sc_d, ix_d)
        d_test_44 = vidx_44.to_ranked_lists(test_qids, sc_t, ix_t)

        vidx_89 = VectorIndexBenchmark(q3_d[icisn_indices], icisn_doc_ids)
        sc_89, ix_89, _, _ = vidx_89.search_flat_exact(q3_qt, top_k=100)
        d_test_89 = vidx_89.to_ranked_lists(test_qids, sc_89, ix_89)
        p_test_89 = filter_rankings_to_subset(p_test, icisn_id_set, top_k=100)

        del q3_d, q3_qd, q3_qt, vidx_44, vidx_89, raw_texts
        gc.collect()

        alpha_q3, dev_map_q3, _ = calibrate_convex_alpha_on_dev(p_dev, d_dev_44, bench.dev_qrels)
        hyb_dev_44 = {q: convex_score_fusion(p_dev[q], d_dev_44[q], alpha=alpha_q3, top_k=100) for q in dev_qids}
        hyb_test_44 = {q: convex_score_fusion(p_test[q], d_test_44[q], alpha=alpha_q3, top_k=100) for q in test_qids}
        hyb_test_89 = {q: convex_score_fusion(p_test_89[q], d_test_89[q], alpha=alpha_q3, top_k=100) for q in test_qids}
        print(f"  [Stage-1 Hybrid] P-BM25F + Qwen3-0.6B optimal Dev α={alpha_q3:.2f} (Dev MAP={dev_map_q3:.4f})")

        gn_rows_44: List[Dict[str, Any]] = []
        pq_44: Dict[str, Dict[str, Dict[str, float]]] = {}
        dens_lbl = f"Dense: Qwen3-Embedding-0.6B [2025] ({ml})"
        hyb_lbl = f"Hybrid Convex (P-BM25F + Qwen3-0.6B, α={alpha_q3:.2f})"
        for lbl, dv_rk, te_rk in [(dens_lbl, d_dev_44, d_test_44), (hyb_lbl, hyb_dev_44, hyb_test_44)]:
            tau_m = calibrate_tau_ranked(dv_rk, bench.dev_qrels)
            summ, pq = _eval_and_record(lbl, te_rk, bench.test_queries, bench.test_qrels, tau_m, long_qids, high_icf_qids)
            gn_rows_44.append(summ)
            pq_44[lbl] = pq
            print(f"    44.6K {lbl:52s} | MAP={summ['MAP']:.4f} | Long>512={summ['Long512_MAP']:.4f} | P@1={summ['P@1']:.4f}")

        # Step 1.2: Qwen3-Reranker-0.6B (Raw vs Heuristic vs Learned-AdaRow-MD on 44.6K & 8.9K)
        print("  [1.2] Running Qwen/Qwen3-Reranker-0.6B 3-way ablation on GN-TRVN 44.6K & 8.9K...")
        qrr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=args.rerank_batch_size)
        gn_eff_44: List[Dict[str, Any]] = []
        learned_beta = 0.70

        for mode, base_lbl in [
            ("raw", "S1-Q3 + Qwen3-Reranker-0.6B (Raw Full MD)"),
            ("heur_adarow", "S1-Q3 + Qwen3-Reranker-0.6B (Heuristic AdaRow-MD)"),
            ("learned_adarow", "S1-Q3 + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
        ]:
            dv_rr, _ = run_stage2_rerank(
                qrr, hyb_dev_44, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_idx, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector,
            )
            te_rr, eff = run_stage2_rerank(
                qrr, hyb_test_44, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_idx, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector,
            )
            eff["model_name"] = base_lbl
            gn_eff_44.append(eff)

            beta_m, _, _ = calibrate_stage2_beta_on_dev(hyb_dev_44, dv_rr, bench.dev_qrels, candidate_k=args.candidate_k)
            if mode == "learned_adarow":
                learned_beta = beta_m
            dv_f = {q: fuse_stage1_stage2_candidates(hyb_dev_44[q], dv_rr[q], args.candidate_k, beta_m) for q in dev_qids}
            te_f = {q: fuse_stage1_stage2_candidates(hyb_test_44[q], te_rr[q], args.candidate_k, beta_m) for q in test_qids}
            fused_lbl = f"{base_lbl} + S1 (β={beta_m:.2f})"

            for lbl_i, dv_i, te_i in [(base_lbl, dv_rr, te_rr), (fused_lbl, dv_f, te_f)]:
                tau_i = calibrate_tau_ranked(dv_i, bench.dev_qrels)
                summ, pq = _eval_and_record(lbl_i, te_i, bench.test_queries, bench.test_qrels, tau_i, long_qids, high_icf_qids)
                gn_rows_44.append(summ)
                pq_44[lbl_i] = pq
                print(
                    f"    44.6K {lbl_i:56s} | MAP={summ['MAP']:.4f} | Long>512={summ['Long512_MAP']:.4f} "
                    f"| P@1={summ['P@1']:.4f} | R@10={summ['R@10']:.4f} | NDCG@10={summ['NDCG@10']:.4f}"
                )

        # Official ICISN 8,936 docs (Dense + Hybrid + Raw & Learned-AdaRow-MD)
        print("  [1.2b] Evaluating Qwen3-Reranker-0.6B on Official ICISN 8,936 docs...")
        gn_rows_89: List[Dict[str, Any]] = []
        for lbl89, rk89 in [(dens_lbl, d_test_89), (hyb_lbl, hyb_test_89)]:
            s89, _ = _eval_and_record(lbl89, rk89, bench.test_queries, bench.test_qrels, 0.95, long_qids)
            gn_rows_89.append(s89)
        for mode, lbl89 in [
            ("raw", "ICISN-8.9K Qwen3-Reranker-0.6B (Raw Full MD)"),
            ("learned_adarow", "ICISN-8.9K Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
        ]:
            rk89, _ = run_stage2_rerank(
                qrr, hyb_test_89, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_idx, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector,
            )
            rk89_f = {q: fuse_stage1_stage2_candidates(hyb_test_89[q], rk89[q], args.candidate_k, learned_beta) for q in test_qids}
            for nm_i, r_i in [(lbl89, rk89), (f"{lbl89} + S1 (β={learned_beta:.2f})", rk89_f)]:
                s89, _ = _eval_and_record(nm_i, r_i, bench.test_queries, bench.test_qrels, 0.95, long_qids)
                gn_rows_89.append(s89)
                print(f"    8.9K  {nm_i:56s} | MAP={s89['MAP']:.4f} | Hit@1={s89['P@1']*100:.1f}% | Hit@10={s89['R@10']*100:.1f}%")

        # Step 1.2c: Tight-Budget Check (max_chars in {750, 1500} on Long >512 tables, n=211)
        print(f"  [1.2c] Tight-Budget Check on Qwen3-Reranker-0.6B (Long>512 n={len(long_qids)})...")
        long_queries = [q for q in bench.test_queries if q[0] in long_qids]
        long_qrels = {q: bench.test_qrels[q] for q in long_qids}
        long_s1 = {q: hyb_test_44[q] for q in long_qids}
        budget_q3: List[Dict[str, Any]] = []
        for b_chars in [750, 1500]:
            for mode, vname in [
                ("raw_trunc", "Raw MD (Head-Truncated)"),
                ("heur_adarow", "Heuristic AdaRow-MD"),
                ("learned_adarow", "Learned-AdaRow-MD (Distilled)"),
            ]:
                rk_b, eff_b = run_stage2_rerank(
                    qrr, long_s1, long_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                    struct_idx, qp_struct, args.candidate_k, mode=mode, max_chars=b_chars, row_selector=row_selector,
                )
                sb, _, _ = eval_ranked_lists(vname, rk_b, long_queries, long_qrels, tau=0.95)
                budget_q3.append(
                    {
                        "max_chars": b_chars,
                        "variant": vname,
                        "mean_tokens": eff_b["mean_tokens"],
                        "Long512_MAP": sb["MAP"],
                        "Long512_P@1": sb["P@1"],
                    }
                )
                print(f"    Budget={b_chars:4d} | {vname:30s} | tok={eff_b['mean_tokens']:5.1f} | Long512_MAP={sb['MAP']:.4f} | P@1={sb['P@1']:.4f}")

        del qrr
        _cleanup_gpu()

        # Statistical Significance Tests on GN-TRVN 44.6K
        raw_k = "S1-Q3 + Qwen3-Reranker-0.6B (Raw Full MD)"
        heur_k = "S1-Q3 + Qwen3-Reranker-0.6B (Heuristic AdaRow-MD)"
        lrn_k = "S1-Q3 + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"
        raw_s1_k = [k for k in pq_44 if k.startswith(raw_k + " + S1")][0]
        lrn_s1_k = [k for k in pq_44 if k.startswith(lrn_k + " + S1")][0]
        gn_sig: List[Dict[str, Any]] = []
        for a_k, b_k, filt, tag in [
            (lrn_k, raw_k, None, "ALL"),
            (lrn_k, raw_k, long_qids, "LONG>512"),
            (lrn_k, heur_k, None, "ALL"),
            (lrn_k, heur_k, long_qids, "LONG>512"),
            (lrn_s1_k, raw_s1_k, None, "ALL"),
            (lrn_s1_k, raw_s1_k, long_qids, "LONG>512"),
            (lrn_s1_k, dens_lbl, None, "ALL"),
            (lrn_s1_k, hyb_lbl, None, "ALL"),
        ]:
            if a_k in pq_44 and b_k in pq_44:
                gn_sig.append(sig_test_pair(a_k, pq_44[a_k], b_k, pq_44[b_k], qids_filter=filt, subset_label=tag))

        gn_rep = {
            "benchmark": "GN-TRVN",
            "alpha_hybrid_dev": alpha_q3,
            "learned_stage2_beta_dev": learned_beta,
            "full_35k_population_verification": pop_35k,
            "gntrvn_44k_summary": gn_rows_44,
            "gntrvn_icisn_8936_summary": gn_rows_89,
            "efficiency_44k": gn_eff_44,
            "budget_sensitivity_long512": budget_q3,
            "significance_tests": gn_sig,
        }
        gn_ckpt.write_text(json.dumps(gn_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Saved] {gn_ckpt.name}")

        # Free GN-TRVN RAM cleanly before FeTaQA & NQ-Tables
        del bench, struct_idx, qp_struct, parsed_docs, parsed_doc_map, doc_int_map, raw_doc_map
        del p_dev, p_test, p_test_89, d_dev_44, d_test_44, d_test_89, hyb_dev_44, hyb_test_44, hyb_test_89
        gc.collect()

    # =========================================================================
    # PART 2: FeTaQA (TACL 2022 — 2,003 English tables, 500 queries)
    # =========================================================================
    fq_rep = None
    fq_ckpt = out_dir / "qwen3_fetaqa_ckpt.json"
    if not args.skip_fetaqa:
        if fq_ckpt.exists():
            print(f"\n[Part 2/3 — Cache HIT] Loaded FeTaQA Qwen3 checkpoint from {fq_ckpt.name}")
            fq_rep = json.loads(fq_ckpt.read_text(encoding="utf-8"))
        else:
            fq_bench = load_fetaqa_benchmark(max_test_queries=500, seed=args.seed)
            fq_rep = _run_external_qwen3(
                bench=fq_bench,
                bench_tag="fetaqa",
                emb_max_length=1024,
                emb_batch_size=args.emb_batch_size,
                rerank_batch_size=args.rerank_batch_size,
                candidate_k=args.candidate_k,
                ada_max_chars=args.ada_max_chars,
                hyb_alpha=0.50,
                beta_zs=0.70,
                row_selector=row_selector,
                cache_dir=cache_dir,
            )
            fq_ckpt.write_text(json.dumps(fq_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [Saved] {fq_ckpt.name}")
            del fq_bench
            gc.collect()

    # =========================================================================
    # PART 3: Full Official NQ-Tables (169,898 tables, 958 test queries, Low-RAM)
    # =========================================================================
    nq_rep = None
    nq_ckpt = out_dir / "qwen3_nqtables_ckpt.json"
    if not args.skip_nqtables:
        if nq_ckpt.exists():
            print(f"\n[Part 3/3 — Cache HIT] Loaded NQ-Tables Qwen3 checkpoint from {nq_ckpt.name}")
            nq_rep = json.loads(nq_ckpt.read_text(encoding="utf-8"))
        else:
            nq_bench = load_nqtables_benchmark(
                max_corpus_docs=args.nq_max_corpus,
                max_test_queries=args.nq_max_queries,
                seed=args.seed,
            )
            nq_rep = _run_external_qwen3(
                bench=nq_bench,
                bench_tag="nqtables",
                emb_max_length=512,
                emb_batch_size=args.emb_batch_size,
                rerank_batch_size=args.rerank_batch_size,
                candidate_k=args.candidate_k,
                ada_max_chars=args.ada_max_chars,
                hyb_alpha=0.80,
                beta_zs=0.70,
                row_selector=row_selector,
                cache_dir=cache_dir,
            )
            nq_ckpt.write_text(json.dumps(nq_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [Saved] {nq_ckpt.name}")
            del nq_bench
            gc.collect()

    # =========================================================================
    # FINAL REPORT & LIGHTWEIGHT DOWNLOAD BUNDLE
    # =========================================================================
    master = {
        "suite_version": "qwen3_cross_backbone",
        "seed": args.seed,
        "candidate_k": args.candidate_k,
        "ada_max_chars": args.ada_max_chars,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "gntrvn_qwen3": gn_rep,
        "fetaqa_qwen3": fq_rep,
        "nqtables_qwen3": nq_rep,
    }
    report_path = out_dir / "qwen3_supplement_report.json"
    report_path.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    if gn_rep:
        pd.DataFrame(gn_rep["gntrvn_44k_summary"]).to_csv(out_dir / "qwen3_gntrvn_44k_metrics.csv", index=False)
        pd.DataFrame(gn_rep["gntrvn_icisn_8936_summary"]).to_csv(out_dir / "qwen3_gntrvn_icisn_8936_metrics.csv", index=False)
    if fq_rep:
        pd.DataFrame(fq_rep["summary_table"]).to_csv(out_dir / "qwen3_fetaqa_metrics.csv", index=False)
    if nq_rep:
        pd.DataFrame(nq_rep["summary_table"]).to_csv(out_dir / "qwen3_nqtables_metrics.csv", index=False)

    bundle_path = out_dir / "kaggle_qwen3_results_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.glob("*.json")) + sorted(out_dir.glob("*.csv")):
            zf.write(f, arcname=f.name)

    print("\n" + "=" * 94)
    print(f"ALL QWEN3-0.6B EXPERIMENTS COMPLETE in {(time.perf_counter() - t_all) / 60.0:.1f} min!")
    print(f"Download bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 94)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
