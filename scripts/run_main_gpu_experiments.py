"""Q1 / Rank-A Master Experiment Suite (CoG-TabIR — Learned Row Distillation & Multi-Benchmark).

Upgrades CoG-TabIR to eliminate manual row-scoring heuristics and prove backbone-agnostic,
cross-domain, cross-lingual superiority across 3 real table retrieval benchmarks:

  Pillar 1 — Zero-Heuristic Learned Row Selector (Listwise KL-Distillation):
      * Distills a lightweight 10-feature coordinate-neural MLP (`LearnedRowSelector`)
        directly from Cross-Encoder teacher row logits on 1,000 disjoint GN-TRVN train tables
        (strictly 0 overlap with Dev/Test gold docs & queries).
      * Reports held-out Teacher Top-1/Top-3 agreement & ΔKL feature attribution.

  Pillar 2 — Complete GN-TRVN Evaluation (44,678 Hard Full + 8,936 ICISN 2026 + 35,791 Full-Test Verification):
      * Full 35,791-query population verification for Dense SOTA (`bge-m3`, `GreenNode-VN-V1`).
      * 2024-2025 Flagship Baselines:
          - BGE-M3 Dense + Lexical + ColBERT Multi-Vector (MaxSim) + Full 3-Way Hybrid [ACL 2024]
          - Qwen/Qwen3-Embedding-0.6B (1024-tok) [2025 SOTA]
          - Qwen/Qwen3-Reranker-0.6B (Raw vs Heuristic AdaRow vs Learned-AdaRow) [Backbone-Agnostic!]
          - GreenNode/GreenNode-Embedding-Large-VN-V1 [ICISN 2026 #1]
      * Controlled Pure-PyTorch LoRA (100% Symmetric + S1 beta):
          - Raw Full MD vs Heuristic AdaRow-MD vs Learned-AdaRow-MD vs Learned-AdaRow-MD+Val
          - Peak Ceiling: CoG-TabIR + GreenNode-VN S1 (LoRA Learned-AdaRow-MD)
      * Token-Budget Sensitivity Curve: max_chars in {750, 1100, 1500, 2000} (Raw vs Heuristic vs Learned).

  Pillar 3 — Cross-Lingual Zero-Shot Benchmark 2: FeTaQA (Nan et al., TACL 2022, 2,003 tables, 500 queries):
      * Evaluates bge-reranker-v2-m3, Qwen3-Reranker-0.6B, and GN-LoRA Transfer (Raw vs Heuristic vs Learned).

  Pillar 4 — Full Official Long-Table Benchmark 3: NQ-Tables (ibm-research/NQTablesRetrieval,
      DTR NAACL 2021 / THYME EMNLP 2025 — ALL 169,898 official Markdown tables & ALL test queries!):
      * Evaluates BM25-Flat, P-BM25F, bge-m3 Dense, Hybrid Convex, bge-reranker-v2-m3 & Qwen3-Reranker-0.6B
        (Raw Full MD vs Heuristic AdaRow-MD vs Learned-AdaRow-MD), stratified by exact XLM-R >512 tokens.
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
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_kaggle_gpu_experiments import (
    _cleanup_gpu,
    build_sparse_structures,
    calibrate_tau_ranked,
    compute_dev_map,
    ensure_gntrvn_files,
    eval_ranked_lists,
    sig_test_pair,
)
from vn_table_ir.data_loader import load_gntrvn_benchmark
from vn_table_ir.dense_indexer import (
    BGEM3ColBERTScorer,
    BGEM3DenseLexicalEncoder,
    CrossEncoderReranker,
    DenseBiEncoder,
    Qwen3BiEncoder,
    Qwen3Reranker,
    VectorIndexBenchmark,
    search_lexical_csr,
    train_lora_reranker,
)
from vn_table_ir.hybrid_fusion import (
    calibrate_convex_alpha_on_dev,
    calibrate_stage2_beta_on_dev,
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
)
from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.learned_row_selector import (
    FEATURE_NAMES,
    LearnedRowSelector,
    distill_row_selector_from_teacher,
)
from vn_table_ir.models import BM25FlatRetriever, StructuredValueBM25FRetriever
from vn_table_ir.open_vitabqa_loader import (
    load_fetaqa_benchmark,
    load_nqtables_benchmark,
    load_open_vitabqa_benchmark,
)
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import ParsedDocument
from vn_table_ir.table_serializer import build_adaptive_native_markdown


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Unified Evidence Builder & Stage-2 Runner (supports LearnedRowSelector!)
# ---------------------------------------------------------------------------
def build_v4_evidence(
    did: str,
    qtxt: str,
    qid: str,
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, ParsedDocument],
    doc_int_map: Dict[str, int],
    struct_index: CoordinateInvertedIndex,
    qp_struct: QueryProcessor,
    mode: str,  # "raw" | "raw_trunc" | "heur_adarow" | "learned_adarow" | "learned_adarow_val"
    max_chars: int = 1500,
    min_rows: int = 3,
    row_selector: Optional[LearnedRowSelector] = None,
    plan_cache: Optional[Dict[str, object]] = None,
) -> str:
    raw_txt = raw_doc_map.get(did, "")
    if mode == "raw":
        return raw_txt
    if mode == "raw_trunc":
        return raw_txt[:max_chars]

    pd_doc = parsed_doc_map.get(did)
    if pd_doc is None:
        return raw_txt[:max_chars]
    if plan_cache is not None and qid in plan_cache:
        plan = plan_cache[qid]
    else:
        plan = qp_struct.analyze(qtxt, query_id=qid)
        if plan_cache is not None:
            plan_cache[qid] = plan

    use_sel = row_selector if mode in ("learned_adarow", "learned_adarow_val") else None
    ev_txt, _, _, _ = build_adaptive_native_markdown(
        parsed_doc=pd_doc,
        index=struct_index,
        doc_int_id=doc_int_map[did],
        plan=plan,
        max_chars=max_chars,
        min_rows=min_rows,
        include_value_tags=(mode == "learned_adarow_val"),
        row_selector=use_sel,
    )
    return ev_txt


def run_stage2_rerank(
    reranker,
    stage1_rankings: Dict[str, List[Tuple[str, float]]],
    queries: Sequence[Tuple[str, str, str]],
    raw_doc_map: Dict[str, str],
    parsed_doc_map: Dict[str, ParsedDocument],
    doc_int_map: Dict[str, int],
    struct_index: CoordinateInvertedIndex,
    qp_struct: QueryProcessor,
    candidate_k: int,
    mode: str,
    max_chars: int = 1500,
    min_rows: int = 3,
    row_selector: Optional[LearnedRowSelector] = None,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, float]]:
    all_pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[str, int, int, List[str]]] = []
    plan_cache: Dict[str, object] = {}

    t_prep = time.perf_counter()
    for qid, qtxt, _ in queries:
        cands = stage1_rankings.get(qid, [])[:candidate_k]
        cand_ids = [d for d, _ in cands]
        start_ix = len(all_pairs)
        for did in cand_ids:
            ev = build_v4_evidence(
                did, qtxt, qid, raw_doc_map, parsed_doc_map, doc_int_map,
                struct_index, qp_struct, mode=mode, max_chars=max_chars,
                min_rows=min_rows, row_selector=row_selector, plan_cache=plan_cache,
            )
            all_pairs.append((qtxt, ev))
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
        "max_chars": max_chars,
        "mean_tokens": tele["mean_tokens"],
        "prep_ms_per_query": round(prep_ms / max(len(queries), 1), 2),
        "gpu_ms_per_query": round(tele["total_ms"] / max(len(queries), 1), 2),
        "ms_per_query": round((prep_ms + tele["total_ms"]) / max(len(queries), 1), 2),
    }
    return reranked, eff


# ---------------------------------------------------------------------------
# Full 35,791-Query Population Verification for GN-TRVN Dense Baselines
# ---------------------------------------------------------------------------
def verify_full_35k_dense(
    data_dir: Path,
    d_emb: np.ndarray,
    doc_ids: Sequence[str],
    icisn_indices: Sequence[int],
    icisn_doc_ids: Sequence[str],
    encoder,
    model_label: str,
    cache_dir: Path,
    cache_tag: str,
) -> Dict:
    """Evaluate exact batched FAISS search over ALL 35,791 official GN-TRVN test queries."""
    q_df = pd.read_parquet(data_dir / "queries.parquet")
    qt_map = {str(i): str(t).strip() for i, t in zip(q_df["_id"], q_df["text"]) if isinstance(t, str)}
    qr_test = pd.read_parquet(data_dir / "qrels_test-00000-of-00001.parquet")

    # Build unique (qid, gold_doc) pairs
    qrel_full: Dict[str, Set[str]] = {}
    for qid, cid, sc in zip(qr_test["query-id"].astype(str), qr_test["corpus-id"].astype(str), qr_test["score"].astype(int)):
        if sc > 0 and qid in qt_map:
            qrel_full.setdefault(qid, set()).add(cid)

    all_qids = sorted(qrel_full.keys())
    all_qtexts = [qt_map[q] for q in all_qids]
    q_emb = encoder.encode(all_qtexts, is_query=True, cache_path=cache_dir / f"{cache_tag}_qall35k_{len(all_qids)}.npy", show_progress=True)

    import faiss  # type: ignore

    def _batched_hits(mat_d: np.ndarray, d_id_list: Sequence[str], tag: str) -> Dict:
        mat_d = np.ascontiguousarray(mat_d, dtype=np.float32)
        q_mat = np.ascontiguousarray(q_emb, dtype=np.float32)
        idx = faiss.IndexFlatIP(mat_d.shape[1])
        idx.add(mat_d)
        h1 = h5 = h10 = h20 = 0
        mrr10 = 0.0
        bs = 2048
        for s in range(0, len(all_qids), bs):
            _, ix = idx.search(q_mat[s : s + bs], 20)
            for bi, row_ix in enumerate(ix):
                qid = all_qids[s + bi]
                golds = qrel_full[qid]
                top_ids = [d_id_list[int(j)] for j in row_ix if int(j) >= 0]
                for rank, did in enumerate(top_ids, start=1):
                    if did in golds:
                        if rank == 1:
                            h1 += 1
                        if rank <= 5:
                            h5 += 1
                        if rank <= 10:
                            h10 += 1
                            mrr10 += 1.0 / rank
                        if rank <= 20:
                            h20 += 1
                        break
        n = max(len(all_qids), 1)
        return {
            "model": model_label,
            "corpus": tag,
            "n_queries": len(all_qids),
            "Hit@1": round(h1 / n, 4),
            "Hit@5": round(h5 / n, 4),
            "Hit@10": round(h10 / n, 4),
            "Hit@20": round(h20 / n, 4),
            "MRR@10": round(mrr10 / n, 4),
        }

    res_44k = _batched_hits(d_emb, doc_ids, f"Full {len(doc_ids):,} docs")
    res_8k = _batched_hits(d_emb[icisn_indices], icisn_doc_ids, f"ICISN Test {len(icisn_doc_ids):,} docs")
    print(f"  [35.8K Full-Test] {model_label:28s} | 8.9K Hit@1={res_8k['Hit@1']*100:.2f}% Hit@10={res_8k['Hit@10']*100:.2f}% | 44.6K Hit@1={res_44k['Hit@1']*100:.2f}%")
    return {"full_44k": res_44k, "icisn_8936": res_8k}


# ---------------------------------------------------------------------------
# Low-RAM Streaming Sparse Search for Huge External Corpora (e.g. 169K NQ-Tables)
# ---------------------------------------------------------------------------
def _streaming_bm25_and_bm25f_search(
    docs: Sequence[Tuple[str, str, str]],
    queries: Sequence[Tuple[str, str, str]],
    top_k: int = 100,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, List[Tuple[str, float]]]]:
    """Memory-lean (<1.8 GB RAM for 170K tables) exact BM25-Flat & 4-Zone BM25F search.

    Streams MarkdownDocumentParser over docs without retaining ParsedDocument objects or
    position occurrences in RAM, storing only compact integer postings for terms that appear
    in the evaluation queries (exact IDF over ALL N docs, mathematically identical scores!).
    """
    import math
    from collections import Counter, defaultdict
    from vn_table_ir.markdown_parser import MarkdownDocumentParser
    from vn_table_ir.vn_tokenizer import VietnameseTokenizer

    t0 = time.perf_counter()
    n_docs = len(docs)
    raw_tok = VietnameseTokenizer(use_compound_segmentation=False, use_equivalence_classes=False, remove_stopwords=True)
    str_tok = VietnameseTokenizer(use_compound_segmentation=True, use_equivalence_classes=True, remove_stopwords=True)
    parser = MarkdownDocumentParser(tokenizer=str_tok, enable_stub_forward_fill=True, enable_header_unit_inheritance=True)

    # Pre-tokenize queries so we ONLY store posting lists for query terms (<5,000 terms -> tiny RAM!)
    q_raw_toks: Dict[str, List[str]] = {}
    q_str_toks: Dict[str, List[str]] = {}
    q_raw_vocab: Set[str] = set()
    q_str_vocab: Set[str] = set()
    for qid, qtxt, _ in queries:
        rt = raw_tok.tokenize(qtxt)
        st = str_tok.tokenize(qtxt)
        q_raw_toks[qid] = rt
        q_str_toks[qid] = st
        q_raw_vocab.update(rt)
        q_str_vocab.update(st)

    pipe_re = re.compile(r"[|:]?-{2,}[|:]?|\|")
    doc_ids = [d[0] for d in docs]

    # Compact postings ONLY for query terms: term -> list of (doc_idx, tf) or (doc_idx, tf0, tf1, tf2, tf3)
    raw_post: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    str_post: Dict[str, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
    raw_dl = np.zeros(n_docs, dtype=np.int32)
    z_dl = np.zeros((n_docs, 4), dtype=np.int32)

    for i, (did, title, txt) in enumerate(docs):
        full = f"{title}\n{txt}" if title else txt
        rtoks = raw_tok.tokenize(pipe_re.sub(" ", full))
        raw_dl[i] = len(rtoks)
        rc = Counter(t for t in rtoks if t in q_raw_vocab)
        for t, tf in rc.items():
            raw_post[t].append((i, tf))

        pd_doc = parser.parse(did, i, txt, title)
        z_dl[i, 0] = pd_doc.zone_lengths.get(0, 0)
        z_dl[i, 1] = pd_doc.zone_lengths.get(1, 0)
        z_dl[i, 2] = pd_doc.zone_lengths.get(2, 0)
        z_dl[i, 3] = pd_doc.zone_lengths.get(3, 0)

        # Accumulate per-zone TFs only for query terms, then immediately discard pd_doc!
        ztf: Dict[str, List[int]] = {}
        for t in pd_doc.outside_tokens:
            if t in q_str_vocab:
                arr = ztf.setdefault(t, [0, 0, 0, 0])
                arr[0] += 1
        for tbl in pd_doc.tables:
            stub_s = set(tbl.stub_cols)
            for hc in tbl.header_cells:
                for t in hc.tokens:
                    if t in q_str_vocab:
                        arr = ztf.setdefault(t, [0, 0, 0, 0])
                        arr[1] += 1
            for row_cells in tbl.body_cells:
                for cell in row_cells:
                    zi = 2 if cell.col in stub_s else 3
                    for t in cell.tokens:
                        if t in q_str_vocab:
                            arr = ztf.setdefault(t, [0, 0, 0, 0])
                            arr[zi] += 1
        for t, arr in ztf.items():
            str_post[t].append((i, arr[0], arr[1], arr[2], arr[3]))

        if (i + 1) % 40000 == 0:
            print(f"    Stream-indexed {i + 1:,}/{n_docs:,} tables ({time.perf_counter()-t0:.1f}s)")

    avg_raw = max(float(raw_dl.mean()), 1.0)
    avg_z = np.maximum(z_dl.mean(axis=0), 1.0)

    # Exact BM25-Flat scoring
    k1_raw, b_raw = 0.9, 0.7
    sp_raw: Dict[str, List[Tuple[str, float]]] = {}
    for qid, _, _ in queries:
        scores: Dict[int, float] = defaultdict(float)
        for t in dict.fromkeys(q_raw_toks[qid]):
            pl = raw_post.get(t)
            if not pl:
                continue
            df = len(pl)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for didx, tf in pl:
                denom = tf + k1_raw * (1.0 - b_raw + b_raw * (raw_dl[didx] / avg_raw))
                scores[didx] += idf * (tf * (k1_raw + 1.0)) / max(denom, 1e-9)
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        sp_raw[qid] = [(doc_ids[didx], float(sc)) for didx, sc in top]

    # Exact 4-Zone BM25F scoring (zone weights 1.0, 2.5, 1.5, 1.0)
    k1_f = 1.5
    zw = (1.0, 2.5, 1.5, 1.0)
    zb = (0.75, 0.5, 0.5, 0.75)
    sp_bm25f: Dict[str, List[Tuple[str, float]]] = {}
    for qid, _, _ in queries:
        scores_f: Dict[int, float] = defaultdict(float)
        for t in dict.fromkeys(q_str_toks[qid]):
            pl = str_post.get(t)
            if not pl:
                continue
            df = len(pl)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for didx, tf0, tf1, tf2, tf3 in pl:
                pseudo_tf = 0.0
                for zi, tf_z in enumerate((tf0, tf1, tf2, tf3)):
                    if tf_z > 0:
                        norm_z = 1.0 - zb[zi] + zb[zi] * (z_dl[didx, zi] / avg_z[zi])
                        pseudo_tf += zw[zi] * (tf_z / max(norm_z, 1e-6))
                scores_f[didx] += idf * (pseudo_tf / (k1_f + pseudo_tf))
        top_f = sorted(scores_f.items(), key=lambda x: x[1], reverse=True)[:top_k]
        sp_bm25f[qid] = [(doc_ids[didx], float(sc)) for didx, sc in top_f]

    print(f"  [Streaming Low-RAM Sparse] Indexed & searched {n_docs:,} tables in {time.perf_counter()-t0:.1f}s")
    return sp_raw, sp_bm25f


# ---------------------------------------------------------------------------
# Multi-Benchmark Evaluator (FeTaQA TACL 2022 & Full NQ-Tables NAACL21/EMNLP25)
# ---------------------------------------------------------------------------
def run_external_benchmark_v4(
    bench,
    bge_max_length: int,
    bge_batch_size: int,
    rerank_batch_size: int,
    candidate_k: int,
    ada_max_chars: int,
    alpha_zs: float,
    beta_zs: float,
    row_selector: LearnedRowSelector,
    cache_dir: Path,
    bench_tag: str,
    lora_raw_dir: Optional[Path] = None,
    lora_learned_dir: Optional[Path] = None,
    eval_qwen3_reranker: bool = True,
) -> Dict:
    print(f"\n[External Benchmark] {bench.name}")
    doc_ids = [d[0] for d in bench.docs]
    doc_tuple_map = {d[0]: d for d in bench.docs}
    raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
    raw_texts = [raw_doc_map[did] for did in doc_ids]
    qids = [q[0] for q in bench.test_queries]
    qtexts = [q[1] for q in bench.test_queries]

    use_low_ram = len(bench.docs) > 20000

    # Sparse Stage 1
    sp_cache = cache_dir / f"{bench_tag}_sparse_{len(doc_ids)}_{len(qids)}.pkl"
    parsed_doc_map: Dict[str, ParsedDocument] = {}
    doc_int_map: Dict[str, int] = {}
    struct_idx = None
    qp_struct = None

    if sp_cache.exists():
        sp_raw, sp_pbm25f = pickle.loads(sp_cache.read_bytes())
        print(f"  [Cache HIT] Loaded sparse rankings from {sp_cache}")
    elif use_low_ram:
        sp_raw, sp_pbm25f = _streaming_bm25_and_bm25f_search(bench.docs, bench.test_queries, top_k=100)
        sp_cache.write_bytes(pickle.dumps((sp_raw, sp_pbm25f)))
    else:
        raw_idx, qp_raw, struct_idx, qp_struct, parsed_docs = build_sparse_structures(bench.docs, min_df=1)
        doc_int_map = {did: i for i, did in enumerate(doc_ids)}
        parsed_doc_map = {d.doc_id: d for d in parsed_docs}
        bm25_raw = BM25FlatRetriever(raw_idx, qp_raw, k1=0.9, b=0.7)
        p_bm25f = StructuredValueBM25FRetriever(
            struct_idx, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
            lam_phr=0.35, lam_row=0.0, lam_val=0.0,
            enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        )
        sp_raw = {qid: [(r.doc_id, float(r.score)) for r in bm25_raw.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
        sp_pbm25f = {qid: [(r.doc_id, float(r.score)) for r in p_bm25f.search(qt, top_k=100, query_id=qid)] for qid, qt, _ in bench.test_queries}
        sp_cache.write_bytes(pickle.dumps((sp_raw, sp_pbm25f)))

    # Dense Stage 1 (BGE-M3)
    bge = DenseBiEncoder("BAAI/bge-m3", pooling="cls", max_length=bge_max_length, batch_size=bge_batch_size)
    d_emb = bge.encode(raw_texts, is_query=False, cache_path=cache_dir / f"{bench_tag}_bge_d_{len(doc_ids)}_ml{bge_max_length}.npy")
    q_emb = bge.encode(qtexts, is_query=True, cache_path=cache_dir / f"{bench_tag}_bge_q_{len(qids)}_ml{bge_max_length}.npy")
    vidx = VectorIndexBenchmark(d_emb, doc_ids)
    sc, ix, _, _ = vidx.search_flat_exact(q_emb, top_k=100)
    dn_bge = vidx.to_ranked_lists(qids, sc, ix)
    del bge, d_emb, vidx, raw_texts
    _cleanup_gpu()

    hyb_alpha = 0.50 if bench_tag in ("fetaqa", "nqtables") else alpha_zs
    s1_hyb = {qid: convex_score_fusion(sp_pbm25f[qid], dn_bge[qid], alpha=hyb_alpha, top_k=100) for qid in qids}

    # Candidate-Only Coordinate Parsing for Low-RAM / Cache-Hit runs (parses only ~8-12K Stage-1 candidates!)
    if struct_idx is None or not parsed_doc_map:
        cand_set: Set[str] = set()
        for qid in qids:
            for did, _ in s1_hyb.get(qid, [])[:candidate_k]:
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

    # Exact XLM-R token length check on gold docs
    rr_zs = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=rerank_batch_size)
    gold_tok_lens: Dict[str, int] = {}
    for qid, qtxt, _ in bench.test_queries:
        gold_id = next(iter(bench.test_qrels[qid].keys()))
        t_ids = rr_zs.tokenizer(qtxt, raw_doc_map[gold_id], truncation=False, add_special_tokens=True)["input_ids"]
        gold_tok_lens[qid] = len(t_ids)
    long_qids = {q for q, L in gold_tok_lens.items() if L > 512}
    print(f"  [{bench_tag}] Gold exact XLM-R tokens: mean={np.mean(list(gold_tok_lens.values())):.1f} | >512 tok: {len(long_qids)}/{len(qids)}")

    rankings_map: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "BM25-Flat": sp_raw,
        "P-BM25F (+Phrase-IDF)": sp_pbm25f,
        f"Dense: bge-m3 ({bge_max_length})": dn_bge,
        f"Hybrid Convex (α={hyb_alpha:.2f})": s1_hyb,
    }
    eff_list: List[Dict] = []

    for mode, lbl in [
        ("raw", "BGE-Reranker-ZS (Raw Full MD)"),
        ("heur_adarow", "BGE-Reranker-ZS (Heuristic AdaRow-MD)"),
        ("learned_adarow", "BGE-Reranker-ZS (Learned-AdaRow-MD)"),
    ]:
        r_out, eff = run_stage2_rerank(
            rr_zs, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
            struct_idx, qp_struct, candidate_k, mode=mode, max_chars=ada_max_chars, row_selector=row_selector,
        )
        rankings_map[lbl] = r_out
        eff["model_name"] = lbl
        eff_list.append(eff)
        rankings_map[f"{lbl} + S1"] = {q: fuse_stage1_stage2_candidates(s1_hyb[q], r_out[q], candidate_k, beta_zs) for q in qids}

    del rr_zs
    _cleanup_gpu()

    # Backbone-Agnostic Test #2: Qwen3-Reranker-0.6B (Raw Full MD vs Learned-AdaRow-MD)
    if eval_qwen3_reranker:
        try:
            qrr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=max(rerank_batch_size // 2, 8))
            for mode, lbl in [
                ("raw", "Qwen3-Reranker-0.6B (Raw Full MD)"),
                ("learned_adarow", "Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
            ]:
                r_q, eff_q = run_stage2_rerank(
                    qrr, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map,
                    struct_idx, qp_struct, candidate_k, mode=mode, max_chars=ada_max_chars, row_selector=row_selector,
                )
                rankings_map[lbl] = r_q
                eff_q["model_name"] = lbl
                eff_list.append(eff_q)
            del qrr
            _cleanup_gpu()
        except Exception as exc:
            import traceback
            print(f"  [WARN] Qwen3-Reranker skipped on {bench_tag}: {exc}")
            traceback.print_exc()

    # Cross-Lingual Zero-Shot Transfer of GN-TRVN-Trained LoRA Rerankers
    if lora_raw_dir is not None and (lora_raw_dir / "config.json").exists():
        rr_lr = CrossEncoderReranker(str(lora_raw_dir), max_length=512, batch_size=rerank_batch_size)
        r_lr, _ = run_stage2_rerank(rr_lr, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, mode="raw", max_chars=ada_max_chars)
        rankings_map["Transfer GN-LoRA (Raw Full MD)"] = r_lr
        del rr_lr
        _cleanup_gpu()
    if lora_learned_dir is not None and (lora_learned_dir / "config.json").exists():
        rr_ll = CrossEncoderReranker(str(lora_learned_dir), max_length=512, batch_size=rerank_batch_size)
        r_ll, _ = run_stage2_rerank(rr_ll, s1_hyb, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_idx, qp_struct, candidate_k, mode="learned_adarow", max_chars=ada_max_chars, row_selector=row_selector)
        rankings_map["Transfer GN-LoRA (Learned-AdaRow-MD)"] = r_ll
        del rr_ll
        _cleanup_gpu()

    rows = []
    pq_map = {}
    for lbl, rdict in rankings_map.items():
        summ, pq, _ = eval_ranked_lists(lbl, rdict, bench.test_queries, bench.test_qrels, tau=0.95)
        # Also record exact Long >512 MAP right inside summary row
        long_m = float(np.mean([pq[q]["MAP"] for q in long_qids if q in pq])) if long_qids else 0.0
        summ["Long512_MAP"] = round(long_m, 4)
        rows.append(summ)
        pq_map[lbl] = pq
        print(f"  [{bench_tag:8s}] {lbl:44s} | MAP={summ['MAP']:.4f} | Long>512={summ['Long512_MAP']:.4f} | P@1={summ['P@1']:.4f} | R@10={summ['R@10']:.4f}")

    sigs = []
    for a_lbl, b_lbl in [
        ("BGE-Reranker-ZS (Learned-AdaRow-MD)", "BGE-Reranker-ZS (Raw Full MD)"),
        ("BGE-Reranker-ZS (Learned-AdaRow-MD)", "BGE-Reranker-ZS (Heuristic AdaRow-MD)"),
        ("Qwen3-Reranker-0.6B (Learned-AdaRow-MD)", "Qwen3-Reranker-0.6B (Raw Full MD)"),
        ("Transfer GN-LoRA (Learned-AdaRow-MD)", "Transfer GN-LoRA (Raw Full MD)"),
    ]:
        if a_lbl in pq_map and b_lbl in pq_map:
            sigs.append(sig_test_pair(a_lbl, pq_map[a_lbl], b_lbl, pq_map[b_lbl], subset_label="ALL"))
            if long_qids:
                sigs.append(sig_test_pair(a_lbl, pq_map[a_lbl], b_lbl, pq_map[b_lbl], qids_filter=long_qids, subset_label="LONG>512"))

    return {
        "benchmark": bench.name,
        "num_docs": len(bench.docs),
        "num_queries": len(bench.test_queries),
        "long_gt_512_count": len(long_qids),
        "efficiency": eff_list,
        "summary_table": rows,
        "significance_tests": sigs,
    }


# ---------------------------------------------------------------------------
# Q1 / Rank-A Publication Plots (fig11 & fig12, 300 DPI)
# ---------------------------------------------------------------------------
def plot_q1_figures(
    distill_meta: Dict,
    budget_rows: List[Dict],
    gn_summary: List[Dict],
    fetaqa_rep: Optional[Dict],
    nq_rep: Optional[Dict],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # fig11: Left = Learned Coordinate Feature Attribution (ΔKL); Right = Token-Budget Sensitivity Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    fi = distill_meta.get("feature_importance_delta_kl", {})
    if fi:
        items = sorted(fi.items(), key=lambda x: x[1], reverse=False)
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        bars = ax1.barh(names, vals, color="#0284C7", edgecolor="white")
        for b, v in zip(bars, vals):
            ax1.text(v + max(vals + [1e-4]) * 0.02, b.get_y() + b.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=8.0)
        ax1.set_xlabel("Permutation Feature Importance (ΔKL Loss)", fontweight="bold")
        ax1.set_xlim(0, max(vals + [0.01]) * 1.22)
        ax1.set_title(
            f"LearnedRowSelector Feature Attribution\n(Val Teacher Top-1={distill_meta.get('val_teacher_top1_agreement',0):.3f}, Top-3={distill_meta.get('val_teacher_top3_agreement',0):.3f})",
            fontweight="bold",
        )

    if budget_rows:
        bdf = pd.DataFrame(budget_rows)
        for variant, col, mk in [
            ("Raw MD (Head-Truncated)", "#64748B", "s"),
            ("Heuristic AdaRow-MD", "#0284C7", "o"),
            ("Learned-AdaRow-MD (Distilled)", "#E11D48", "^"),
        ]:
            sub = bdf[bdf["variant"] == variant].sort_values("max_chars")
            if not sub.empty:
                ax2.plot(sub["max_chars"], sub["Long512_MAP"], marker=mk, markersize=8, linewidth=2.3, color=col, label=variant)
                for _, r in sub.iterrows():
                    ax2.annotate(f"{r['Long512_MAP']:.3f}", (r["max_chars"], r["Long512_MAP"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color=col, fontweight="bold")
        ax2.set_xlabel("Reranker Character Budget (max_chars)", fontweight="bold")
        ax2.set_ylabel("MAP on Long Tables (>512 XLM-R Tokens)", fontweight="bold")
        ax2.set_title("Độ nhạy Ngân sách Token trên Bảng Dài (GN-TRVN, n=211)", fontweight="bold")
        ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig11_learned_row_distillation_and_budget.png", dpi=300)
    plt.close(fig)

    # fig12: Multi-Benchmark Long-Table Generalization (GN-TRVN + FeTaQA + NQ-Tables across BGE & Qwen3)
    panels = []
    gn_map = {r["Model"]: r for r in gn_summary}
    for back, raw_k, learn_k in [
        ("GN-TRVN\n(BGE-Reranker ZS)", "S1-ZS + BGE-Reranker-ZS (Raw Full MD)", "S1-ZS + BGE-Reranker-ZS (Learned-AdaRow-MD)"),
        ("GN-TRVN\n(Qwen3-0.6B ZS)", "S1-ZS + Qwen3-Reranker-0.6B (Raw Full MD)", "S1-ZS + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
    ]:
        if raw_k in gn_map and learn_k in gn_map:
            panels.append((back, gn_map[raw_k].get("Long512_MAP", gn_map[raw_k]["MAP"]), gn_map[learn_k].get("Long512_MAP", gn_map[learn_k]["MAP"])))

    for b_title, rep in [("FeTaQA", fetaqa_rep), ("NQ-Tables", nq_rep)]:
        if not rep:
            continue
        rm = {r["Model"]: r for r in rep["summary_table"]}
        for back, raw_k, learn_k in [
            (f"{b_title}\n(BGE-Reranker)", "BGE-Reranker-ZS (Raw Full MD)", "BGE-Reranker-ZS (Learned-AdaRow-MD)"),
            (f"{b_title}\n(Qwen3-0.6B)", "Qwen3-Reranker-0.6B (Raw Full MD)", "Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
            (f"{b_title}\n(GN-LoRA Transfer)", "Transfer GN-LoRA (Raw Full MD)", "Transfer GN-LoRA (Learned-AdaRow-MD)"),
        ]:
            if raw_k in rm and learn_k in rm:
                panels.append((back, rm[raw_k].get("Long512_MAP", rm[raw_k]["MAP"]), rm[learn_k].get("Long512_MAP", rm[learn_k]["MAP"])))

    if panels:
        fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=300)
        x = np.arange(len(panels))
        w = 0.36
        raw_vals = [p[1] for p in panels]
        lrn_vals = [p[2] for p in panels]
        b1 = ax.bar(x - w / 2, raw_vals, w, label="Raw Full MD (Head-Truncated)", color="#64748B", edgecolor="white")
        b2 = ax.bar(x + w / 2, lrn_vals, w, label="Learned-AdaRow-MD (Distilled)", color="#E11D48", edgecolor="white")
        for b, v in zip(b1, raw_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
        for b, v in zip(b2, lrn_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#BE123C")
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in panels], fontsize=8.5)
        ax.set_ylabel("MAP on Long Tables (>512 XLM-R Tokens)", fontweight="bold")
        ax.set_ylim(0, min(1.08, max(raw_vals + lrn_vals) + 0.14))
        ax.set_title("Khả năng Tổng quát hóa Xuyên Backbone (BGE & Qwen3) & Xuyên Ngữ liệu (GN-TRVN, FeTaQA, NQ-Tables)", fontweight="bold")
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig12_multibenchmark_qwen3_and_nqtables.png", dpi=300)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main Q1 / Rank-A Master Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run CoG-TabIR Q1/Rank-A Master Experiments.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gntrvn")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "gpu_main")
    parser.add_argument("--dev-queries", type=int, default=300)
    parser.add_argument("--test-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--ada-max-chars", type=int, default=1500)
    parser.add_argument("--bge-max-length", type=int, default=1024)
    parser.add_argument("--bge-batch-size", type=int, default=32)
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--distill-tables", type=int, default=1000)
    parser.add_argument("--lora-train-queries", type=int, default=1500)
    parser.add_argument("--lora-epochs", type=int, default=2)
    parser.add_argument("--lora-batch-size", type=int, default=8)
    parser.add_argument("--nq-max-corpus", type=int, default=0, help="0 = FULL 169,898 official NQ-Tables corpus_md")
    parser.add_argument("--nq-max-queries", type=int, default=0, help="0 = ALL official NQ-Tables test_queries")
    parser.add_argument("--skip-35k", action="store_true")
    parser.add_argument("--skip-qwen3", action="store_true")
    parser.add_argument("--skip-colbert", action="store_true")
    parser.add_argument("--skip-fetaqa", action="store_true")
    parser.add_argument("--skip-nqtables", action="store_true")
    parser.add_argument("--openvitabqa-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ml = args.bge_max_length
    gn_ckpt_path = out_dir / "gntrvn_v4_checkpoint.json"
    rs_path = out_dir / "learned_row_selector.json"
    lora_dirs: Dict[str, Path] = {
        "raw": out_dir / "lora_ckpts" / "lora_v4_raw",
        "heur_adarow": out_dir / "lora_ckpts" / "lora_v4_heur_ada",
        "learned_adarow": out_dir / "lora_ckpts" / "lora_v4_learned_ada",
        "learned_adarow_val": out_dir / "lora_ckpts" / "lora_v4_learned_val",
    }

    if gn_ckpt_path.exists() and rs_path.exists():
        print(f"=== [INSTANT RESUME] Found completed Pillar 1 & 2 checkpoints at {out_dir}! Skipping GN-TRVN! ===")
        row_selector = LearnedRowSelector.load(rs_path)
        gn_ck = json.loads(gn_ckpt_path.read_text(encoding="utf-8"))
        full_35k_checks = gn_ck.get("full_35k_checks", [])
        gn_summary = gn_ck.get("summary_table", [])
        icisn_summary = gn_ck.get("icisn_8936_table", [])
        budget_rows = gn_ck.get("budget_sensitivity", [])
        gn_sigs = gn_ck.get("significance_tests", [])
        best_alpha_zs = float(gn_ck.get("best_alpha_zs", 0.20))
        zs_betas = gn_ck.get("zs_betas", {"learned_adarow": 0.80})
    else:
        ensure_gntrvn_files(args.data_dir)
        bench = load_gntrvn_benchmark(
            raw_dir=args.data_dir,
            max_corpus_docs=None,
            n_dev_queries=args.dev_queries,
            n_test_queries=args.test_queries,
            seed=args.seed,
        )
        print(f"=== CoG-TabIR (Q1/Rank-A Suite): {bench.name} | Dev={len(bench.dev_queries)} | Test={len(bench.test_queries)} ===")

        qr_test_full = pd.read_parquet(args.data_dir / "qrels_test-00000-of-00001.parquet")
        icisn_test_doc_set: Set[str] = set(qr_test_full["corpus-id"].astype(str).unique())

        doc_ids = [d[0] for d in bench.docs]
        doc_int_map = {did: i for i, did in enumerate(doc_ids)}
        raw_doc_map = {did: (f"{title}\n{txt}".strip() if title else txt) for did, title, txt in bench.docs}
        raw_texts = [raw_doc_map[did] for did in doc_ids]
        icisn_indices = [i for i, did in enumerate(doc_ids) if did in icisn_test_doc_set]
        icisn_doc_ids = [doc_ids[i] for i in icisn_indices]

        dev_qids = [q[0] for q in bench.dev_queries]
        dev_qtexts = [q[1] for q in bench.dev_queries]
        test_qids = [q[0] for q in bench.test_queries]
        test_qtexts = [q[1] for q in bench.test_queries]

        # ------------------------------------------------------------------
        # STEP 1: Sparse Coordinate Index + Disjoint Train Triple Mining
        # ------------------------------------------------------------------
        print("\n[Pillar 1/4] Building Coordinate Index & Self-Distilling LearnedRowSelector...")
        raw_index, qp_raw, struct_index, qp_struct, parsed_docs = build_sparse_structures(bench.docs)
        parsed_doc_map = {d.doc_id: d for d in parsed_docs}

        bm25_raw = BM25FlatRetriever(raw_index, qp_raw, k1=0.9, b=0.7)
        p_bm25f = StructuredValueBM25FRetriever(
            struct_index, qp_struct, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0),
            lam_phr=0.35, lam_row=0.0, lam_val=0.0, enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150,
        )

        def _sp_cache(name: str, mdl, qlist):
            cp = cache_dir / f"{name}_{len(doc_ids)}.pkl"
            if cp.exists():
                return pickle.loads(cp.read_bytes())
            out = {q: [(r.doc_id, float(r.score)) for r in mdl.search(qt, top_k=100, query_id=q)] for q, qt, _ in qlist}
            cp.write_bytes(pickle.dumps(out))
            return out

        sp_raw_dev = _sp_cache("sp_raw_dev", bm25_raw, bench.dev_queries)
        sp_raw_test = _sp_cache("sp_raw_test", bm25_raw, bench.test_queries)
        sp_pbm25f_dev = _sp_cache("sp_pbm25f_dev", p_bm25f, bench.dev_queries)
        sp_pbm25f_test = _sp_cache("sp_pbm25f_test", p_bm25f, bench.test_queries)

        sp_icisn_cache = cache_dir / f"sp_icisn_{len(icisn_doc_ids)}.pkl"
        if sp_icisn_cache.exists():
            sp_raw_icisn, sp_pbm25f_icisn = pickle.loads(sp_icisn_cache.read_bytes())
        else:
            r_idx_b, qp_r_b, s_idx_b, qp_s_b, _ = build_sparse_structures([bench.docs[i] for i in icisn_indices])
            bm25_b = BM25FlatRetriever(r_idx_b, qp_r_b, k1=0.9, b=0.7)
            pbm25f_b = StructuredValueBM25FRetriever(s_idx_b, qp_s_b, k1=1.5, zone_weights=(1.0, 2.5, 1.5, 1.0), lam_phr=0.35, lam_row=0.0, lam_val=0.0, enable_phrase=True, enable_row=False, enable_value=False, candidate_k=150)
            sp_raw_icisn = {q: [(r.doc_id, float(r.score)) for r in bm25_b.search(qt, top_k=100, query_id=q)] for q, qt, _ in bench.test_queries}
            sp_pbm25f_icisn = {q: [(r.doc_id, float(r.score)) for r in pbm25f_b.search(qt, top_k=100, query_id=q)] for q, qt, _ in bench.test_queries}
            sp_icisn_cache.write_bytes(pickle.dumps((sp_raw_icisn, sp_pbm25f_icisn)))

        test_gold_docs = {d for rel in bench.test_qrels.values() for d in rel}
        dev_gold_docs = {d for rel in bench.dev_qrels.values() for d in rel}
        forbidden_docs = test_gold_docs | dev_gold_docs
        forbidden_qids = set(dev_qids) | set(test_qids)

        triples_cache = cache_dir / f"lora_triples_n{args.lora_train_queries}_s{args.seed}.pkl"
        if triples_cache.exists():
            mined_triples, used_train_docs, used_train_qids = pickle.loads(triples_cache.read_bytes())
            print(f"  [Cache HIT] Loaded {len(mined_triples)} disjoint train triples")
        else:
            q_df = pd.read_parquet(args.data_dir / "queries.parquet")
            qt_map = {str(i): str(t).strip() for i, t in zip(q_df["_id"], q_df["text"]) if isinstance(t, str)}
            qr_tr = pd.read_parquet(args.data_dir / "qrels_train.parquet")
            qr_rows = list(zip(qr_tr["query-id"].astype(str), qr_tr["corpus-id"].astype(str), qr_tr["score"].astype(int)))
            np.random.default_rng(args.seed).shuffle(qr_rows)
            mined_triples, used_train_docs, used_train_qids = [], set(), set()
            for qid, cid, sc in qr_rows:
                if qid in forbidden_qids or qid in used_train_qids or qid not in qt_map or cid not in parsed_doc_map or cid in forbidden_docs or sc <= 0:
                    continue
                qtxt = qt_map[qid]
                cands = [r.doc_id for r in p_bm25f.search(qtxt, top_k=15, query_id=qid) if r.doc_id != cid and r.doc_id in parsed_doc_map and r.doc_id not in forbidden_docs]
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

        assert len(used_train_docs & test_gold_docs) == 0, "LEAKAGE: Train docs overlap Test!"
        assert len(used_train_docs & dev_gold_docs) == 0, "LEAKAGE: Train docs overlap Dev!"
        assert len(used_train_qids & forbidden_qids) == 0, "LEAKAGE: Train qids overlap Dev/Test!"
        print(f"  [Zero-Leakage Assert PASS] {len(mined_triples)} train queries, {len(used_train_docs)} docs | Overlap=0")

        rr_teacher = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=args.rerank_batch_size)
        row_selector = distill_row_selector_from_teacher(
            teacher_reranker=rr_teacher,
            mined_triples=mined_triples,
            parsed_doc_map=parsed_doc_map,
            doc_int_map=doc_int_map,
            struct_index=struct_index,
            qp_struct=qp_struct,
            output_path=rs_path,
            max_tables=args.distill_tables,
            seed=args.seed,
        )

        gold_tok_lengths: Dict[str, int] = {}
        for qid, qtxt, _ in bench.test_queries:
            gold_id = next(iter(bench.test_qrels[qid].keys()))
            gold_tok_lengths[qid] = len(rr_teacher.tokenizer(qtxt, raw_doc_map[gold_id], truncation=False, add_special_tokens=True)["input_ids"])
        qids_long = {q for q, L in gold_tok_lengths.items() if L > 512}
        high_icf_qids = {
            qid for qid, qtxt, _ in bench.test_queries
            if any(struct_index.compute_value_icf(vc) >= 1.2 for vc in qp_struct.analyze(qtxt, query_id=qid).value_constraints)
        }
        print(f"  [GN-TRVN Subsets] Long >512 XLM-R tok: n={len(qids_long)} | High-ICF: n={len(high_icf_qids)}")
        del rr_teacher
        _cleanup_gpu()

        print("\n[Pillar 2/4] GN-TRVN SOTA Stage-1 (BGE-M3 3-Way, Qwen3-0.6B, GreenNode-VN & Full 35.8K Check)...")
        all_dev: Dict[str, Dict[str, List[Tuple[str, float]]]] = {"BM25-Flat (Raw, Tuned)": sp_raw_dev, "P-BM25F (+Phrase-IDF)": sp_pbm25f_dev}
        all_test: Dict[str, Dict[str, List[Tuple[str, float]]]] = {"BM25-Flat (Raw, Tuned)": sp_raw_test, "P-BM25F (+Phrase-IDF)": sp_pbm25f_test}
        icisn_test: Dict[str, Dict[str, List[Tuple[str, float]]]] = {"BM25-Flat (Raw, Tuned)": sp_raw_icisn, "P-BM25F (+Phrase-IDF)": sp_pbm25f_icisn}
        full_35k_checks: List[Dict] = []

        def _reg_dense(d_emb: np.ndarray, qd: np.ndarray, qt: np.ndarray, label: str):
            vidx = VectorIndexBenchmark(d_emb, doc_ids)
            sc_d, ix_d, _, _ = vidx.search_flat_exact(qd, top_k=100)
            sc_t, ix_t, _, _ = vidx.search_flat_exact(qt, top_k=100)
            rd = vidx.to_ranked_lists(dev_qids, sc_d, ix_d)
            rt = vidx.to_ranked_lists(test_qids, sc_t, ix_t)
            vidx_b = VectorIndexBenchmark(d_emb[icisn_indices], icisn_doc_ids)
            sc_b, ix_b, _, _ = vidx_b.search_flat_exact(qt, top_k=100)
            rb = vidx_b.to_ranked_lists(test_qids, sc_b, ix_b)
            all_dev[label], all_test[label], icisn_test[label] = rd, rt, rb
            return rd, rt, rb

        bge = BGEM3DenseLexicalEncoder("BAAI/bge-m3", max_length=ml, batch_size=args.bge_batch_size)
        bge_qd, bge_qd_lex = bge.encode_dense_and_lexical(dev_qtexts, cache_dir / f"bge_qdev_ml{ml}_{len(dev_qids)}.npy", cache_dir / f"bge_qdev_lex_ml{ml}_{len(dev_qids)}.npz")
        bge_qt, bge_qt_lex = bge.encode_dense_and_lexical(test_qtexts, cache_dir / f"bge_qtest_ml{ml}_{len(test_qids)}.npy", cache_dir / f"bge_qtest_lex_ml{ml}_{len(test_qids)}.npz")
        bge_d, bge_d_lex = bge.encode_dense_and_lexical(raw_texts, cache_dir / f"bge_docs_raw_ml{ml}_{len(doc_ids)}.npy", cache_dir / f"bge_docs_lex_ml{ml}_{len(doc_ids)}.npz")
        dn_bge_dev, dn_bge_test, dn_bge_icisn = _reg_dense(bge_d, bge_qd, bge_qt, f"Dense: bge-m3 Dense ({ml})")

        if not args.skip_35k:
            full_35k_checks.append(verify_full_35k_dense(args.data_dir, bge_d, doc_ids, icisn_indices, icisn_doc_ids, bge, "bge-m3 Dense (1024)", cache_dir, f"bge_ml{ml}"))
        del bge, bge_d
        _cleanup_gpu()

        lex_dev = search_lexical_csr(bge_qd_lex, bge_d_lex, dev_qids, doc_ids, top_k=100)
        lex_test = search_lexical_csr(bge_qt_lex, bge_d_lex, test_qids, doc_ids, top_k=100)
        lex_icisn = search_lexical_csr(bge_qt_lex, bge_d_lex[icisn_indices], test_qids, icisn_doc_ids, top_k=100)
        all_dev[f"Sparse: bge-m3 Lexical [ACL24] ({ml})"] = lex_dev
        all_test[f"Sparse: bge-m3 Lexical [ACL24] ({ml})"] = lex_test
        icisn_test[f"Sparse: bge-m3 Lexical [ACL24] ({ml})"] = lex_icisn

        alpha_nat, _, _ = calibrate_convex_alpha_on_dev(lex_dev, dn_bge_dev, bench.dev_qrels)
        bge_nat_dev = {q: convex_score_fusion(lex_dev[q], dn_bge_dev[q], alpha=alpha_nat, top_k=100) for q in dev_qids}
        bge_nat_test = {q: convex_score_fusion(lex_test[q], dn_bge_test[q], alpha=alpha_nat, top_k=100) for q in test_qids}
        bge_nat_icisn = {q: convex_score_fusion(lex_icisn[q], dn_bge_icisn[q], alpha=alpha_nat, top_k=100) for q in test_qids}
        all_dev["Hybrid: bge-m3 Dense+Lexical [ACL24]"] = bge_nat_dev
        all_test["Hybrid: bge-m3 Dense+Lexical [ACL24]"] = bge_nat_test
        icisn_test["Hybrid: bge-m3 Dense+Lexical [ACL24]"] = bge_nat_icisn
        del bge_d_lex, bge_qd_lex, bge_qt_lex

        if not args.skip_colbert:
            cb = BGEM3ColBERTScorer("BAAI/bge-m3", max_length=512, batch_size=args.bge_batch_size)
            cb_dev = cb.rerank_candidates(bge_nat_dev, bench.dev_queries, raw_doc_map, candidate_k=args.candidate_k)
            cb_test = cb.rerank_candidates(bge_nat_test, bench.test_queries, raw_doc_map, candidate_k=args.candidate_k)
            cb_icisn = cb.rerank_candidates(bge_nat_icisn, bench.test_queries, raw_doc_map, candidate_k=args.candidate_k)
            all_dev["Multi-Vec: bge-m3 ColBERT MaxSim [ACL24]"] = cb_dev
            all_test["Multi-Vec: bge-m3 ColBERT MaxSim [ACL24]"] = cb_test
            icisn_test["Multi-Vec: bge-m3 ColBERT MaxSim [ACL24]"] = cb_icisn

            beta_cb, _, _ = calibrate_stage2_beta_on_dev(bge_nat_dev, cb_dev, bench.dev_qrels, candidate_k=args.candidate_k)
            lbl_3w = "Hybrid: bge-m3 3-Way (D+L+ColBERT) [ACL24]"
            all_dev[lbl_3w] = {q: fuse_stage1_stage2_candidates(bge_nat_dev[q], cb_dev[q], args.candidate_k, beta_cb) for q in dev_qids}
            all_test[lbl_3w] = {q: fuse_stage1_stage2_candidates(bge_nat_test[q], cb_test[q], args.candidate_k, beta_cb) for q in test_qids}
            icisn_test[lbl_3w] = {q: fuse_stage1_stage2_candidates(bge_nat_icisn[q], cb_icisn[q], args.candidate_k, beta_cb) for q in test_qids}
            del cb
            _cleanup_gpu()

        gn_dev = gn_test = gn_icisn = None
        try:
            enc_gn = DenseBiEncoder("GreenNode/GreenNode-Embedding-Large-VN-V1", pooling="cls", max_length=ml, batch_size=args.bge_batch_size)
            gn_qd = enc_gn.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"gn_vn_v1_qdev_ml{ml}_{len(dev_qids)}.npy")
            gn_qt = enc_gn.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"gn_vn_v1_qtest_ml{ml}_{len(test_qids)}.npy")
            gn_d = enc_gn.encode(raw_texts, is_query=False, cache_path=cache_dir / f"gn_vn_v1_docs_raw_ml{ml}_{len(doc_ids)}.npy")
            gn_dev, gn_test, gn_icisn = _reg_dense(gn_d, gn_qd, gn_qt, f"Dense: GreenNode-VN-V1 [ICISN #1] ({ml})")
            if not args.skip_35k:
                full_35k_checks.append(verify_full_35k_dense(args.data_dir, gn_d, doc_ids, icisn_indices, icisn_doc_ids, enc_gn, "GreenNode-VN-V1 (1024)", cache_dir, f"gn_vn_v1_ml{ml}"))
            del enc_gn, gn_d
            _cleanup_gpu()
        except Exception as exc:
            print(f"  [WARN] GreenNode-VN-V1 skipped: {exc}")

        if not args.skip_qwen3:
            try:
                q3_emb = Qwen3BiEncoder("Qwen/Qwen3-Embedding-0.6B", max_length=ml, batch_size=args.bge_batch_size)
                q3_qd = q3_emb.encode(dev_qtexts, is_query=True, cache_path=cache_dir / f"qwen3_06b_qdev_ml{ml}_{len(dev_qids)}.npy")
                q3_qt = q3_emb.encode(test_qtexts, is_query=True, cache_path=cache_dir / f"qwen3_06b_qtest_ml{ml}_{len(test_qids)}.npy")
                q3_d = q3_emb.encode(raw_texts, is_query=False, cache_path=cache_dir / f"qwen3_06b_docs_ml{ml}_{len(doc_ids)}.npy")
                _reg_dense(q3_d, q3_qd, q3_qt, f"Dense: Qwen3-Embedding-0.6B [2025] ({ml})")
                del q3_emb, q3_d
                _cleanup_gpu()
            except Exception as exc:
                import traceback
                print(f"  [WARN] Qwen3-Embedding-0.6B skipped: {exc}")
                traceback.print_exc()

        best_alpha_zs, _, _ = calibrate_convex_alpha_on_dev(sp_pbm25f_dev, dn_bge_dev, bench.dev_qrels)
        s1_zs_dev = {q: convex_score_fusion(sp_pbm25f_dev[q], dn_bge_dev[q], alpha=best_alpha_zs, top_k=100) for q in dev_qids}
        s1_zs_test = {q: convex_score_fusion(sp_pbm25f_test[q], dn_bge_test[q], alpha=best_alpha_zs, top_k=100) for q in test_qids}
        s1_zs_icisn = {q: convex_score_fusion(sp_pbm25f_icisn[q], dn_bge_icisn[q], alpha=best_alpha_zs, top_k=100) for q in test_qids}
        all_dev[f"Hybrid Convex ZS (P-BM25F + bge-m3, α={best_alpha_zs:.2f})"] = s1_zs_dev
        all_test[f"Hybrid Convex ZS (P-BM25F + bge-m3, α={best_alpha_zs:.2f})"] = s1_zs_test
        icisn_test[f"Hybrid Convex ZS (P-BM25F + bge-m3, α={best_alpha_zs:.2f})"] = s1_zs_icisn

        s1_gn_dev = s1_gn_test = s1_gn_icisn = None
        if gn_dev is not None and gn_test is not None and gn_icisn is not None:
            best_alpha_gn, _, _ = calibrate_convex_alpha_on_dev(sp_pbm25f_dev, gn_dev, bench.dev_qrels)
            s1_gn_dev = {q: convex_score_fusion(sp_pbm25f_dev[q], gn_dev[q], alpha=best_alpha_gn, top_k=100) for q in dev_qids}
            s1_gn_test = {q: convex_score_fusion(sp_pbm25f_test[q], gn_test[q], alpha=best_alpha_gn, top_k=100) for q in test_qids}
            s1_gn_icisn = {q: convex_score_fusion(sp_pbm25f_icisn[q], gn_icisn[q], alpha=best_alpha_gn, top_k=100) for q in test_qids}
            all_dev[f"Hybrid Convex (P-BM25F + GreenNode-VN, α={best_alpha_gn:.2f})"] = s1_gn_dev
            all_test[f"Hybrid Convex (P-BM25F + GreenNode-VN, α={best_alpha_gn:.2f})"] = s1_gn_test
            icisn_test[f"Hybrid Convex (P-BM25F + GreenNode-VN, α={best_alpha_gn:.2f})"] = s1_gn_icisn

        print("\n[Pillar 2b/4] Stage-2 Zero-Shot (BGE & Qwen3-Reranker-0.6B) + Budget Sensitivity Curve...")
        rr_zs = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", max_length=512, batch_size=args.rerank_batch_size)
        zs_betas: Dict[str, float] = {}
        for mode, lbl, f_lbl in [
            ("raw", "S1-ZS + BGE-Reranker-ZS (Raw Full MD)", "ZS: BGE Raw Full MD + S1"),
            ("heur_adarow", "S1-ZS + BGE-Reranker-ZS (Heuristic AdaRow-MD)", "ZS: BGE Heuristic AdaRow + S1"),
            ("learned_adarow", "S1-ZS + BGE-Reranker-ZS (Learned-AdaRow-MD)", "CoG-TabIR ZS (Learned-AdaRow-MD + S1)"),
            ("learned_adarow_val", "S1-ZS + BGE-Reranker-ZS (Learned-AdaRow-MD+Val)", "CoG-TabIR ZS (Learned-AdaRow+Val + S1)"),
        ]:
            r_d, _ = run_stage2_rerank(rr_zs, s1_zs_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
            r_t, eff = run_stage2_rerank(rr_zs, s1_zs_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
            all_dev[lbl], all_test[lbl] = r_d, r_t
            b_o, _, _ = calibrate_stage2_beta_on_dev(s1_zs_dev, r_d, bench.dev_qrels, candidate_k=args.candidate_k)
            zs_betas[mode] = b_o
            all_dev[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_dev[q], r_d[q], args.candidate_k, b_o) for q in dev_qids}
            all_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_test[q], r_t[q], args.candidate_k, b_o) for q in test_qids}
            print(f"  {lbl:50s} | tok={eff['mean_tokens']:.1f} | ms/q={eff['ms_per_query']:.1f} | beta={b_o:.2f}")

        budget_rows: List[Dict] = []
        long_queries_only = [q for q in bench.test_queries if q[0] in qids_long]
        for b_chars in (750, 1100, 1500, 2000):
            for mode, v_lbl in [
                ("raw_trunc", "Raw MD (Head-Truncated)"),
                ("heur_adarow", "Heuristic AdaRow-MD"),
                ("learned_adarow", "Learned-AdaRow-MD (Distilled)"),
            ]:
                r_b, eff_b = run_stage2_rerank(
                    rr_zs, s1_zs_test, long_queries_only, raw_doc_map, parsed_doc_map, doc_int_map,
                    struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=b_chars, row_selector=row_selector,
                )
                summ_b, _, _ = eval_ranked_lists(v_lbl, r_b, long_queries_only, bench.test_qrels, tau=0.95)
                budget_rows.append({
                    "max_chars": b_chars,
                    "variant": v_lbl,
                    "mean_tokens": eff_b["mean_tokens"],
                    "Long512_MAP": summ_b["MAP"],
                    "Long512_P@1": summ_b["P@1"],
                })
                print(f"  [Budget={b_chars:4d}] {v_lbl:30s} | tok={eff_b['mean_tokens']:5.1f} | Long>512 MAP={summ_b['MAP']:.4f}")

        del rr_zs
        _cleanup_gpu()

        if not args.skip_qwen3:
            try:
                qrr = Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", max_length=512, batch_size=max(args.rerank_batch_size // 2, 8))
                for mode, lbl in [
                    ("raw", "S1-ZS + Qwen3-Reranker-0.6B (Raw Full MD)"),
                    ("heur_adarow", "S1-ZS + Qwen3-Reranker-0.6B (Heuristic AdaRow-MD)"),
                    ("learned_adarow", "S1-ZS + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)"),
                ]:
                    r_qd, _ = run_stage2_rerank(qrr, s1_zs_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                    r_qt, eff_q = run_stage2_rerank(qrr, s1_zs_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                    all_dev[lbl], all_test[lbl] = r_qd, r_qt
                    b_q, _, _ = calibrate_stage2_beta_on_dev(s1_zs_dev, r_qd, bench.dev_qrels, candidate_k=args.candidate_k)
                    f_qlbl = f"{lbl} + S1"
                    all_dev[f_qlbl] = {q: fuse_stage1_stage2_candidates(s1_zs_dev[q], r_qd[q], args.candidate_k, b_q) for q in dev_qids}
                    all_test[f_qlbl] = {q: fuse_stage1_stage2_candidates(s1_zs_test[q], r_qt[q], args.candidate_k, b_q) for q in test_qids}
                    print(f"  {lbl:50s} | tok={eff_q['mean_tokens']:.1f} | ms/q={eff_q['ms_per_query']:.1f} | beta={b_q:.2f}")
                del qrr
                _cleanup_gpu()
            except Exception as exc:
                import traceback
                print(f"  [WARN] Qwen3-Reranker-0.6B skipped on GN-TRVN: {exc}")
                traceback.print_exc()

        print("\n[Pillar 2c/4] Controlled Pure-PyTorch LoRA (Symmetric + S1 beta)...")
        lora_fused_lbls: Dict[str, str] = {}
        lora_betas: Dict[str, float] = {}
        plan_cache_tr: Dict[str, object] = {}

        for mode, lbl, f_lbl in [
            ("raw", "CoG-TabIR LoRA (Raw Full MD)", "CoG-TabIR LoRA (Raw Full MD + S1)"),
            ("heur_adarow", "CoG-TabIR LoRA (Heuristic AdaRow-MD)", "CoG-TabIR LoRA (Heuristic AdaRow-MD + S1)"),
            ("learned_adarow", "CoG-TabIR LoRA (Learned-AdaRow-MD)", "CoG-TabIR LoRA (Learned-AdaRow-MD + S1)"),
            ("learned_adarow_val", "CoG-TabIR LoRA (Learned-AdaRow-MD+Val)", "CoG-TabIR LoRA (Learned-AdaRow-MD+Val + S1)"),
        ]:
            tr_ex: List[Tuple[str, str, float]] = []
            for qid, qtxt, pos_id, neg_ids in mined_triples:
                tr_ex.append((qtxt, build_v4_evidence(pos_id, qtxt, qid, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector, plan_cache=plan_cache_tr), 1.0))
                for nid in neg_ids:
                    tr_ex.append((qtxt, build_v4_evidence(nid, qtxt, qid, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector, plan_cache=plan_cache_tr), 0.0))

            c_dir = lora_dirs[mode]
            l_rr = train_lora_reranker(
                base_model_name="BAAI/bge-reranker-v2-m3",
                train_examples=tr_ex,
                train_doc_ids=used_train_docs,
                test_doc_ids=test_gold_docs,
                output_dir=c_dir,
                epochs=args.lora_epochs,
                batch_size=args.lora_batch_size,
                grad_accum_steps=2,
                lr=1e-4,
                max_length=512,
                seed=args.seed,
                eval_batch_size=args.rerank_batch_size,
            )
            rd_l, _ = run_stage2_rerank(l_rr, s1_zs_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
            rt_l, eff_l = run_stage2_rerank(l_rr, s1_zs_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
            all_dev[lbl], all_test[lbl] = rd_l, rt_l
            bl, _, _ = calibrate_stage2_beta_on_dev(s1_zs_dev, rd_l, bench.dev_qrels, candidate_k=args.candidate_k)
            lora_betas[mode] = bl
            lora_fused_lbls[mode] = f_lbl
            all_dev[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_dev[q], rd_l[q], args.candidate_k, bl) for q in dev_qids}
            all_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_test[q], rt_l[q], args.candidate_k, bl) for q in test_qids}

            if mode == "learned_adarow":
                ri_l, _ = run_stage2_rerank(l_rr, s1_zs_icisn, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                icisn_test[f_lbl] = {q: fuse_stage1_stage2_candidates(s1_zs_icisn[q], ri_l[q], args.candidate_k, bl) for q in test_qids}
                if s1_gn_dev is not None and s1_gn_test is not None and s1_gn_icisn is not None:
                    gd, _ = run_stage2_rerank(l_rr, s1_gn_dev, bench.dev_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                    gt, _ = run_stage2_rerank(l_rr, s1_gn_test, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                    gi, _ = run_stage2_rerank(l_rr, s1_gn_icisn, bench.test_queries, raw_doc_map, parsed_doc_map, doc_int_map, struct_index, qp_struct, args.candidate_k, mode=mode, max_chars=args.ada_max_chars, row_selector=row_selector)
                    b_gn, _, _ = calibrate_stage2_beta_on_dev(s1_gn_dev, gd, bench.dev_qrels, candidate_k=args.candidate_k)
                    pk = "CoG-TabIR + GreenNode-VN S1 (LoRA Learned-AdaRow-MD)"
                    all_dev[pk] = {q: fuse_stage1_stage2_candidates(s1_gn_dev[q], gd[q], args.candidate_k, b_gn) for q in dev_qids}
                    all_test[pk] = {q: fuse_stage1_stage2_candidates(s1_gn_test[q], gt[q], args.candidate_k, b_gn) for q in test_qids}
                    icisn_test[pk] = {q: fuse_stage1_stage2_candidates(s1_gn_icisn[q], gi[q], args.candidate_k, b_gn) for q in test_qids}
            print(f"  {lbl:50s} | tok={eff_l['mean_tokens']:.1f} | beta={bl:.2f}")
            del l_rr
            _cleanup_gpu()

        gn_summary: List[Dict] = []
        pq_map: Dict[str, Dict[str, Dict[str, float]]] = {}
        for lbl in all_test:
            tau = calibrate_tau_ranked(all_dev[lbl], bench.dev_qrels)
            summ, pq, _ = eval_ranked_lists(lbl, all_test[lbl], bench.test_queries, bench.test_qrels, tau=tau)
            summ["Long512_MAP"] = round(float(np.mean([pq[q]["MAP"] for q in qids_long if q in pq])), 4) if qids_long else 0.0
            summ["HighICF_MAP"] = round(float(np.mean([pq[q]["MAP"] for q in high_icf_qids if q in pq])), 4) if high_icf_qids else 0.0
            gn_summary.append(summ)
            pq_map[lbl] = pq
            print(f"  [GN 44.6K] {lbl:52s} | MAP={summ['MAP']:.4f} | Long>512={summ['Long512_MAP']:.4f} | P@1={summ['P@1']:.4f} | NDCG@10={summ['NDCG@10']:.4f}")

        icisn_summary: List[Dict] = []
        for lbl in icisn_test:
            sb, _, _ = eval_ranked_lists(lbl, icisn_test[lbl], bench.test_queries, bench.test_qrels, tau=0.95)
            icisn_summary.append(sb)
            print(f"  [GN 8.9K ] {lbl:52s} | MAP={sb['MAP']:.4f} | Hit@1={sb['P@1']*100:5.2f}% | Hit@5={sb['R@5']*100:5.2f}% | Hit@10={sb['R@10']*100:5.2f}%")

        gn_sigs: List[Dict] = []
        prop = lora_fused_lbls["learned_adarow"]
        for base in [k for k in pq_map if k != prop]:
            gn_sigs.append(sig_test_pair(prop, pq_map[prop], base, pq_map[base], subset_label="ALL"))
        for a_k, b_k, qf, sl in [
            ("S1-ZS + BGE-Reranker-ZS (Learned-AdaRow-MD)", "S1-ZS + BGE-Reranker-ZS (Raw Full MD)", qids_long, "LONG>512"),
            ("S1-ZS + BGE-Reranker-ZS (Learned-AdaRow-MD)", "S1-ZS + BGE-Reranker-ZS (Heuristic AdaRow-MD)", qids_long, "LONG>512"),
            ("S1-ZS + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)", "S1-ZS + Qwen3-Reranker-0.6B (Raw Full MD)", None, "ALL"),
            ("S1-ZS + Qwen3-Reranker-0.6B (Learned-AdaRow-MD)", "S1-ZS + Qwen3-Reranker-0.6B (Raw Full MD)", qids_long, "LONG>512"),
            ("CoG-TabIR LoRA (Learned-AdaRow-MD + S1)", "CoG-TabIR LoRA (Raw Full MD + S1)", qids_long, "LONG>512"),
            ("CoG-TabIR LoRA (Learned-AdaRow-MD + S1)", "CoG-TabIR LoRA (Heuristic AdaRow-MD + S1)", None, "ALL"),
            ("CoG-TabIR LoRA (Learned-AdaRow-MD+Val + S1)", "CoG-TabIR LoRA (Learned-AdaRow-MD + S1)", high_icf_qids, "High-ICF"),
        ]:
            if a_k in pq_map and b_k in pq_map:
                gn_sigs.append(sig_test_pair(a_k, pq_map[a_k], b_k, pq_map[b_k], qids_filter=qf, subset_label=sl))

        gn_ckpt_path.write_text(
            json.dumps({
                "distillation": row_selector.metadata,
                "best_alpha_zs": best_alpha_zs,
                "zs_betas": zs_betas,
                "full_35k_checks": full_35k_checks,
                "summary_table": gn_summary,
                "icisn_8936_table": icisn_summary,
                "budget_sensitivity": budget_rows,
                "significance_tests": gn_sigs,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # CRITICAL RAM CLEANUP: free ~10 GB of GN-TRVN indexes & parsed docs before external benchmarks!
        del bench, raw_index, struct_index, parsed_docs, parsed_doc_map, raw_doc_map, raw_texts
        del all_dev, all_test, icisn_test, pq_map, mined_triples
        _cleanup_gpu()
        print("  [RAM Cleanup] Freed GN-TRVN structures cleanly before Pillar 3 & 4.")

    # ------------------------------------------------------------------
    # PILLAR 3: FeTaQA Zero-Shot Cross-Lingual (TACL 2022, 2,003 tables, 500 queries)
    # ------------------------------------------------------------------
    print("\n[Pillar 3/4] Cross-Lingual Zero-Shot Benchmark 2: FeTaQA (TACL 2022)...")
    fetaqa_path = out_dir / "fetaqa_v4_report.json"
    fetaqa_rep = None
    if fetaqa_path.exists():
        print(f"  [Cache HIT] Loaded completed FeTaQA report from {fetaqa_path}")
        fetaqa_rep = json.loads(fetaqa_path.read_text(encoding="utf-8"))
    elif not args.skip_fetaqa:
        try:
            fq_bench = load_fetaqa_benchmark(max_test_queries=500, seed=args.seed)
            fetaqa_rep = run_external_benchmark_v4(
                fq_bench, ml, args.bge_batch_size, args.rerank_batch_size, args.candidate_k,
                args.ada_max_chars, best_alpha_zs, zs_betas.get("learned_adarow", 0.80), row_selector,
                cache_dir, "fetaqa", lora_raw_dir=lora_dirs.get("raw"), lora_learned_dir=lora_dirs.get("learned_adarow"),
                eval_qwen3_reranker=(not args.skip_qwen3),
            )
            fetaqa_path.write_text(json.dumps(fetaqa_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            del fq_bench
            _cleanup_gpu()
        except Exception as exc:
            print(f"  [WARN] FeTaQA skipped: {exc}")

    # ------------------------------------------------------------------
    # PILLAR 4: Full Official NQ-Tables (NAACL 2021 / EMNLP 2025 — 169,898 tables, Low-RAM!)
    # ------------------------------------------------------------------
    print("\n[Pillar 4/4] Full Official Long-Table Benchmark 3: NQ-Tables (Streaming Low-RAM < 4.5 GB)...")
    nq_path = out_dir / "nqtables_v4_report.json"
    nq_rep = None
    if nq_path.exists():
        print(f"  [Cache HIT] Loaded completed NQ-Tables report from {nq_path}")
        nq_rep = json.loads(nq_path.read_text(encoding="utf-8"))
    elif not args.skip_nqtables:
        try:
            nq_bench = load_nqtables_benchmark(max_corpus_docs=args.nq_max_corpus, max_test_queries=args.nq_max_queries, seed=args.seed)
            nq_rep = run_external_benchmark_v4(
                nq_bench, 512, max(args.bge_batch_size * 2, 64), args.rerank_batch_size, args.candidate_k,
                args.ada_max_chars, best_alpha_zs, zs_betas.get("learned_adarow", 0.80), row_selector,
                cache_dir, "nqtables", lora_raw_dir=lora_dirs.get("raw"), lora_learned_dir=lora_dirs.get("learned_adarow"),
                eval_qwen3_reranker=(not args.skip_qwen3),
            )
            nq_path.write_text(json.dumps(nq_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            del nq_bench
            _cleanup_gpu()
        except Exception as exc:
            print(f"  [WARN] NQ-Tables skipped: {exc}")

    # Optional Open-ViTabQA if present
    ov_rep = None
    if args.openvitabqa_dir is not None and args.openvitabqa_dir.exists():
        try:
            ov_bench = load_open_vitabqa_benchmark(args.openvitabqa_dir, max_test_queries=500, seed=args.seed)
            ov_rep = run_external_benchmark_v4(
                ov_bench, ml, args.bge_batch_size, args.rerank_batch_size, args.candidate_k,
                args.ada_max_chars, best_alpha_zs, zs_betas["learned_adarow"], row_selector,
                cache_dir, "openvitabqa", lora_raw_dir=lora_dirs.get("raw"), lora_learned_dir=lora_dirs.get("learned_adarow"),
                eval_qwen3_reranker=(not args.skip_qwen3),
            )
        except Exception as exc:
            print(f"  [WARN] Open-ViTabQA skipped: {exc}")

    # Export CSVs, Master JSON, 300-DPI Q1 Figures & Downloadable Bundle
    pd.DataFrame(gn_summary).to_csv(out_dir / "gntrvn_44k_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(icisn_summary).to_csv(out_dir / "gntrvn_icisn_8936_metrics.csv", index=False, encoding="utf-8-sig")
    plot_q1_figures(row_selector.metadata, budget_rows, gn_summary, fetaqa_rep, nq_rep, fig_dir)

    master = {
        "suite_version": "v4_q1_learned_adarow",
        "seed": args.seed,
        "candidate_k": args.candidate_k,
        "ada_max_chars": args.ada_max_chars,
        "learned_row_selector": row_selector.metadata,
        "full_35k_population_verification": full_35k_checks,
        "gntrvn_44k_summary": gn_summary,
        "gntrvn_icisn_8936_summary": icisn_summary,
        "budget_sensitivity": budget_rows,
        "gntrvn_significance_tests": gn_sigs,
        "fetaqa_zero_shot": fetaqa_rep,
        "nqtables_official": nq_rep,
        "open_vitabqa_zero_shot": ov_rep,
    }
    (out_dir / "cog_tabir_master_report.json").write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle = out_dir / "kaggle_v4_q1_results_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in [
            out_dir / "cog_tabir_master_report.json",
            out_dir / "learned_row_selector.json",
            out_dir / "gntrvn_44k_metrics.csv",
            out_dir / "gntrvn_icisn_8936_metrics.csv",
            *sorted(fig_dir.glob("fig*.png")),
        ]:
            if fp.exists():
                zf.write(fp, fp.relative_to(out_dir).as_posix())
    print(f"\n=== DONE Q1/Rank-A SUITE! Download bundle: {bundle} ({bundle.stat().st_size / 1024:.1f} KB) ===")


if __name__ == "__main__":
    main()
