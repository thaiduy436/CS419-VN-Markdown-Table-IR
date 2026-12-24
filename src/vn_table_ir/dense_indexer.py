"""Native PyTorch + Transformers Dense Bi-Encoder, FAISS (Flat/IVF/HNSW) & Cross-Encoder Reranker.

Designed specifically for zero-dependency-friction Kaggle GPU execution (T4 / T4x2):
  - NO FlagEmbedding dependency (uses official Hugging Face transformers + torch directly).
  - Automatic FP16 autocast on CUDA and multi-GPU nn.DataParallel when >1 GPU is available.
  - Persistent .npy embedding caching for instant resume.
  - CS419 Section 4 Vector Index Study: FAISS IndexFlatIP vs IndexIVFFlat vs IndexHNSWFlat
    (with graceful exact PyTorch matrix-multiply fallback if faiss is unavailable).
  - Optional PEFT LoRA fine-tuning helper for CrossEncoderReranker with strict
    train/test document-disjoint verification assertion.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def _import_torch_transformers():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    return torch, F, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class DenseBiEncoder:
    """FP16 multi-GPU Bi-Encoder supporting CLS pooling (bge-m3) and Mean pooling (e5 / halong)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        pooling: str = "cls",
        query_prefix: str = "",
        doc_prefix: str = "",
        max_length: int = 512,
        batch_size: int = 64,
        device: Optional[str] = None,
    ) -> None:
        torch, F, AutoModel, _, AutoTokenizer = _import_torch_transformers()
        self._torch = torch
        self._F = F
        self.model_name = model_name
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.max_length = max_length
        self.batch_size = batch_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModel.from_pretrained(model_name)
        if self.device.type == "cuda":
            base_model = base_model.half()
        base_model.to(self.device)
        base_model.eval()

        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        if self.num_gpus > 1:
            self.model = torch.nn.DataParallel(base_model)
        else:
            self.model = base_model

    def _pool(self, last_hidden_state, attention_mask):
        if self.pooling == "cls":
            return last_hidden_state[:, 0]
        mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = (last_hidden_state.float() * mask_exp).sum(dim=1)
        denom = mask_exp.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def encode(
        self,
        texts: Sequence[str],
        is_query: bool = False,
        cache_path: Optional[Path] = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings with optional .npy cache."""
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            if len(arr) == len(texts):
                if show_progress:
                    print(f"  [Cache HIT] Loaded embeddings {arr.shape} from {cache_path}")
                return arr

        prefix = self.query_prefix if is_query else self.doc_prefix
        prep = [prefix + t for t in texts]
        n = len(prep)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size

        # Sort by character length so dynamic padding avoids padding short docs to max_length.
        # Restored to exact original order afterwards (mathematically identical, 2-3x faster at 1024 tok).
        order = sorted(range(n), key=lambda idx: len(prep[idx]))
        prep_sorted = [prep[idx] for idx in order]

        t0 = time.perf_counter()
        all_vecs: List[np.ndarray] = []
        torch = self._torch
        F = self._F

        with torch.no_grad():
            for start in range(0, n, bs):
                batch = prep_sorted[start : start + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    out = self.model(**enc)
                    pooled = self._pool(out.last_hidden_state, enc["attention_mask"])
                normed = F.normalize(pooled.float(), p=2, dim=1)
                all_vecs.append(normed.cpu().numpy().astype(np.float32))

                done = min(start + bs, n)
                if show_progress and (done % max(bs * 20, 1) == 0 or done == n):
                    elapsed = time.perf_counter() - t0
                    rate = done / max(elapsed, 1e-6)
                    print(f"    Encoded {done:,}/{n:,} ({rate:.1f} txt/s, {elapsed:.1f}s)")

        mat_sorted = np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float32)
        mat = np.empty_like(mat_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            mat[orig_idx] = mat_sorted[sorted_pos]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, mat)
        return mat


class BGEM3DenseLexicalEncoder(DenseBiEncoder):
    """Native PyTorch BGE-M3 encoder producing BOTH Dense CLS & Learned Sparse Lexical weights.

    Loads official `sparse_linear.pt` directly from `BAAI/bge-m3` via huggingface_hub
    (Chen et al., ACL 2024) with ZERO FlagEmbedding dependency:
        w_lex(t) = ReLU(Linear_{1024->1}(h_t)), max-pooled per vocab token ID.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        max_length: int = 1024,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            pooling="cls",
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
        from huggingface_hub import hf_hub_download

        torch = self._torch
        sp_file = hf_hub_download(repo_id=model_name, filename="sparse_linear.pt")
        try:
            sd = torch.load(sp_file, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(sp_file, map_location="cpu")

        in_dim = int(sd["weight"].shape[1])
        self.sparse_linear = torch.nn.Linear(in_dim, 1)
        self.sparse_linear.load_state_dict(sd)
        self.sparse_linear.to(self.device)
        self.sparse_linear.eval()

        self.vocab_size = int(getattr(self.tokenizer, "vocab_size", 250002)) + 16
        self.special_ids = {
            int(x)
            for x in (
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if x is not None
        }

    def encode_dense_and_lexical(
        self,
        texts: Sequence[str],
        dense_cache: Optional[Path] = None,
        lexical_cache: Optional[Path] = None,
        show_progress: bool = True,
    ):
        """Return (dense_float32_ndarray, lexical_scipy_csr_matrix) in a single forward pass."""
        from scipy import sparse as sp

        if (
            dense_cache is not None
            and dense_cache.exists()
            and lexical_cache is not None
            and lexical_cache.exists()
        ):
            d_mat = np.load(dense_cache)
            l_mat = sp.load_npz(lexical_cache)
            if len(d_mat) == len(texts) and l_mat.shape[0] == len(texts):
                if show_progress:
                    print(f"  [Cache HIT] Loaded BGE-M3 dense {d_mat.shape} + lexical {l_mat.shape}")
                return d_mat, l_mat

        n = len(texts)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        prep_sorted = [texts[idx] for idx in order]

        torch = self._torch
        F = self._F
        t0 = time.perf_counter()

        all_dense: List[np.ndarray] = []
        row_dicts: List[Optional[Dict[int, float]]] = [None] * n

        with torch.no_grad():
            for start in range(0, n, bs):
                batch_idx = order[start : start + bs]
                batch = prep_sorted[start : start + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids_cpu = enc["input_ids"].numpy()
                attn_cpu = enc["attention_mask"].numpy()
                enc_dev = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    out = self.model(**enc_dev)
                    hidden = out.last_hidden_state

                dense_vec = F.normalize(hidden[:, 0].float(), p=2, dim=1)
                all_dense.append(dense_vec.cpu().numpy().astype(np.float32))

                lex_w = torch.relu(self.sparse_linear(hidden.float())).reshape(hidden.shape[0], hidden.shape[1]).cpu().numpy()
                for bi, orig_idx in enumerate(batch_idx):
                    tok_map: Dict[int, float] = {}
                    ids_row = input_ids_cpu[bi]
                    mask_row = attn_cpu[bi]
                    w_row = lex_w[bi]
                    for tid, m_val, w_val in zip(ids_row, mask_row, w_row):
                        if m_val == 0 or w_val <= 1e-4:
                            continue
                        tid_int = int(tid)
                        if tid_int in self.special_ids:
                            continue
                        prev = tok_map.get(tid_int, 0.0)
                        if float(w_val) > prev:
                            tok_map[tid_int] = float(w_val)
                    row_dicts[orig_idx] = tok_map

                done = min(start + bs, n)
                if show_progress and (done % max(bs * 20, 1) == 0 or done == n):
                    elapsed = time.perf_counter() - t0
                    print(f"    BGE-M3 Dense+Lexical {done:,}/{n:,} ({done/max(elapsed,1e-6):.1f} txt/s, {elapsed:.1f}s)")

        mat_sorted = np.vstack(all_dense) if all_dense else np.zeros((0, 1), dtype=np.float32)
        dense_mat = np.empty_like(mat_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            dense_mat[orig_idx] = mat_sorted[sorted_pos]

        # Build CSR matrix in exact original doc order
        indptr = [0]
        indices: List[int] = []
        data: List[float] = []
        for rd in row_dicts:
            if rd:
                for tid_int, w_val in rd.items():
                    indices.append(tid_int)
                    data.append(w_val)
            indptr.append(len(indices))
        lex_csr = sp.csr_matrix(
            (np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
            shape=(n, self.vocab_size),
        )

        if dense_cache is not None:
            dense_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(dense_cache, dense_mat)
        if lexical_cache is not None:
            lexical_cache.parent.mkdir(parents=True, exist_ok=True)
            sp.save_npz(lexical_cache, lex_csr)
        return dense_mat, lex_csr


def search_lexical_csr(
    q_csr,
    d_csr,
    qids: Sequence[str],
    doc_ids: Sequence[str],
    top_k: int = 100,
    chunk_size: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    """Exact inner-product search over BGE-M3 learned lexical CSR matrices."""
    out: Dict[str, List[Tuple[str, float]]] = {}
    d_t = d_csr.T.tocsc()
    k = min(top_k, len(doc_ids))
    for start in range(0, len(qids), chunk_size):
        end = min(start + chunk_size, len(qids))
        sims = (q_csr[start:end] @ d_t).toarray()
        for bi, qid in enumerate(qids[start:end]):
            row = sims[bi]
            if k < len(row):
                top_ix = np.argpartition(row, -k)[-k:]
                top_ix = top_ix[np.argsort(row[top_ix])[::-1]]
            else:
                top_ix = np.argsort(row)[::-1]
            out[qid] = [(doc_ids[int(ix)], float(row[int(ix)])) for ix in top_ix if row[int(ix)] > 0.0]
    return out


class VectorIndexBenchmark:
    """Benchmark FAISS Exact (FlatIP) vs Inverted File (IVFFlat) vs Graph (HNSWFlat).

    Provides CS419 Section 4 IVF-vs-HNSW latency, memory, build-time, and Recall@10 tradeoffs.
    Falls back cleanly to exact PyTorch/NumPy inner product if faiss-cpu is not installed.
    """

    def __init__(self, doc_embeddings: np.ndarray, doc_ids: Sequence[str]) -> None:
        self.doc_embeddings = np.ascontiguousarray(doc_embeddings, dtype=np.float32)
        self.doc_ids = list(doc_ids)
        self.num_docs, self.dim = self.doc_embeddings.shape
        try:
            import faiss  # type: ignore

            self._faiss = faiss
        except ImportError:
            self._faiss = None

    def search_flat_exact(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Exact Inner Product search (cosine similarity on L2-normalized vectors)."""
        q_mat = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        k = min(top_k, self.num_docs)

        if self._faiss is not None:
            index = self._faiss.IndexFlatIP(self.dim)
            index.add(self.doc_embeddings)
            lats = []
            all_scores = np.zeros((len(q_mat), k), dtype=np.float32)
            all_idx = np.zeros((len(q_mat), k), dtype=np.int64)
            for i in range(len(q_mat)):
                t0 = time.perf_counter()
                sc, ix = index.search(q_mat[i : i + 1], k)
                lats.append((time.perf_counter() - t0) * 1000.0)
                all_scores[i] = sc[0]
                all_idx[i] = ix[0]
            return all_scores, all_idx, float(np.mean(lats)), float(np.percentile(lats, 95))

        # Exact NumPy fallback
        lats = []
        all_scores = np.zeros((len(q_mat), k), dtype=np.float32)
        all_idx = np.zeros((len(q_mat), k), dtype=np.int64)
        for i in range(len(q_mat)):
            t0 = time.perf_counter()
            sims = self.doc_embeddings @ q_mat[i]
            top_ix = np.argpartition(sims, -k)[-k:]
            top_ix = top_ix[np.argsort(sims[top_ix])[::-1]]
            lats.append((time.perf_counter() - t0) * 1000.0)
            all_scores[i] = sims[top_ix]
            all_idx[i] = top_ix
        return all_scores, all_idx, float(np.mean(lats)), float(np.percentile(lats, 95))

    def to_ranked_lists(
        self,
        qids: Sequence[str],
        scores: np.ndarray,
        indices: np.ndarray,
    ) -> Dict[str, List[Tuple[str, float]]]:
        out: Dict[str, List[Tuple[str, float]]] = {}
        for i, qid in enumerate(qids):
            out[qid] = [
                (self.doc_ids[int(ix)], float(sc))
                for sc, ix in zip(scores[i], indices[i])
                if int(ix) >= 0
            ]
        return out

    def run_ivf_vs_hnsw_benchmark(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
        nlist: int = 256,
        nprobes: Sequence[int] = (4, 8, 16, 32),
        hnsw_m: int = 32,
        ef_construction: int = 128,
        ef_searches: Sequence[int] = (32, 64, 128),
    ) -> List[Dict]:
        """Measure build time, memory (MB), Mean/P95 ms, and Recall@10 vs FlatIP exact."""
        q_mat = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        k = min(top_k, self.num_docs)
        vec_mem_mb = round(self.doc_embeddings.nbytes / (1024 * 1024), 2)

        _, exact_idx, flat_mean_ms, flat_p95_ms = self.search_flat_exact(q_mat, top_k=k)
        rows: List[Dict] = [
            {
                "index_type": "IndexFlatIP (Exact)",
                "param": "-",
                "build_time_sec": 0.0,
                "memory_mb_est": vec_mem_mb,
                "mean_ms": round(flat_mean_ms, 3),
                "p95_ms": round(flat_p95_ms, 3),
                "recall_at_10_vs_flat": 1.0,
            }
        ]
        if self._faiss is None:
            print("  [WARN] faiss not installed; skipping IVF/HNSW ANN comparison.")
            return rows

        faiss = self._faiss

        def _recall_vs_flat(approx_idx: np.ndarray) -> float:
            hits = []
            for row_a, row_e in zip(approx_idx, exact_idx):
                e_set = set(int(x) for x in row_e if x >= 0)
                a_set = set(int(x) for x in row_a if x >= 0)
                hits.append(len(e_set & a_set) / max(len(e_set), 1))
            return round(float(np.mean(hits)), 4)

        # 1. IndexIVFFlat (Clustering / Inverted File)
        eff_nlist = max(16, min(nlist, self.num_docs // 39))
        quantizer = faiss.IndexFlatIP(self.dim)
        ivf = faiss.IndexIVFFlat(quantizer, self.dim, eff_nlist, faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        ivf.train(self.doc_embeddings)
        ivf.add(self.doc_embeddings)
        ivf_build_s = round(time.perf_counter() - t0, 2)
        ivf_mem_mb = round((self.doc_embeddings.nbytes + eff_nlist * self.dim * 4 + self.num_docs * 8) / (1024 * 1024), 2)

        for np_val in nprobes:
            if np_val > eff_nlist:
                continue
            ivf.nprobe = np_val
            lats = []
            approx_ix = np.zeros((len(q_mat), k), dtype=np.int64)
            for i in range(len(q_mat)):
                t1 = time.perf_counter()
                _, ix = ivf.search(q_mat[i : i + 1], k)
                lats.append((time.perf_counter() - t1) * 1000.0)
                approx_ix[i] = ix[0]
            rows.append(
                {
                    "index_type": "IndexIVFFlat",
                    "param": f"nlist={eff_nlist}, nprobe={np_val}",
                    "build_time_sec": ivf_build_s,
                    "memory_mb_est": ivf_mem_mb,
                    "mean_ms": round(float(np.mean(lats)), 3),
                    "p95_ms": round(float(np.percentile(lats, 95)), 3),
                    "recall_at_10_vs_flat": _recall_vs_flat(approx_ix),
                }
            )

        # 2. IndexHNSWFlat (Hierarchical Navigable Small World Graph)
        hnsw = faiss.IndexHNSWFlat(self.dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = ef_construction
        t0 = time.perf_counter()
        hnsw.add(self.doc_embeddings)
        hnsw_build_s = round(time.perf_counter() - t0, 2)
        # Rough graph edge overhead ~ M * 2 * 4 bytes per node
        hnsw_mem_mb = round((self.doc_embeddings.nbytes + self.num_docs * hnsw_m * 8) / (1024 * 1024), 2)

        for efs in ef_searches:
            hnsw.hnsw.efSearch = efs
            lats = []
            approx_ix = np.zeros((len(q_mat), k), dtype=np.int64)
            for i in range(len(q_mat)):
                t1 = time.perf_counter()
                _, ix = hnsw.search(q_mat[i : i + 1], k)
                lats.append((time.perf_counter() - t1) * 1000.0)
                approx_ix[i] = ix[0]
            rows.append(
                {
                    "index_type": "IndexHNSWFlat",
                    "param": f"M={hnsw_m}, efSearch={efs}",
                    "build_time_sec": hnsw_build_s,
                    "memory_mb_est": hnsw_mem_mb,
                    "mean_ms": round(float(np.mean(lats)), 3),
                    "p95_ms": round(float(np.percentile(lats, 95)), 3),
                    "recall_at_10_vs_flat": _recall_vs_flat(approx_ix),
                }
            )

        return rows


class CrossEncoderReranker:
    """Unified FP16 Cross-Encoder scoring f_theta(query, evidence) for CoG-TabIR Stage 2."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        torch, _, _, AutoModelForSequenceClassification, AutoTokenizer = _import_torch_transformers()
        self._torch = torch
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if self.device.type == "cuda":
            base_model = base_model.half()
        base_model.to(self.device)
        base_model.eval()

        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        if self.num_gpus > 1:
            self.model = torch.nn.DataParallel(base_model)
        else:
            self.model = base_model

    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> Tuple[List[float], Dict[str, float]]:
        """Score (query, evidence) pairs in length-sorted batches with exact token & latency telemetry."""
        if not pairs:
            return [], {"mean_tokens": 0.0, "total_ms": 0.0, "ms_per_pair": 0.0}

        torch = self._torch
        n = len(pairs)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        order = sorted(range(n), key=lambda idx: len(pairs[idx][0]) + len(pairs[idx][1]))
        sorted_scores: List[float] = []
        total_tokens = 0
        t0 = time.perf_counter()

        with torch.no_grad():
            for start in range(0, n, bs):
                batch_idx = order[start : start + bs]
                qs = [pairs[i][0] for i in batch_idx]
                ds = [pairs[i][1] for i in batch_idx]
                enc = self.tokenizer(
                    qs,
                    ds,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                total_tokens += int(enc["attention_mask"].sum().item())
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    logits = self.model(**enc).logits.reshape(-1)
                sorted_scores.extend(logits.float().cpu().tolist())

        scores = [0.0] * n
        for sorted_pos, orig_idx in enumerate(order):
            scores[orig_idx] = sorted_scores[sorted_pos]

        total_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "mean_tokens": round(total_tokens / max(n, 1), 2),
            "total_ms": round(total_ms, 2),
            "ms_per_pair": round(total_ms / max(n, 1), 3),
        }
        return scores, stats


def _inject_pure_pytorch_lora(
    model,
    target_suffixes: Tuple[str, ...] = ("query", "key", "value"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
):
    """Inject pure-PyTorch LoRA (Hu et al., ICLR 2022) into matching nn.Linear layers.

    Avoids peft/torchao version conflicts (e.g. Kaggle torchao 0.10.0 vs peft >= 0.17)
    while remaining 100% mathematically identical to standard LoRA + SEQ_CLS classifier tuning.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear) -> None:
            super().__init__()
            self.base = base
            self.r = r
            self.scaling = float(alpha) / float(r)
            self.dropout = nn.Dropout(dropout)
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

        def forward(self, x):
            out = self.base(x)
            lora = F.linear(
                F.linear(self.dropout(x), self.lora_A.to(dtype=x.dtype, device=x.device)),
                self.lora_B.to(dtype=x.dtype, device=x.device),
            )
            return out + lora * self.scaling

        def merge_into_base(self) -> nn.Linear:
            with torch.no_grad():
                delta = (self.lora_B @ self.lora_A) * self.scaling
                self.base.weight.data.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
            return self.base

    # Freeze all parameters first
    for p in model.parameters():
        p.requires_grad_(False)

    # Replace matching Linear layers with _LoRALinear
    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in target_suffixes:
            continue
        parent_name = ".".join(full_name.split(".")[:-1])
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, _LoRALinear(module))
        replaced += 1

    # Keep classification head trainable (same as PEFT TaskType.SEQ_CLS modules_to_save)
    for name, p in model.named_parameters():
        if "classifier" in name or "score" in name:
            p.requires_grad_(True)

    return model, _LoRALinear, replaced


def _merge_pure_pytorch_lora(model, lora_cls):
    """Fold all _LoRALinear deltas back into standard nn.Linear layers for HF save_pretrained."""
    for full_name, module in list(model.named_modules()):
        if isinstance(module, lora_cls):
            parts = full_name.split(".")
            leaf = parts[-1]
            parent_name = ".".join(parts[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, module.merge_into_base())
    return model


def train_lora_reranker(
    base_model_name: str,
    train_examples: Sequence[Tuple[str, str, float]],
    train_doc_ids: Set[str],
    test_doc_ids: Set[str],
    output_dir: Path,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    max_length: int = 512,
    lora_r: int = 8,
    lora_alpha: int = 16,
    seed: int = 42,
    eval_batch_size: int = 32,
) -> CrossEncoderReranker:
    """Controlled pure-PyTorch LoRA adaptation of Cross-Encoder on disjoint GN-TRVN train hard negatives.

    Enforces strict zero document overlap between training and test splits via assertion.
    Zero external peft/torchao dependency; resumes cleanly if `output_dir/config.json` exists.
    """
    overlap = train_doc_ids & test_doc_ids
    if overlap:
        raise ValueError(
            f"Data leakage detected! {len(overlap)} doc_ids appear in both LoRA train and Test splits."
        )

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (output_dir / "config.json").exists():
        print(f"  [Cache HIT] Loaded merged LoRA reranker from {output_dir}")
        return CrossEncoderReranker(
            model_name=str(output_dir),
            max_length=max_length,
            batch_size=eval_batch_size,
            device=str(device),
        )

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=1)

    model, lora_cls, n_replaced = _inject_pure_pytorch_lora(
        model, target_suffixes=("query", "key", "value"), r=lora_r, alpha=lora_alpha, dropout=0.05
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception:
            pass

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"  [Pure-PyTorch LoRA {output_dir.name}] Injected {n_replaced} layers | "
        f"Trainable={n_train:,}/{n_total:,} ({100.0 * n_train / max(n_total, 1):.2f}%)"
    )

    model.to(device)
    model.train()

    use_cuda = device.type == "cuda"
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_micro_steps = math.ceil(len(train_examples) / max(batch_size, 1)) * epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / max(grad_accum_steps, 1)))
    warmup_steps = max(1, int(0.1 * total_opt_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    criterion = torch.nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(seed)
    indices = np.arange(len(train_examples))
    t0 = time.perf_counter()

    for ep in range(epochs):
        rng.shuffle(indices)
        ep_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, start in enumerate(range(0, len(indices), batch_size), start=1):
            batch_ix = indices[start : start + batch_size]
            qs = [train_examples[int(i)][0] for i in batch_ix]
            ds = [train_examples[int(i)][1] for i in batch_ix]
            ys = torch.tensor(
                [train_examples[int(i)][2] for i in batch_ix],
                dtype=torch.float32,
                device=device,
            )
            enc = tokenizer(
                qs,
                ds,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_cuda,
            ):
                logits = model(**enc).logits.reshape(-1)
                raw_loss = criterion(logits, ys)
                loss = raw_loss / max(grad_accum_steps, 1)

            scaler.scale(loss).backward()
            ep_loss += float(raw_loss.item())
            steps += 1

            if step_idx % grad_accum_steps == 0 or (start + batch_size) >= len(indices):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        elapsed = time.perf_counter() - t0
        print(f"  [LoRA {output_dir.name}] Epoch {ep + 1}/{epochs} | mean BCE loss={ep_loss / max(steps, 1):.4f} | {elapsed:.1f}s")

    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    merged = _merge_pure_pytorch_lora(model, lora_cls)
    if use_cuda:
        merged = merged.half()  # Halves Kaggle /kaggle/working disk footprint (1.1 GB vs 2.3 GB)
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    del model, merged, optimizer, scheduler, scaler, trainable_params
    if use_cuda:
        torch.cuda.empty_cache()

    return CrossEncoderReranker(
        model_name=str(output_dir),
        max_length=max_length,
        batch_size=eval_batch_size,
        device=str(device),
    )


class BGEM3ColBERTScorer:
    """Native PyTorch BGE-M3 ColBERT Multi-Vector MaxSim Reranker (Chen et al., ACL 2024).

    Loads official `colbert_linear.pt` directly from `BAAI/bge-m3` via huggingface_hub
    (ZERO FlagEmbedding dependency). Encodes only unique candidate docs appearing in Top-K
    pools so disk usage is 0 MB and RAM stays compact even on 169K-table corpora.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        torch, F, AutoModel, _, AutoTokenizer = _import_torch_transformers()
        from huggingface_hub import hf_hub_download

        self._torch = torch
        self._F = F
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base = AutoModel.from_pretrained(model_name)
        if self.device.type == "cuda":
            base = base.half()
        base.to(self.device)
        base.eval()
        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.model = torch.nn.DataParallel(base) if self.num_gpus > 1 else base

        cb_file = hf_hub_download(repo_id=model_name, filename="colbert_linear.pt")
        try:
            sd = torch.load(cb_file, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(cb_file, map_location="cpu")
        out_dim, in_dim = int(sd["weight"].shape[0]), int(sd["weight"].shape[1])
        self.colbert_linear = torch.nn.Linear(in_dim, out_dim)
        self.colbert_linear.load_state_dict(sd)
        if self.device.type == "cuda":
            self.colbert_linear = self.colbert_linear.half()
        self.colbert_linear.to(self.device)
        self.colbert_linear.eval()

    def _encode_multi_vecs(self, texts: Sequence[str], max_len: int) -> List[np.ndarray]:
        """Encode texts into per-item L2-normalized float16 multi-vectors [L_valid, D] on CPU."""
        torch = self._torch
        F = self._F
        n = len(texts)
        if n == 0:
            return []
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        order = sorted(range(n), key=lambda i: len(texts[i]))
        out_list: List[Optional[np.ndarray]] = [None] * n

        with torch.no_grad():
            for start in range(0, n, bs):
                b_ix = order[start : start + bs]
                batch = [texts[i] for i in b_ix]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                mask_cpu = enc["attention_mask"].numpy()
                enc_dev = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
                    hidden = self.model(**enc_dev).last_hidden_state
                    proj = self.colbert_linear(hidden.to(self.colbert_linear.weight.dtype))
                    normed = F.normalize(proj.float(), p=2, dim=-1)
                normed_np = normed.half().cpu().numpy()
                for bi, orig_i in enumerate(b_ix):
                    valid_len = int(mask_cpu[bi].sum())
                    # Skip leading [CLS] token (pos 0) matching official BGE-M3 ColBERT
                    st = 1 if valid_len > 2 else 0
                    ed = max(st + 1, valid_len - 1) if valid_len > 2 else valid_len
                    out_list[orig_i] = normed_np[bi, st:ed]
        return [x if x is not None else np.zeros((1, 1024), dtype=np.float16) for x in out_list]

    def rerank_candidates(
        self,
        stage1_rankings: Dict[str, List[Tuple[str, float]]],
        queries: Sequence[Tuple[str, str, str]],
        doc_text_map: Dict[str, str],
        candidate_k: int = 30,
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Compute exact BGE-M3 ColBERT MaxSim scores over Top-K candidates per query."""
        torch = self._torch
        t0 = time.perf_counter()
        qids = [q[0] for q in queries]
        qtexts = [q[1] for q in queries]

        uniq_dids: List[str] = []
        seen_d: Set[str] = set()
        for qid in qids:
            for did, _ in stage1_rankings.get(qid, [])[:candidate_k]:
                if did not in seen_d:
                    seen_d.add(did)
                    uniq_dids.append(did)

        q_vecs = self._encode_multi_vecs(qtexts, max_len=128)
        d_vecs_list = self._encode_multi_vecs([doc_text_map.get(d, "") for d in uniq_dids], max_len=self.max_length)
        d_vec_map = {did: v for did, v in zip(uniq_dids, d_vecs_list)}

        reranked: Dict[str, List[Tuple[str, float]]] = {}
        with torch.no_grad():
            for qid, qv_np in zip(qids, q_vecs):
                cands = stage1_rankings.get(qid, [])[:candidate_k]
                qv = torch.from_numpy(qv_np).to(self.device, dtype=torch.float32)  # [Lq, D]
                scored: List[Tuple[str, float]] = []
                for did, _ in cands:
                    dv = torch.from_numpy(d_vec_map[did]).to(self.device, dtype=torch.float32)  # [Ld, D]
                    sim = torch.matmul(qv, dv.T)  # [Lq, Ld]
                    maxsim = float(sim.max(dim=1).values.mean().item())
                    scored.append((did, maxsim))
                scored.sort(key=lambda x: x[1], reverse=True)
                tail = [(d, sc - 1000.0) for d, sc in stage1_rankings.get(qid, [])[candidate_k:]]
                reranked[qid] = scored + tail
        print(f"  [BGE-M3 ColBERT MaxSim] Reranked {len(qids)} queries ({len(uniq_dids):,} uniq docs) in {time.perf_counter()-t0:.1f}s")
        return reranked


class Qwen3BiEncoder:
    """Native PyTorch Qwen3-Embedding-0.6B Bi-Encoder (2025 SOTA, left-padded last-token pooling).

    Wraps the causal backbone in a pure-tensor module with `use_cache=False` so multi-GPU
    `torch.nn.DataParallel` (Kaggle T4 x2) NEVER crashes trying to gather HuggingFace
    `DynamicCache` objects, and includes an automatic T4 FP16 finiteness self-check.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        query_instruction: str = "Given a search query, retrieve relevant documents containing tables that answer the query",
        max_length: int = 1024,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        torch, F, AutoModel, _, AutoTokenizer = _import_torch_transformers()
        self._torch = torch
        self._F = F
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Keep weights in FP32 and use autocast(fp16) on CUDA so LayerNorm/RMSNorm stay numerically safe on T4
        base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        if hasattr(base, "config"):
            base.config.use_cache = False
            if getattr(base.config, "pad_token_id", None) is None and self.tokenizer.pad_token_id is not None:
                base.config.pad_token_id = int(self.tokenizer.pad_token_id)

        class _Qwen3EmbedWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                out = self.inner(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                hidden = out.last_hidden_state
                left_pad = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
                if left_pad:
                    pooled = hidden[:, -1]
                else:
                    seq_lens = attention_mask.sum(dim=1) - 1
                    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lens]
                return pooled.float()

        wrapper = _Qwen3EmbedWrapper(base)
        wrapper.to(self.device)
        wrapper.eval()
        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.model = torch.nn.DataParallel(wrapper) if self.num_gpus > 1 else wrapper
        self.use_amp = self.device.type == "cuda"

        # Automatic 1-batch finiteness self-check on CUDA (protects T4 Turing GPUs against FP16 overflow)
        if self.use_amp:
            with torch.no_grad():
                probe = self.tokenizer(
                    ["Instruct: test\nQuery: doanh thu", "| STT | Doanh thu |\n|---|---|\n| 1 | 100 |"],
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                probe = {k: v.to(self.device) for k, v in probe.items()}
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    out_p = self.model(probe["input_ids"], probe["attention_mask"])
                if not bool(torch.isfinite(out_p).all().item()):
                    print("  [Qwen3-Emb] FP16 autocast produced non-finite values on this GPU -> falling back to FP32")
                    self.use_amp = False

    def encode(
        self,
        texts: Sequence[str],
        is_query: bool = False,
        cache_path: Optional[Path] = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            if len(arr) == len(texts):
                if show_progress:
                    print(f"  [Cache HIT] Loaded Qwen3 embeddings {arr.shape} from {cache_path}")
                return arr

        if is_query and self.query_instruction:
            prep = [f"Instruct: {self.query_instruction}\nQuery: {t}" for t in texts]
        else:
            prep = list(texts)

        n = len(prep)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        order = sorted(range(n), key=lambda idx: len(prep[idx]))
        prep_sorted = [prep[idx] for idx in order]

        torch = self._torch
        F = self._F
        t0 = time.perf_counter()
        all_vecs: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n, bs):
                batch = prep_sorted[start : start + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inp_t = enc["input_ids"].to(self.device, non_blocking=True)
                msk_t = enc["attention_mask"].to(self.device, non_blocking=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    pooled = self.model(inp_t, msk_t)
                normed = F.normalize(pooled.float(), p=2, dim=1)
                if not bool(torch.isfinite(normed).all().item()):
                    # Per-batch safe retry in pure FP32
                    with torch.amp.autocast(device_type=self.device.type, enabled=False):
                        pooled = self.model(inp_t, msk_t)
                    normed = F.normalize(pooled.float(), p=2, dim=1)
                all_vecs.append(normed.cpu().numpy().astype(np.float32))

                done = min(start + bs, n)
                if show_progress and (done % max(bs * 20, 1) == 0 or done == n):
                    elapsed = time.perf_counter() - t0
                    print(f"    Qwen3-Emb {done:,}/{n:,} ({done/max(elapsed,1e-6):.1f} txt/s, {elapsed:.1f}s)")

        mat_sorted = np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float32)
        mat = np.empty_like(mat_sorted)
        for sp_i, orig_i in enumerate(order):
            mat[orig_i] = mat_sorted[sp_i]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, mat)
        return mat


class Qwen3Reranker:
    """Native PyTorch Qwen3-Reranker-0.6B Causal-LM Reranker (2025 SOTA, yes/no log-odds scoring).

    Uses official Qwen3-Reranker PREFIX/SUFFIX ('<think>\\n\\n</think>\\n\\n') with safe inner
    truncation so the assistant suffix is NEVER truncated even on very long tables.
    Wraps the LM in a pure-tensor module (`use_cache=False`, `logits_to_keep=1`) for safe,
    low-VRAM multi-GPU `DataParallel` execution on Kaggle T4 x2 with FP16 finiteness self-check.
    """

    PREFIX = (
        "<|im_start|>system\n"
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        instruction: str = "Given a search query, retrieve relevant documents containing tables that answer the query",
        max_length: int = 512,
        batch_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.pad_id = int(self.tokenizer.pad_token_id)

        yes_tok = self.tokenizer.convert_tokens_to_ids("yes")
        no_tok = self.tokenizer.convert_tokens_to_ids("no")
        if yes_tok is None or yes_tok == getattr(self.tokenizer, "unk_token_id", -1):
            yes_tok = self.tokenizer.encode("yes", add_special_tokens=False)[-1]
        if no_tok is None or no_tok == getattr(self.tokenizer, "unk_token_id", -1):
            no_tok = self.tokenizer.encode("no", add_special_tokens=False)[-1]
        self.yes_id = int(yes_tok)
        self.no_id = int(no_tok)
        self.prefix_ids = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)

        # Keep weights in FP32 and use autocast(fp16) on CUDA for T4 numerical stability
        base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        if hasattr(base, "config"):
            base.config.use_cache = False
            if getattr(base.config, "pad_token_id", None) is None:
                base.config.pad_token_id = self.pad_id

        class _Qwen3RerankWrapper(torch.nn.Module):
            def __init__(self, inner, yes_id: int, no_id: int):
                super().__init__()
                self.inner = inner
                self.yes_id = yes_id
                self.no_id = no_id
                self._supports_logits_to_keep = True

            def forward(self, input_ids, attention_mask):
                if self._supports_logits_to_keep:
                    try:
                        logits = self.inner(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                            logits_to_keep=1,
                        ).logits[:, -1, :]
                    except TypeError:
                        self._supports_logits_to_keep = False
                        logits = self.inner(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        ).logits[:, -1, :]
                else:
                    logits = self.inner(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).logits[:, -1, :]
                return (logits[:, self.yes_id] - logits[:, self.no_id]).float()

        wrapper = _Qwen3RerankWrapper(base, self.yes_id, self.no_id)
        wrapper.to(self.device)
        wrapper.eval()
        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.model = torch.nn.DataParallel(wrapper) if self.num_gpus > 1 else wrapper
        self.use_amp = self.device.type == "cuda"

        # Automatic 1-batch finiteness self-check on CUDA
        if self.use_amp:
            with torch.no_grad():
                test_seq = self.prefix_ids + self.tokenizer.encode(
                    self.format_inner("doanh thu 2024", "| Nam | Doanh thu |\n|---|---|\n| 2024 | 100 ty |"),
                    add_special_tokens=False,
                )[:64] + self.suffix_ids
                inp_p = torch.tensor([test_seq, test_seq], dtype=torch.long, device=self.device)
                msk_p = torch.ones_like(inp_p)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    out_p = self.model(inp_p, msk_p)
                if not bool(torch.isfinite(out_p).all().item()):
                    print("  [Qwen3-Reranker] FP16 autocast produced non-finite values on this GPU -> falling back to FP32")
                    self.use_amp = False

    def format_inner(self, query: str, doc: str) -> str:
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {doc}"

    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> Tuple[List[float], Dict[str, float]]:
        if not pairs:
            return [], {"mean_tokens": 0.0, "total_ms": 0.0, "ms_per_pair": 0.0}

        torch = self._torch
        n = len(pairs)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        inner_budget = max(32, self.max_length - len(self.prefix_ids) - len(self.suffix_ids))

        # Start timer BEFORE tokenization so total_ms symmetrically includes tokenization + GPU forward
        t0 = time.perf_counter()

        # Pre-encode with guaranteed suffix preservation, then length-sort for fast batched inference
        encoded_seqs: List[List[int]] = []
        total_tokens = 0
        for q, d in pairs:
            inner_ids = self.tokenizer.encode(self.format_inner(q, d), add_special_tokens=False)[:inner_budget]
            seq = self.prefix_ids + inner_ids + self.suffix_ids
            encoded_seqs.append(seq)
            total_tokens += len(seq)

        order = sorted(range(n), key=lambda idx: len(encoded_seqs[idx]))
        sorted_scores: List[float] = []

        with torch.no_grad():
            for start in range(0, n, bs):
                b_ix = order[start : start + bs]
                b_seqs = [encoded_seqs[i] for i in b_ix]
                max_l = max(len(s) for s in b_seqs)
                input_ids = np.full((len(b_seqs), max_l), self.pad_id, dtype=np.int64)
                attn_mask = np.zeros((len(b_seqs), max_l), dtype=np.int64)
                for row_i, seq in enumerate(b_seqs):
                    # Left-pad so final token is always at position -1
                    input_ids[row_i, max_l - len(seq) :] = seq
                    attn_mask[row_i, max_l - len(seq) :] = 1

                inp_t = torch.from_numpy(input_ids).to(self.device, non_blocking=True)
                msk_t = torch.from_numpy(attn_mask).to(self.device, non_blocking=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    diff = self.model(inp_t, msk_t)
                if not bool(torch.isfinite(diff).all().item()):
                    with torch.amp.autocast(device_type=self.device.type, enabled=False):
                        diff = self.model(inp_t, msk_t)
                sorted_scores.extend(diff.reshape(-1).float().cpu().tolist())

        scores = [0.0] * n
        for sp_i, orig_i in enumerate(order):
            scores[orig_i] = sorted_scores[sp_i]

        total_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "mean_tokens": round(total_tokens / max(n, 1), 2),
            "total_ms": round(total_ms, 2),
            "ms_per_pair": round(total_ms / max(n, 1), 3),
        }
        return scores, stats


class RowSemanticEncoder:
    """Fast lightweight multilingual bi-encoder (`intfloat/multilingual-e5-small`, 118M, 384-dim)
    for row-level semantic matching in CoG-TabIR Hybrid Semantic+Lexical Row Selection.

    Uses exact E5 prefixes (`query: ` / `passage: `), masked mean pooling, L2 normalization,
    and length-sorted FP16 DataParallel batching (~3,500 short rows/sec on Kaggle T4 x2).
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        max_length: int = 128,
        batch_size: int = 256,
        device: Optional[str] = None,
    ) -> None:
        torch, F, AutoModel, _, AutoTokenizer = _import_torch_transformers()
        self._torch = torch
        self._F = F
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base = AutoModel.from_pretrained(model_name)
        if self.device.type == "cuda":
            base = base.half()
        base.to(self.device)
        base.eval()
        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.model = torch.nn.DataParallel(base) if self.num_gpus > 1 else base

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        """Encode queries or table rows into L2-normalized float32 embeddings [N, 384]."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        prefix = "query: " if is_query else "passage: "
        prep = [prefix + t for t in texts]
        n = len(prep)
        bs = self.batch_size * max(self.num_gpus, 1) if self.num_gpus > 1 else self.batch_size
        order = sorted(range(n), key=lambda idx: len(prep[idx]))
        prep_sorted = [prep[idx] for idx in order]

        torch = self._torch
        F = self._F
        chunks: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n, bs):
                batch = prep_sorted[start : start + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                normed = F.normalize(pooled, p=2, dim=1)
                chunks.append(normed.cpu().numpy().astype(np.float32))

        mat_sorted = np.vstack(chunks)
        mat = np.empty_like(mat_sorted)
        for sp_i, orig_i in enumerate(order):
            mat[orig_i] = mat_sorted[sp_i]
        return mat
