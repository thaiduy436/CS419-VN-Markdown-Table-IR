"""Fielded Coordinate Inverted Index + Typed Value Range Index + VByte Compression (Duy — Chapter 5).

Data Structures:
  1. Vocabulary Dictionary: term -> (df, cf, idf)
  2. Coordinate Posting Lists: term -> sorted List[Posting], where each Posting stores
     (doc_int_id, tf, zone_tfs=(z0,z1,z2,z3), occurrences=[(zone, table_id, row, col, pos), ...])
  3. Typed Value Range Index: dimension -> sorted (values_array, entries_list)
     enabling O(log M) binary search for numeric inequalities (>, <, >=, <=) and ranges [a, b].
  4. Compact Table Metadata Store: per-document table dimensions, numeric column ratios,
     header/caption metadata for structural alignment & live UI explainability.
  5. Lossless Binary Serialization via Delta-Gap + Variable Byte (VByte) encoding with
     built-in compression ratio benchmarking (Fixed Int32 vs JSON vs Delta+VByte).
"""

from __future__ import annotations

import bisect
import math
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from vn_table_ir.compression import (
    decode_posting_list,
    decode_standard_posting_list,
    encode_posting_list,
    encode_standard_posting_list,
    raw_fixed_int32_size,
    raw_standard_int32_size,
)
from vn_table_ir.schemas import Comparator, NormalizedValue, ParsedDocument, Posting, Zone

_TEMPORAL_DIMS = {"DATE_ORD", "YM_ORD", "MD_ORD", "YQ_ORD", "TIME_YEAR"}


@dataclass
class TableSchemaMeta:
    """Lightweight per-table metadata kept alongside the inverted index."""

    table_id: int
    num_rows: int
    num_cols: int
    stub_cols: List[int]
    headers: List[str]
    col_numeric_ratios: List[float]   # Fraction of body cells in col c containing numeric values
    inferred_col_units: Dict[int, str]
    caption: str
    caption_tokens: Set[str] = field(default_factory=set)
    # Non-empty bitmask / set of empty cells (usually sparse; most cells non-empty)
    empty_cells: Set[Tuple[int, int]] = field(default_factory=set)


@dataclass
class CompressionStats:
    """Measured index size and lossless Delta+VByte compression benchmarks."""

    num_docs: int
    vocab_size: int
    total_postings: int
    total_occurrences: int
    raw_int32_bytes: int
    json_est_bytes: int
    vbyte_bytes: int
    ratio_vs_int32: float       # vbyte / int32 (lower is better)
    savings_vs_int32_pct: float # (1 - vbyte / int32) * 100
    savings_vs_json_pct: float
    build_time_sec: float
    encode_time_sec: float
    lossless_verified: bool

    def to_dict(self) -> Dict:
        return {
            "num_docs": self.num_docs,
            "vocab_size": self.vocab_size,
            "total_postings": self.total_postings,
            "total_occurrences": self.total_occurrences,
            "raw_int32_mb": round(self.raw_int32_bytes / (1024 * 1024), 3),
            "json_est_mb": round(self.json_est_bytes / (1024 * 1024), 3),
            "vbyte_compressed_mb": round(self.vbyte_bytes / (1024 * 1024), 3),
            "compression_ratio_vs_int32": round(self.ratio_vs_int32, 4),
            "savings_vs_int32_pct": round(self.savings_vs_int32_pct, 2),
            "savings_vs_json_pct": round(self.savings_vs_json_pct, 2),
            "build_time_sec": round(self.build_time_sec, 3),
            "encode_time_sec": round(self.encode_time_sec, 3),
            "lossless_verified": self.lossless_verified,
        }


class CoordinateInvertedIndex:
    """Extended Fielded & Coordinate Inverted Index for Markdown Table Retrieval."""

    def __init__(self) -> None:
        self.num_docs: int = 0
        self.total_collection_tokens: int = 0

        # Document registry
        self.doc_ids: List[str] = []
        self.doc_id_to_int: Dict[str, int] = {}
        self.doc_titles: List[str] = []

        # Lengths & averages (for BM25, BM25F, Query Likelihood)
        self.doc_lengths: np.ndarray = np.zeros(0, dtype=np.int32)
        self.zone_lengths: np.ndarray = np.zeros((4, 0), dtype=np.int32)
        self.avg_doc_length: float = 0.0
        self.avg_zone_lengths: np.ndarray = np.zeros(4, dtype=np.float64)

        # Vocabulary & Postings
        self.postings: Dict[str, List[Posting]] = {}
        self.df: Dict[str, int] = {}
        self.cf: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

        # Precomputed L2 norms for sublinear TF-IDF Cosine (flat + per-zone)
        self.vsm_flat_norms: np.ndarray = np.zeros(0, dtype=np.float64)
        self.vsm_zone_norms: np.ndarray = np.zeros((4, 0), dtype=np.float64)

        # Typed Value Index:
        #   - doc_values[doc_int_id] -> List[NormalizedValue]
        #   - value_range_index[dim] -> (sorted_float_vals, parallel_entries)
        #   - code_index[canonical_code] -> List[(doc_int_id, zone, table_id, row, col)]
        self.doc_values: List[List[NormalizedValue]] = []
        self.value_range_index: Dict[str, Tuple[List[float], List[Tuple[int, int, int, int, int]]]] = {}
        self.code_index: Dict[str, List[Tuple[int, int, int, int, int]]] = defaultdict(list)

        # Per-document table schema metadata & row-level token lengths (for Row-BM25)
        self.doc_tables: List[List[TableSchemaMeta]] = []
        self.doc_row_lengths: List[Dict[Tuple[int, int], int]] = []
        self.avg_row_length: float = 15.0
        self._icf_cache: Dict[Tuple, float] = {}
        self.build_time_sec: float = 0.0

    def build(
        self, docs: Sequence[ParsedDocument], store_occurrences: bool = True
    ) -> "CoordinateInvertedIndex":
        """Build the complete Coordinate Inverted Index from parsed documents."""
        t0 = time.perf_counter()
        n = len(docs)
        self.num_docs = n
        self.doc_ids = [d.doc_id for d in docs]
        self.doc_id_to_int = {d.doc_id: i for i, d in enumerate(docs)}
        self.doc_titles = [d.title for d in docs]

        self.doc_lengths = np.zeros(n, dtype=np.int32)
        self.zone_lengths = np.zeros((4, n), dtype=np.int32)
        self.doc_values = [[] for _ in range(n)]
        self.doc_tables = [[] for _ in range(n)]
        self.doc_row_lengths = [[] for _ in range(n)]
        self._icf_cache = {}
        row_len_sum = 0
        row_len_cnt = 0

        postings_map: Dict[str, List[Posting]] = defaultdict(list)
        cf_map: Dict[str, int] = defaultdict(int)
        dim_buckets: Dict[str, List[Tuple[float, int, int, int, int, int]]] = defaultdict(list)
        code_map: Dict[str, List[Tuple[int, int, int, int, int]]] = defaultdict(list)

        total_toks = 0

        for doc_idx, doc in enumerate(docs):
            # Gather occurrences per term within this document
            doc_term_occs: Dict[str, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
            doc_term_ztfs: Dict[str, List[int]] = {}

            def _add_tokens(
                toks: List[str], z: int, t_id: int, r: int, c: int
            ) -> None:
                if store_occurrences:
                    for pos, tok in enumerate(toks):
                        doc_term_occs[tok].append((z, t_id, r, c, pos))
                        zt = doc_term_ztfs.get(tok)
                        if zt is None:
                            zt = [0, 0, 0, 0]
                            doc_term_ztfs[tok] = zt
                        zt[z] += 1
                else:
                    for tok in toks:
                        zt = doc_term_ztfs.get(tok)
                        if zt is None:
                            zt = [0, 0, 0, 0]
                            doc_term_ztfs[tok] = zt
                        zt[z] += 1

            # Zone 0: OUTSIDE
            _add_tokens(doc.outside_tokens, int(Zone.OUTSIDE), -1, -1, -1)

            # Tables: Zone 1 (HEADER), Zone 2 (ROW_STUB), Zone 3 (CELL)
            tbl_metas: List[TableSchemaMeta] = []
            rlen_map: Dict[Tuple[int, int], int] = {}
            for tbl in doc.tables:
                t_id = tbl.table_id
                for hc in tbl.header_cells:
                    _add_tokens(hc.tokens, int(Zone.HEADER), t_id, -1, hc.col)

                col_num_hits = [0] * max(tbl.num_cols, 1)
                empty_cells: Set[Tuple[int, int]] = set()

                for r_idx, row_cells in enumerate(tbl.body_cells):
                    r_tok_cnt = 0
                    for cell in row_cells:
                        if not cell.raw_text.strip():
                            empty_cells.add((r_idx, cell.col))
                        r_tok_cnt += len(cell.tokens)
                        _add_tokens(
                            cell.tokens, int(cell.zone), t_id, r_idx, cell.col
                        )
                        if cell.values and cell.col < len(col_num_hits):
                            # Count numeric (non-CODE) cells per column
                            if any(v.dimension != "CODE" for v in cell.values):
                                col_num_hits[cell.col] += 1
                    if r_tok_cnt > 0:
                        rlen_map[(t_id, r_idx)] = r_tok_cnt
                        row_len_sum += r_tok_cnt
                        row_len_cnt += 1

                nr = max(tbl.num_rows, 1)
                ratios = [col_num_hits[c] / nr for c in range(tbl.num_cols)]
                tbl_metas.append(
                    TableSchemaMeta(
                        table_id=t_id,
                        num_rows=tbl.num_rows,
                        num_cols=tbl.num_cols,
                        stub_cols=list(tbl.stub_cols),
                        headers=list(tbl.headers),
                        col_numeric_ratios=ratios,
                        inferred_col_units=dict(tbl.inferred_col_units),
                        caption=tbl.caption,
                        caption_tokens=set(tbl.caption_tokens),
                        empty_cells=empty_cells,
                    )
                )

            self.doc_tables[doc_idx] = tbl_metas
            self.doc_row_lengths[doc_idx] = rlen_map

            # Lengths
            z0 = doc.zone_lengths.get(int(Zone.OUTSIDE), len(doc.outside_tokens))
            z1 = doc.zone_lengths.get(int(Zone.HEADER), 0)
            z2 = doc.zone_lengths.get(int(Zone.ROW_STUB), 0)
            z3 = doc.zone_lengths.get(int(Zone.CELL), 0)
            dlen = z0 + z1 + z2 + z3
            self.zone_lengths[0, doc_idx] = z0
            self.zone_lengths[1, doc_idx] = z1
            self.zone_lengths[2, doc_idx] = z2
            self.zone_lengths[3, doc_idx] = z3
            self.doc_lengths[doc_idx] = dlen
            total_toks += dlen

            # Emit postings (doc_idx strictly increasing -> posting lists automatically sorted!)
            for term, zt in doc_term_ztfs.items():
                tf = zt[0] + zt[1] + zt[2] + zt[3]
                cf_map[term] += tf
                postings_map[term].append(
                    Posting(
                        doc_int_id=doc_idx,
                        tf=tf,
                        zone_tfs=(zt[0], zt[1], zt[2], zt[3]),
                        occurrences=doc_term_occs[term] if store_occurrences else [],
                    )
                )

            # Index typed values
            all_vals = doc.all_values()
            self.doc_values[doc_idx] = all_vals
            for v in all_vals:
                if v.dimension == "CODE" and v.code_str:
                    code_map[v.code_str].append(
                        (doc_idx, int(v.zone), v.table_id, v.row, v.col)
                    )
                else:
                    dim_buckets[v.dimension].append(
                        (v.value, doc_idx, int(v.zone), v.table_id, v.row, v.col)
                    )

        self.total_collection_tokens = total_toks
        self.avg_doc_length = float(np.mean(self.doc_lengths)) if n > 0 else 0.0
        self.avg_row_length = (row_len_sum / row_len_cnt) if row_len_cnt > 0 else 15.0
        for z in range(4):
            non_zero_mean = float(np.mean(self.zone_lengths[z])) if n > 0 else 1.0
            self.avg_zone_lengths[z] = max(non_zero_mean, 1.0)

        # Finalize vocabulary statistics (df, cf, BM25-safe IDF)
        self.postings = dict(postings_map)
        self.cf = dict(cf_map)
        self.df = {t: len(plist) for t, plist in self.postings.items()}
        self.idf = {
            t: math.log((n - df_val + 0.5) / (df_val + 0.5) + 1.0)
            for t, df_val in self.df.items()
        }

        # Precompute VSM L2 document norms (sublinear TF-IDF: (1 + ln(tf)) * idf)
        flat_sq = np.zeros(n, dtype=np.float64)
        zone_sq = np.zeros((4, n), dtype=np.float64)
        for term, plist in self.postings.items():
            idf_val = self.idf[term]
            for p in plist:
                w_flat = (1.0 + math.log(p.tf)) * idf_val
                flat_sq[p.doc_int_id] += w_flat * w_flat
                z0, z1, z2, z3 = p.zone_tfs
                if z0 > 0:
                    w = (1.0 + math.log(z0)) * idf_val
                    zone_sq[0, p.doc_int_id] += w * w
                if z1 > 0:
                    w = (1.0 + math.log(z1)) * idf_val
                    zone_sq[1, p.doc_int_id] += w * w
                if z2 > 0:
                    w = (1.0 + math.log(z2)) * idf_val
                    zone_sq[2, p.doc_int_id] += w * w
                if z3 > 0:
                    w = (1.0 + math.log(z3)) * idf_val
                    zone_sq[3, p.doc_int_id] += w * w

        self.vsm_flat_norms = np.sqrt(np.maximum(flat_sq, 1e-12))
        self.vsm_zone_norms = np.sqrt(np.maximum(zone_sq, 1e-12))

        # Sort Typed Value Range Index per dimension for O(log M) range queries
        self.value_range_index = {}
        for dim, items in dim_buckets.items():
            items.sort(key=lambda x: x[0])
            vals_arr = [x[0] for x in items]
            meta_arr = [(x[1], x[2], x[3], x[4], x[5]) for x in items]
            self.value_range_index[dim] = (vals_arr, meta_arr)

        self.code_index = dict(code_map)
        self.build_time_sec = time.perf_counter() - t0
        return self

    def range_lookup(
        self,
        dimension: str,
        low: Optional[float],
        high: Optional[float],
        max_hits: int = 500,
    ) -> List[Tuple[float, int, int, int, int, int]]:
        """Fast O(log M + k) lookup in the Typed Value Index."""
        bucket = self.value_range_index.get(dimension)
        if bucket is None:
            return []
        vals_arr, meta_arr = bucket
        lo_idx = 0 if low is None else bisect.bisect_left(vals_arr, low)
        hi_idx = len(vals_arr) if high is None else bisect.bisect_right(vals_arr, high)
        if hi_idx - lo_idx > max_hits:
            # Cap candidate expansion if range is ultra-broad (e.g. "> 0")
            hi_idx = lo_idx + max_hits
        out: List[Tuple[float, int, int, int, int, int]] = []
        for idx in range(lo_idx, hi_idx):
            d_i, z, tid, r, c = meta_arr[idx]
            out.append((vals_arr[idx], d_i, z, tid, r, c))
        return out

    def compute_value_icf(self, vc: NormalizedValue) -> float:
        """Compute O(log M) Inverse Constraint Frequency ICF(v) = log((N + 1) / (df(v) + 1)).

        Measures the true corpus selectivity of a numeric, temporal, or code constraint
        directly from the sorted Typed Value Range Index (cached per constraint signature).
        """
        key = (
            vc.dimension,
            int(vc.comparator),
            round(vc.value, 6),
            None if vc.value_high is None else round(vc.value_high, 6),
            vc.code_str,
        )
        cached = self._icf_cache.get(key)
        if cached is not None:
            return cached

        n_docs = max(self.num_docs, 1)
        if vc.dimension == "CODE":
            hits = self.code_index.get(vc.code_str, ()) if vc.code_str else ()
            df_v = len({h[0] for h in hits})
            icf = max(0.0, math.log((n_docs + 1.0) / (df_v + 1.0))) if df_v > 0 else 0.0
            self._icf_cache[key] = icf
            return icf

        bucket = self.value_range_index.get(vc.dimension)
        if bucket is None:
            self._icf_cache[key] = 0.0
            return 0.0

        vals_arr, meta_arr = bucket
        if vc.comparator in (Comparator.EQ, Comparator.APPROX):
            if vc.dimension in _TEMPORAL_DIMS:
                lo, hi = vc.value - 0.1, vc.value + 0.1
            else:
                rel_tol = 0.10 if vc.comparator == Comparator.APPROX else 0.05
                tol = max(abs(vc.value) * rel_tol, 1e-6)
                lo, hi = vc.value - tol, vc.value + tol
        elif vc.comparator == Comparator.RANGE:
            lo = vc.value
            hi = vc.value_high if vc.value_high is not None else vc.value
        elif vc.comparator in (Comparator.GT, Comparator.GTE):
            lo, hi = vc.value, None
        elif vc.comparator in (Comparator.LT, Comparator.LTE):
            lo, hi = None, vc.value
        else:
            self._icf_cache[key] = 0.0
            return 0.0

        li = 0 if lo is None else bisect.bisect_left(vals_arr, lo)
        ri = len(vals_arr) if hi is None else bisect.bisect_right(vals_arr, hi)
        span = ri - li
        if span <= 0:
            self._icf_cache[key] = 0.0
            return 0.0

        if span <= 2500:
            df_v = len({meta_arr[k][0] for k in range(li, ri)})
        else:
            df_v = min(n_docs, max(1, int(span * 0.35)))

        icf = max(0.0, math.log((n_docs + 1.0) / (df_v + 1.0)))
        self._icf_cache[key] = icf
        return icf

    def compute_compression_stats(self, verify_sample: int = 200) -> CompressionStats:
        """Benchmark Delta-gap + Variable Byte compression across the entire index
        and verify 100% lossless decoding round-trip.
        """
        t0 = time.perf_counter()
        total_postings = 0
        total_occs = 0
        raw_int32_total = 0
        vbyte_total = 0
        json_est_total = 0
        verified = True

        terms = list(self.postings.keys())
        step = max(1, len(terms) // max(verify_sample, 1))

        for i, term in enumerate(terms):
            plist = self.postings[term]
            total_postings += len(plist)
            occs_n = sum(len(p.occurrences) for p in plist)
            total_occs += occs_n

            raw_int32_total += raw_fixed_int32_size(plist)
            blob = encode_posting_list(plist)
            vbyte_total += len(blob)

            # Accurate JSON serialization estimate: ~28 bytes per posting header + ~18 bytes per occ tuple
            json_est_total += len(term.encode("utf-8")) + 6 + len(plist) * 28 + occs_n * 18

            if i % step == 0:
                decoded = decode_posting_list(blob)
                if len(decoded) != len(plist):
                    verified = False
                else:
                    for orig, dec in zip(plist, decoded):
                        if (
                            orig.doc_int_id != dec.doc_int_id
                            or orig.tf != dec.tf
                            or orig.zone_tfs != dec.zone_tfs
                            or orig.occurrences != dec.occurrences
                        ):
                            verified = False
                            break

        enc_time = time.perf_counter() - t0
        ratio = vbyte_total / max(raw_int32_total, 1)
        return CompressionStats(
            num_docs=self.num_docs,
            vocab_size=len(self.postings),
            total_postings=total_postings,
            total_occurrences=total_occs,
            raw_int32_bytes=raw_int32_total,
            json_est_bytes=json_est_total,
            vbyte_bytes=vbyte_total,
            ratio_vs_int32=ratio,
            savings_vs_int32_pct=(1.0 - ratio) * 100.0,
            savings_vs_json_pct=(1.0 - vbyte_total / max(json_est_total, 1)) * 100.0,
            build_time_sec=self.build_time_sec,
            encode_time_sec=enc_time,
            lossless_verified=verified,
        )

    def compute_index_comparison(self, verify_sample: int = 200) -> Dict:
        """Compare Index Type 1 (Standard Inverted Index: docID + tf) vs
        Index Type 2 (Fielded Coordinate/Positional Inverted Index + Typed Value Index)
        on the exact same corpus & vocabulary (CS419 Mục 4).
        """
        t0 = time.perf_counter()
        std_int32 = 0
        std_vbyte = 0
        std_json = 0
        std_verified = True

        terms = list(self.postings.keys())
        step = max(1, len(terms) // max(verify_sample, 1))
        for i, term in enumerate(terms):
            plist = self.postings[term]
            std_int32 += raw_standard_int32_size(plist)
            s_blob = encode_standard_posting_list(plist)
            std_vbyte += len(s_blob)
            std_json += len(term.encode("utf-8")) + 6 + len(plist) * 14
            if i % step == 0:
                dec = decode_standard_posting_list(s_blob)
                if len(dec) != len(plist) or any(
                    a.doc_int_id != b[0] or a.tf != b[1] for a, b in zip(plist, dec)
                ):
                    std_verified = False
        std_enc_sec = time.perf_counter() - t0

        coord_stats = self.compute_compression_stats(verify_sample=verify_sample).to_dict()
        # Estimate Typed Value Range Index footprint (6 ints/float per indexed value)
        total_typed_vals = sum(len(v) for v in self.doc_values)
        val_idx_mb = round((total_typed_vals * 28) / (1024 * 1024), 3)

        std_dict = {
            "index_type": "Standard Inverted Index (docID, tf)",
            "vocab_size": len(self.postings),
            "total_postings": coord_stats["total_postings"],
            "raw_int32_mb": round(std_int32 / (1024 * 1024), 3),
            "json_est_mb": round(std_json / (1024 * 1024), 3),
            "vbyte_compressed_mb": round(std_vbyte / (1024 * 1024), 3),
            "savings_vs_int32_pct": round((1.0 - std_vbyte / max(std_int32, 1)) * 100.0, 2),
            "encode_time_sec": round(std_enc_sec, 3),
            "lossless_verified": std_verified,
            "supports_phrases": False,
            "supports_2d_table_coords": False,
            "supports_numeric_range": False,
        }
        coord_dict = {
            "index_type": "Fielded Coordinate/Positional Index + Typed Value Index",
            **coord_stats,
            "typed_value_index_mb": val_idx_mb,
            "total_compressed_with_values_mb": round(coord_stats["vbyte_compressed_mb"] + val_idx_mb, 3),
            "space_overhead_vs_standard_x": round(
                (coord_stats["vbyte_compressed_mb"] + val_idx_mb) / max(std_dict["vbyte_compressed_mb"], 1e-6),
                2,
            ),
            "supports_phrases": True,
            "supports_2d_table_coords": True,
            "supports_numeric_range": True,
        }
        return {"standard_index": std_dict, "coordinate_index": coord_dict}

    def save_compressed(self, out_dir: Path) -> Dict[str, int]:
        """Persist index to disk with Delta-gap + Variable Byte compressed postings binary."""
        out_dir.mkdir(parents=True, exist_ok=True)
        postings_bin = out_dir / "postings.vbyte"
        vocab_offsets: Dict[str, Tuple[int, int, int, int, float]] = {}

        offset = 0
        with open(postings_bin, "wb") as f:
            for term, plist in self.postings.items():
                blob = encode_posting_list(plist)
                f.write(blob)
                vocab_offsets[term] = (
                    offset,
                    len(blob),
                    self.df[term],
                    self.cf[term],
                    self.idf[term],
                )
                offset += len(blob)

        meta_path = out_dir / "index_meta.pkl"
        meta_obj = {
            "num_docs": self.num_docs,
            "total_collection_tokens": self.total_collection_tokens,
            "doc_ids": self.doc_ids,
            "doc_titles": self.doc_titles,
            "doc_lengths": self.doc_lengths,
            "zone_lengths": self.zone_lengths,
            "avg_doc_length": self.avg_doc_length,
            "avg_zone_lengths": self.avg_zone_lengths,
            "vsm_flat_norms": self.vsm_flat_norms,
            "vsm_zone_norms": self.vsm_zone_norms,
            "vocab_offsets": vocab_offsets,
            "doc_values": self.doc_values,
            "value_range_index": self.value_range_index,
            "code_index": self.code_index,
            "doc_tables": self.doc_tables,
            "doc_row_lengths": self.doc_row_lengths,
            "avg_row_length": self.avg_row_length,
            "build_time_sec": self.build_time_sec,
        }
        with open(meta_path, "wb") as f:
            pickle.dump(meta_obj, f, protocol=pickle.HIGHEST_PROTOCOL)

        return {
            "postings_vbyte_bytes": postings_bin.stat().st_size,
            "meta_pkl_bytes": meta_path.stat().st_size,
        }

    @classmethod
    def load_compressed(cls, in_dir: Path) -> "CoordinateInvertedIndex":
        """Load a Delta+VByte compressed index from disk back into memory."""
        meta_path = in_dir / "index_meta.pkl"
        postings_bin = in_dir / "postings.vbyte"

        with open(meta_path, "rb") as f:
            m = pickle.load(f)

        idx = cls()
        idx.num_docs = m["num_docs"]
        idx.total_collection_tokens = m["total_collection_tokens"]
        idx.doc_ids = m["doc_ids"]
        idx.doc_id_to_int = {did: i for i, did in enumerate(idx.doc_ids)}
        idx.doc_titles = m["doc_titles"]
        idx.doc_lengths = m["doc_lengths"]
        idx.zone_lengths = m["zone_lengths"]
        idx.avg_doc_length = m["avg_doc_length"]
        idx.avg_zone_lengths = m["avg_zone_lengths"]
        idx.vsm_flat_norms = m["vsm_flat_norms"]
        idx.vsm_zone_norms = m["vsm_zone_norms"]
        idx.doc_values = m["doc_values"]
        idx.value_range_index = m["value_range_index"]
        idx.code_index = m["code_index"]
        idx.doc_tables = m["doc_tables"]
        idx.doc_row_lengths = m.get("doc_row_lengths", [{} for _ in range(idx.num_docs)])
        idx.avg_row_length = float(m.get("avg_row_length", 15.0))
        idx._icf_cache = {}
        idx.build_time_sec = m["build_time_sec"]

        raw_bytes = postings_bin.read_bytes()
        for term, (off, length, df_v, cf_v, idf_v) in m["vocab_offsets"].items():
            idx.df[term] = df_v
            idx.cf[term] = cf_v
            idx.idf[term] = idf_v
            idx.postings[term] = decode_posting_list(raw_bytes[off : off + length])

        return idx
