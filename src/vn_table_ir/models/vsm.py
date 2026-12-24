"""Paradigm 1 — Vector Space Model (VSM) Family (Huy — Chapter 3 & 4).

Models:
  1. VSMFlatRetriever (Baseline 1): Standard sublinear TF-IDF Cosine on flattened document text.
  2. VSMFieldRetriever: Zone-weighted TF-IDF Cosine across (OUTSIDE, HEADER, ROW_STUB, CELL).
  3. SVVSMRetriever (TSV-VSM): Fielded VSM + Unified Log-IDF/ICF Row-BM25, Value & Phrase signals.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from operator import itemgetter
from typing import Dict, List, Optional, Tuple

from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.models.base import BaseRetriever
from vn_table_ir.models.scoring_components import compute_tsv_components
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import Posting, QueryPlan, ScoreBreakdown, SearchResult


class VSMFlatRetriever(BaseRetriever):
    """Baseline 1: Sublinear TF-IDF Cosine Similarity on flattened documents."""

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        name: str = "VSM-Flat",
    ) -> None:
        super().__init__(index, query_processor, name=name)

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        if not plan.tokens:
            return []

        q_counts = Counter(plan.tokens)
        q_weights: Dict[str, float] = {}
        q_norm_sq = 0.0
        for term, qtf in q_counts.items():
            idf = self.index.idf.get(term)
            if idf is None:
                continue
            w_q = (1.0 + math.log(qtf)) * idf
            q_weights[term] = w_q
            q_norm_sq += w_q * w_q

        if not q_weights:
            return []
        q_norm = math.sqrt(q_norm_sq)

        dot_scores: Dict[int, float] = defaultdict(float)
        for term, w_q in q_weights.items():
            idf = self.index.idf[term]
            for p in self.index.postings.get(term, ()):
                w_d = (1.0 + math.log(p.tf)) * idf
                dot_scores[p.doc_int_id] += w_d * w_q

        flat_norms = self.index.vsm_flat_norms
        top_scored = heapq.nlargest(
            top_k,
            ((dot / (flat_norms[doc_int_id] * q_norm), doc_int_id) for doc_int_id, dot in dot_scores.items()),
            key=itemgetter(0),
        )
        results: List[SearchResult] = []
        for rank, (sc, doc_int_id) in enumerate(top_scored, start=1):
            bd = (
                ScoreBreakdown(
                    total_score=sc,
                    base_raw=sc,
                    base_norm=sc,
                    struct_score=0.0,
                    value_score=0.0,
                    phrase_score=0.0,
                )
                if explain
                else None
            )
            results.append(
                SearchResult(
                    doc_id=self.index.doc_ids[doc_int_id],
                    doc_int_id=doc_int_id,
                    score=sc,
                    rank=rank,
                    breakdown=bd,
                )
            )
        return results


class VSMFieldRetriever(BaseRetriever):
    """Zone-weighted TF-IDF Cosine across OUTSIDE, HEADER, ROW_STUB, CELL."""

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        zone_weights: Tuple[float, float, float, float] = (0.20, 0.35, 0.25, 0.20),
        name: str = "VSM-Field",
    ) -> None:
        super().__init__(index, query_processor, name=name)
        self.zone_weights = zone_weights

    def _score_base_candidates(
        self, plan: QueryPlan
    ) -> Tuple[Dict[int, float], Dict[str, float]]:
        q_counts = Counter(plan.tokens)
        q_weights: Dict[str, float] = {}
        q_norm_sq = 0.0
        for term, qtf in q_counts.items():
            idf = self.index.idf.get(term)
            if idf is None:
                continue
            w_q = (1.0 + math.log(qtf)) * idf
            q_weights[term] = w_q
            q_norm_sq += w_q * w_q

        if not q_weights:
            return {}, {}
        q_norm = math.sqrt(q_norm_sq)

        z0_dot: Dict[int, float] = defaultdict(float)
        z1_dot: Dict[int, float] = defaultdict(float)
        z2_dot: Dict[int, float] = defaultdict(float)
        z3_dot: Dict[int, float] = defaultdict(float)
        touched: set = set()

        for term, w_q in q_weights.items():
            idf = self.index.idf[term]
            for p in self.index.postings.get(term, ()):
                did = p.doc_int_id
                touched.add(did)
                t0, t1, t2, t3 = p.zone_tfs
                if t0:
                    z0_dot[did] += (1.0 + math.log(t0)) * idf * w_q
                if t1:
                    z1_dot[did] += (1.0 + math.log(t1)) * idf * w_q
                if t2:
                    z2_dot[did] += (1.0 + math.log(t2)) * idf * w_q
                if t3:
                    z3_dot[did] += (1.0 + math.log(t3)) * idf * w_q

        l0, l1, l2, l3 = self.zone_weights
        znorms = self.index.vsm_zone_norms
        scores: Dict[int, float] = {}
        for did in touched:
            s = 0.0
            if did in z0_dot:
                s += l0 * (z0_dot[did] / (znorms[0, did] * q_norm))
            if did in z1_dot:
                s += l1 * (z1_dot[did] / (znorms[1, did] * q_norm))
            if did in z2_dot:
                s += l2 * (z2_dot[did] / (znorms[2, did] * q_norm))
            if did in z3_dot:
                s += l3 * (z3_dot[did] / (znorms[3, did] * q_norm))
            scores[did] = s
        return scores, q_weights

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        scores, _ = self._score_base_candidates(plan)
        if not scores:
            return []
        ranked = heapq.nlargest(top_k, scores.items(), key=itemgetter(1))
        return [
            SearchResult(
                doc_id=self.index.doc_ids[did],
                doc_int_id=did,
                score=sc,
                rank=r,
                breakdown=(
                    ScoreBreakdown(sc, sc, sc, 0.0, 0.0, 0.0) if explain else None
                ),
            )
            for r, (did, sc) in enumerate(ranked, start=1)
        ]


class SVVSMRetriever(VSMFieldRetriever):
    """Proposed Table-Structure & Value Vector Space Model (TSV-VSM).

    Extends Fielded Cosine VSM with normalized log-IDF/ICF signals:
        RSV(d, q) = S_VSM-Field(d, q)
                  + (lam_phr * S_Phrase-IDF + lam_row * S_Row-BM25 + lam_val * S_ICF-Val) / sum_IDF(q)
    Demonstrates clean generalization across BOTH retrieval paradigms (VSM and BM25).
    """

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        zone_weights: Tuple[float, float, float, float] = (0.18, 0.34, 0.26, 0.22),
        lam_phr: float = 0.25,
        lam_row: float = 0.35,
        lam_val: float = 0.20,
        min_icf: float = 1.2,
        candidate_k: int = 150,
        name: str = "TSV-VSM (Proposed-VSM)",
    ) -> None:
        super().__init__(index, query_processor, zone_weights=zone_weights, name=name)
        self.lam_phr = lam_phr
        self.lam_row = lam_row
        self.lam_val = lam_val
        self.min_icf = min_icf
        self.candidate_k = candidate_k

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        base_scores, q_weights = self._score_base_candidates(plan)
        if not base_scores:
            return []

        vc_icfs = (
            [(vc, self.index.compute_value_icf(vc)) for vc in plan.value_constraints]
            if plan.value_constraints
            else []
        )

        # Top-K candidate selection + selective value-index recall
        sorted_base = heapq.nlargest(self.candidate_k, base_scores.items(), key=itemgetter(1))
        cand_ids = [did for did, _ in sorted_base]
        cand_set = set(cand_ids)

        if vc_icfs and any(icf >= 2.0 for _, icf in vc_icfs):
            val_cands = self.query_processor.retrieve_value_candidates(
                self.index, plan, max_per_constraint=120, min_icf=2.0
            )
            for did in val_cands:
                if did in base_scores and did not in cand_set:
                    cand_ids.append(did)
                    cand_set.add(did)

        unique_q = list(q_weights.keys())
        idf_sum = max(sum(self.index.idf[t] for t in unique_q), 1.0)

        cand_postings: Dict[int, Dict[str, Posting]] = defaultdict(dict)
        for term in unique_q:
            for p in self.index.postings.get(term, ()):
                if p.doc_int_id in cand_set:
                    cand_postings[p.doc_int_id][term] = p

        max_base = max(sorted_base[0][1], 1e-9) if sorted_base else 1.0

        scored: List[Tuple[float, int, Optional[ScoreBreakdown]]] = []
        for did in cand_ids:
            b_raw = base_scores.get(did, 0.0)
            row_sc, val_sc, phr_sc, m_info = compute_tsv_components(
                index=self.index,
                doc_int_id=did,
                plan=plan,
                q_terms=unique_q,
                doc_postings=cand_postings[did],
                vc_icfs=vc_icfs,
                enable_row=True,
                enable_value=True,
                enable_phrase=True,
                min_icf=self.min_icf,
                explain=explain,
            )
            extra_norm = (
                self.lam_phr * phr_sc + self.lam_row * row_sc + self.lam_val * val_sc
            ) / idf_sum
            total = b_raw + extra_norm
            bd = (
                ScoreBreakdown(
                    total_score=total,
                    base_raw=b_raw,
                    base_norm=b_raw / max_base,
                    struct_score=row_sc,
                    value_score=val_sc,
                    phrase_score=phr_sc,
                    matched_cell=m_info,
                )
                if explain
                else None
            )
            scored.append((total, did, bd))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            SearchResult(
                doc_id=self.index.doc_ids[did],
                doc_int_id=did,
                score=sc,
                rank=r,
                breakdown=bd,
            )
            for r, (sc, did, bd) in enumerate(scored[:top_k], start=1)
        ]

    def get_config(self) -> Dict:
        return {
            "name": self.name,
            "zone_weights": self.zone_weights,
            "lam_phr": self.lam_phr,
            "lam_row": self.lam_row,
            "lam_val": self.lam_val,
            "min_icf": self.min_icf,
        }
