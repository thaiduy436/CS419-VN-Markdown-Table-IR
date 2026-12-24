"""Paradigm 2 — Probabilistic & Language Model Family (Huy — Chapter 3 & 4).

Models covering CS419 Chapter 4 completely + Full Ablation Ladder:
  1. QueryLikelihoodRetriever (Chương 4.6): Unigram Language Model with Dirichlet Smoothing.
  2. BM25FlatRetriever (Baseline 2 — Chương 4.4): Standard Okapi BM25 on flattened text.
  3. BM25FRetriever (Ablation 1 — Robertson & Zaragoza 2009): Fielded BM25F across 4 zones.
  4. StructuredValueBM25FRetriever:
       - Mode P-BM25F   (Ablation): BM25F + Phrase-IDF
       - Mode RP-BM25F  (Ablation): BM25F + Phrase-IDF + 2D Row-BM25
       - Mode TSV-BM25  (Proposed): BM25F + Phrase-IDF + 2D Row-BM25 + ICF-Val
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


class QueryLikelihoodRetriever(BaseRetriever):
    """Unigram Language Model with Dirichlet Prior Smoothing (CS419 Chương 4.6).

    RSV_QL(d, q) = sum_{t in q} log( (tf(t, d) + mu * P(t|C)) / (|d| + mu) )
                 = sum_{t in q & d} log(1 + tf(t, d) / (mu * P(t|C))) + |q| * log(mu / (|d| + mu)) + const
    """

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        mu: float = 1000.0,
        name: str = "QL-Dirichlet",
    ) -> None:
        super().__init__(index, query_processor, name=name)
        self.mu = mu

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        if not plan.tokens:
            return []

        q_counts = Counter(t for t in plan.tokens if t in self.index.postings)
        if not q_counts:
            return []

        total_c = max(self.index.total_collection_tokens, 1)
        q_len = sum(q_counts.values())
        mu = self.mu
        doc_lens = self.index.doc_lengths

        acc: Dict[int, float] = defaultdict(float)
        for term, qtf in q_counts.items():
            p_c = max(self.index.cf.get(term, 1) / total_c, 1e-12)
            denom = mu * p_c
            for p in self.index.postings[term]:
                acc[p.doc_int_id] += qtf * math.log(1.0 + p.tf / denom)

        top_scored = heapq.nlargest(
            top_k,
            ((partial + q_len * math.log(mu / (float(doc_lens[did]) + mu)), did) for did, partial in acc.items()),
            key=itemgetter(0),
        )
        return [
            SearchResult(
                doc_id=self.index.doc_ids[did],
                doc_int_id=did,
                score=sc,
                rank=r,
                breakdown=ScoreBreakdown(sc, sc, 0.0, 0.0, 0.0, 0.0) if explain else None,
            )
            for r, (sc, did) in enumerate(top_scored, start=1)
        ]


class BM25FlatRetriever(BaseRetriever):
    """Baseline 2: Standard Okapi BM25 on flattened Markdown documents (CS419 Chương 4.4)."""

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        k1: float = 1.2,
        b: float = 0.75,
        name: str = "BM25-Flat",
    ) -> None:
        super().__init__(index, query_processor, name=name)
        self.k1 = k1
        self.b = b

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        if not plan.tokens:
            return []

        q_counts = Counter(t for t in plan.tokens if t in self.index.postings)
        if not q_counts:
            return []

        k1 = self.k1
        b = self.b
        avgdl = max(self.index.avg_doc_length, 1.0)
        doc_lens = self.index.doc_lengths

        scores: Dict[int, float] = defaultdict(float)
        for term, qtf in q_counts.items():
            idf = self.index.idf[term]
            # Query-term weight (slight sublinear weight for repeated query terms)
            qw = 1.0 + 0.5 * math.log(qtf) if qtf > 1 else 1.0
            for p in self.index.postings[term]:
                dl = float(doc_lens[p.doc_int_id])
                tf = float(p.tf)
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[p.doc_int_id] += qw * idf * (tf * (k1 + 1.0)) / denom

        ranked = heapq.nlargest(top_k, scores.items(), key=itemgetter(1))
        return [
            SearchResult(
                doc_id=self.index.doc_ids[did],
                doc_int_id=did,
                score=sc,
                rank=r,
                breakdown=ScoreBreakdown(sc, sc, 1.0, 0.0, 0.0, 0.0) if explain else None,
            )
            for r, (did, sc) in enumerate(ranked, start=1)
        ]


class BM25FRetriever(BaseRetriever):
    """Ablation 1: Multi-Field BM25F (Robertson & Zaragoza, 2009 — CS419 Ref #4)
    across the 4 Markdown structural zones: (OUTSIDE, HEADER, ROW_STUB, CELL).
    """

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        k1: float = 1.4,
        zone_weights: Tuple[float, float, float, float] = (1.0, 2.4, 1.9, 1.3),
        zone_b: Tuple[float, float, float, float] = (0.65, 0.45, 0.55, 0.70),
        name: str = "BM25F (Fielded)",
    ) -> None:
        super().__init__(index, query_processor, name=name)
        self.k1 = k1
        self.zone_weights = zone_weights
        self.zone_b = zone_b

    def _score_bm25f_candidates(
        self, plan: QueryPlan
    ) -> Tuple[Dict[int, float], Counter]:
        q_counts = Counter(t for t in plan.tokens if t in self.index.postings)
        if not q_counts:
            return {}, q_counts

        k1 = self.k1
        w0, w1, w2, w3 = self.zone_weights
        b0, b1, b2, b3 = self.zone_b
        z_lens = self.index.zone_lengths
        avg0, avg1, avg2, avg3 = self.index.avg_zone_lengths

        scores: Dict[int, float] = defaultdict(float)
        for term, qtf in q_counts.items():
            idf = self.index.idf[term]
            qw = 1.0 + 0.5 * math.log(qtf) if qtf > 1 else 1.0
            for p in self.index.postings[term]:
                did = p.doc_int_id
                t0, t1, t2, t3 = p.zone_tfs
                pseudo_tf = 0.0
                if t0:
                    pseudo_tf += w0 * t0 / ((1.0 - b0) + b0 * (float(z_lens[0, did]) / avg0))
                if t1:
                    pseudo_tf += w1 * t1 / ((1.0 - b1) + b1 * (float(z_lens[1, did]) / avg1))
                if t2:
                    pseudo_tf += w2 * t2 / ((1.0 - b2) + b2 * (float(z_lens[2, did]) / avg2))
                if t3:
                    pseudo_tf += w3 * t3 / ((1.0 - b3) + b3 * (float(z_lens[3, did]) / avg3))
                if pseudo_tf > 0.0:
                    scores[did] += qw * idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1)

        return scores, q_counts

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        scores, _ = self._score_bm25f_candidates(plan)
        if not scores:
            return []
        ranked = heapq.nlargest(top_k, scores.items(), key=itemgetter(1))
        max_sc = ranked[0][1] if ranked else 1.0
        return [
            SearchResult(
                doc_id=self.index.doc_ids[did],
                doc_int_id=did,
                score=sc,
                rank=r,
                breakdown=(
                    ScoreBreakdown(sc, sc, sc / max(max_sc, 1e-9), 0.0, 0.0, 0.0)
                    if explain
                    else None
                ),
            )
            for r, (did, sc) in enumerate(ranked, start=1)
        ]


class StructuredValueBM25FRetriever(BM25FRetriever):
    """Proposed Unified Log-IDF/ICF Table-Structure & Value BM25F (TSV-BM25)
    plus clean 1-variable-per-step ablation modes:
      - P-BM25F  (+Phrase-IDF): enable_phrase=True, enable_row=False, enable_value=False
      - RP-BM25F (+Row-BM25 2D): enable_phrase=True, enable_row=True, enable_value=False
      - TSV-BM25 (+ICF-Val Full): enable_phrase=True, enable_row=True, enable_value=True

    RSV(d, q) = S_BM25F(d, q)
              + lam_phr * S_Phrase-IDF(d, q)
              + lam_row * S_Row-BM25(d, q)
              + lam_val * S_ICF-Val(d, q)
    """

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        k1: float = 1.2,
        zone_weights: Tuple[float, float, float, float] = (1.0, 2.5, 1.5, 1.0),
        zone_b: Tuple[float, float, float, float] = (0.65, 0.45, 0.55, 0.70),
        lam_phr: float = 0.25,
        lam_row: float = 0.35,
        lam_val: float = 0.20,
        min_icf: float = 1.2,
        enable_phrase: bool = True,
        enable_row: bool = True,
        enable_value: bool = True,
        candidate_k: int = 150,
        name: str = "TSV-BM25 (+ICF-Val Full)",
    ) -> None:
        super().__init__(
            index,
            query_processor,
            k1=k1,
            zone_weights=zone_weights,
            zone_b=zone_b,
            name=name,
        )
        self.lam_phr = lam_phr
        self.lam_row = lam_row
        self.lam_val = lam_val
        self.min_icf = min_icf
        self.enable_phrase = enable_phrase
        self.enable_row = enable_row
        self.enable_value = enable_value
        self.candidate_k = candidate_k

    def search_plan(
        self, plan: QueryPlan, top_k: int = 10, explain: bool = False
    ) -> List[SearchResult]:
        base_scores, q_counts = self._score_bm25f_candidates(plan)
        if not base_scores and not (self.enable_value and plan.value_constraints):
            return []

        # Precompute O(log M) ICF for each value constraint once per query
        vc_icfs = (
            [(vc, self.index.compute_value_icf(vc)) for vc in plan.value_constraints]
            if (self.enable_value and plan.value_constraints)
            else []
        )

        # Stage 1: Top-K lexical candidates + selective Typed Value Index recall (ICF >= 2.0)
        sorted_base = heapq.nlargest(self.candidate_k, base_scores.items(), key=itemgetter(1))
        cand_ids = [did for did, _ in sorted_base]
        cand_set = set(cand_ids)

        if self.enable_value and vc_icfs and any(icf >= 2.0 for _, icf in vc_icfs):
            val_cands = self.query_processor.retrieve_value_candidates(
                self.index, plan, max_per_constraint=150, min_icf=2.0
            )
            for did in val_cands:
                if (did in base_scores or not q_counts) and did not in cand_set:
                    cand_ids.append(did)
                    cand_set.add(did)

        if not cand_ids:
            return []

        unique_q = list(q_counts.keys())
        # Gather matched coordinate postings ONLY for candidates
        cand_postings: Dict[int, Dict[str, Posting]] = defaultdict(dict)
        for term in unique_q:
            for p in self.index.postings.get(term, ()):
                if p.doc_int_id in cand_set:
                    cand_postings[p.doc_int_id][term] = p

        max_base = max(sorted_base[0][1], 1e-9) if sorted_base else 1.0
        eff_phr = self.lam_phr if self.enable_phrase else 0.0
        eff_row = self.lam_row if self.enable_row else 0.0
        eff_val = self.lam_val if (self.enable_value and vc_icfs) else 0.0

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
                enable_row=self.enable_row,
                enable_value=self.enable_value,
                enable_phrase=self.enable_phrase,
                min_icf=self.min_icf,
                explain=explain,
            )

            total = b_raw + eff_phr * phr_sc + eff_row * row_sc + eff_val * val_sc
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
            "k1": self.k1,
            "zone_weights": self.zone_weights,
            "zone_b": self.zone_b,
            "lam_phr": self.lam_phr,
            "lam_row": self.lam_row,
            "lam_val": self.lam_val,
            "min_icf": self.min_icf,
            "enable_phrase": self.enable_phrase,
            "enable_row": self.enable_row,
            "enable_value": self.enable_value,
        }
