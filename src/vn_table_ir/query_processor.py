"""Vietnamese Structured Query Processor (Duy — Chapter 5.3).

Transforms a raw Vietnamese query into a rich QueryPlan:
  1. Quoted exact phrases (e.g., '"Rất tốt"') & salient adjacent bigrams for positional matching.
  2. Typed value constraints (numbers, currencies, percentages, dates, years, codes,
     inequalities >, <, >=, <=, ranges [a, b], approx ~).
  3. Canonical semantic terms aligned with the index vocabulary (including Equivalence Classes
     and canonical date/year/code tokens).
  4. Fast candidate document retrieval combining inverted index posting lists with
     O(log M) Typed Value Range lookups.
"""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.schemas import Comparator, QueryPlan
from vn_table_ir.value_normalizer import (
    extract_values_and_canonical_tokens,
    has_numeric_aggregation_intent,
)
from vn_table_ir.vn_tokenizer import VietnameseTokenizer


_QUOTED_PHRASE_RE = re.compile(r'["“”\'‘’]([^"“”\'‘’]{2,80})["“”\'‘’]')


_TEMPORAL_DIMS = ("DATE_ORD", "YM_ORD", "MD_ORD", "YQ_ORD", "TIME_YEAR")


class QueryProcessor:
    """Analyzes Vietnamese queries and retrieves candidate document IDs from the index."""

    def __init__(
        self,
        tokenizer: Optional[VietnameseTokenizer] = None,
        vocab: Optional[Set[str]] = None,
    ) -> None:
        self.tokenizer = tokenizer or VietnameseTokenizer()
        self.vocab = vocab

    def analyze(self, raw_query: str, query_id: str = "q0") -> QueryPlan:
        """Parse raw Vietnamese query into semantic terms, phrases, and value constraints."""
        # 1. Extract typed value constraints & canonical date/year/code tokens BEFORE stopword removal
        value_constraints, extra_canonical = extract_values_and_canonical_tokens(
            raw_query, parse_comparators=True
        )

        # 2. Extract explicit quoted phrases (e.g. "Rất tốt", "Quản lý khách hàng")
        explicit_phrases: List[List[str]] = []
        for m in _QUOTED_PHRASE_RE.finditer(raw_query):
            p_toks = self.tokenizer.tokenize(m.group(1), remove_stopwords=False)
            if len(p_toks) >= 2:
                explicit_phrases.append(p_toks)

        # 3. Tokenize full query (raw order preserved for adjacent content bigrams)
        raw_tokens = self.tokenizer.tokenize(raw_query, remove_stopwords=False)
        sem_tokens = self.tokenizer.tokenize(raw_query, remove_stopwords=True) + extra_canonical

        # Filter to index vocabulary if provided (fallback to raw sem_tokens if all pruned)
        if self.vocab is not None:
            filtered = [t for t in sem_tokens if t in self.vocab]
            if filtered:
                sem_tokens = filtered

        # 4. Build salient consecutive content bigrams for positional proximity
        # Pair adjacent informative tokens that were contiguous (or separated by at most 1 stopword)
        phrases: List[List[str]] = list(explicit_phrases)
        seen_phrases: Set[Tuple[str, ...]] = {tuple(p) for p in phrases}
        sw = self.tokenizer.stopwords

        informative_positions = [
            (i, tok)
            for i, tok in enumerate(raw_tokens)
            if tok not in sw and (self.vocab is None or tok in self.vocab)
        ]
        for k in range(len(informative_positions) - 1):
            pos_a, tok_a = informative_positions[k]
            pos_b, tok_b = informative_positions[k + 1]
            # Truly adjacent tokens in original query (distance == 1)
            if pos_b - pos_a == 1 and tok_a != tok_b:
                pair = (tok_a, tok_b)
                if pair not in seen_phrases:
                    seen_phrases.add(pair)
                    phrases.append([tok_a, tok_b])

        # 5. Classify query category
        if value_constraints:
            cat = "value_numeric"
        elif has_numeric_aggregation_intent(raw_query):
            cat = "structural"
        else:
            cat = "text_only"

        return QueryPlan(
            query_id=query_id,
            raw_query=raw_query,
            tokens=sem_tokens,
            raw_tokens=raw_tokens,
            phrases=phrases,
            value_constraints=value_constraints,
            query_category=cat,
        )

    def retrieve_value_candidates(
        self,
        index: CoordinateInvertedIndex,
        plan: QueryPlan,
        max_per_constraint: int = 250,
        min_icf: float = 2.0,
    ) -> Set[int]:
        """Use the Typed Value Index (O(log M) binary search) to recall documents satisfying
        selective (ICF >= min_icf) numeric, temporal, unit-converted, or code constraints.
        """
        cands: Set[int] = set()
        for vc in plan.value_constraints:
            icf = index.compute_value_icf(vc)
            if icf < min_icf:
                continue

            if vc.dimension == "CODE" and vc.code_str:
                for entry in index.code_index.get(vc.code_str, [])[:max_per_constraint]:
                    cands.add(entry[0])
                continue

            # Compute numeric / temporal search window [lo, hi]
            tol = max(abs(vc.value) * 0.10, 1e-6)
            if vc.comparator == Comparator.EQ:
                if vc.dimension in _TEMPORAL_DIMS:
                    lo, hi = vc.value - 0.1, vc.value + 0.1
                else:
                    lo, hi = vc.value - tol, vc.value + tol
            elif vc.comparator == Comparator.APPROX:
                if vc.dimension in _TEMPORAL_DIMS:
                    lo, hi = vc.value - 0.1, vc.value + 0.1
                else:
                    lo, hi = vc.value - tol * 2.0, vc.value + tol * 2.0
            elif vc.comparator == Comparator.RANGE:
                lo = vc.value
                hi = vc.value_high if vc.value_high is not None else vc.value
            elif vc.comparator in (Comparator.GT, Comparator.GTE):
                lo, hi = vc.value, None
            elif vc.comparator in (Comparator.LT, Comparator.LTE):
                lo, hi = None, vc.value
            else:
                lo, hi = vc.value - tol, vc.value + tol

            for hit in index.range_lookup(vc.dimension, lo, hi, max_hits=max_per_constraint):
                cands.add(hit[1])

            # Check dimensionless NUMBER bucket ONLY on exact EQ/APPROX for non-temporal/non-duration units
            if (
                vc.comparator in (Comparator.EQ, Comparator.APPROX)
                and vc.dimension not in ("NUMBER", "DUR_DAY")
                and vc.dimension not in _TEMPORAL_DIMS
            ):
                for hit in index.range_lookup("NUMBER", lo, hi, max_hits=max_per_constraint // 2):
                    cands.add(hit[1])

        return cands
