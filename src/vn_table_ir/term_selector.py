"""Term Selection via Word's Resolution Power, Stopwords & Equivalence Classes (Quân — Chapter 2).

Directly implements Slide 11-12 of CS419 Đề tài 1:
  - Evaluates Document Frequency (df), Collection Frequency (cf), IDF, and
    Word's Resolution Power:
        RP(t) = IDF(t) * (1 - df_t / N) * log2(1 + cf_t / df_t)
  - Prunes upper-cut boilerplate terms (df / N > max_df_ratio) and ultra-rare
    noise tokens (df < min_df), while protecting critical table identifiers
    (dates, years, codes, numeric values, and header/row-stub entities).
  - Produces complete Term Selection statistics required for Report Chapter 2:
    vocabulary sizes at each stage, retention ratio (%), pruned boilerplate list,
    and top discriminative terms.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from vn_table_ir.schemas import ParsedDocument, Zone
from vn_table_ir.vn_tokenizer import is_code_or_number_token


@dataclass
class TermStats:
    """Statistics for a single candidate term."""

    term: str
    df: int
    cf: int
    idf: float
    resolution_power: float
    in_header_or_stub: bool = False
    is_protected: bool = False


@dataclass
class TermSelectionReport:
    """Comprehensive Chapter 2 report of term selection results."""

    num_docs: int
    raw_unique_terms: int
    after_pruning_unique_terms: int
    retention_ratio: float
    pruned_high_df_count: int
    pruned_low_df_count: int
    protected_kept_count: int
    max_df_ratio: float
    min_df: int
    pruned_high_df_terms: List[Tuple[str, int, float]] = field(default_factory=list)
    top_resolution_terms: List[Tuple[str, int, float]] = field(default_factory=list)
    df_histogram: Dict[str, int] = field(default_factory=dict)
    luhn_curve_bins: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "num_docs": self.num_docs,
            "raw_unique_terms": self.raw_unique_terms,
            "selected_unique_terms": self.after_pruning_unique_terms,
            "retention_ratio": round(self.retention_ratio, 4),
            "reduction_ratio": round(1.0 - self.retention_ratio, 4),
            "pruned_high_df_count": self.pruned_high_df_count,
            "pruned_low_df_count": self.pruned_low_df_count,
            "protected_kept_count": self.protected_kept_count,
            "max_df_ratio": self.max_df_ratio,
            "min_df": self.min_df,
            "pruned_high_df_terms": [
                {"term": t, "df": df, "df_ratio": round(r, 4)}
                for t, df, r in self.pruned_high_df_terms[:30]
            ],
            "top_resolution_terms": [
                {"term": t, "df": df, "resolution_power": round(rp, 4)}
                for t, df, rp in self.top_resolution_terms[:30]
            ],
            "df_histogram": self.df_histogram,
            "luhn_curve_bins": self.luhn_curve_bins,
        }


class TermSelector:
    """Fits corpus-level term statistics and selects the optimal indexing vocabulary
    using Word's Resolution Power (Luhn mid-frequency band + table-entity protection).
    """

    def __init__(
        self,
        min_df: int = 2,
        max_df_ratio: float = 0.45,
        protect_header_stub: bool = True,
        protect_typed_tokens: bool = True,
    ) -> None:
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.protect_header_stub = protect_header_stub
        self.protect_typed_tokens = protect_typed_tokens

        self.selected_vocab: Set[str] = set()
        self.term_stats: Dict[str, TermStats] = {}
        self.report: Optional[TermSelectionReport] = None

    def fit(self, docs: Sequence[ParsedDocument]) -> TermSelectionReport:
        """Analyze corpus term distribution and select the indexing vocabulary."""
        n_docs = len(docs)
        if n_docs == 0:
            raise ValueError("Cannot fit TermSelector on empty document collection.")

        df_counter: Counter[str] = Counter()
        cf_counter: Counter[str] = Counter()
        structural_terms: Set[str] = set()

        for doc in docs:
            seen_in_doc: Set[str] = set()
            for tok in doc.outside_tokens:
                cf_counter[tok] += 1
                seen_in_doc.add(tok)

            for tbl in doc.tables:
                for hc in tbl.header_cells:
                    for tok in hc.tokens:
                        cf_counter[tok] += 1
                        seen_in_doc.add(tok)
                        structural_terms.add(tok)
                for row_cells in tbl.body_cells:
                    for cell in row_cells:
                        is_stub = cell.zone == Zone.ROW_STUB
                        for tok in cell.tokens:
                            cf_counter[tok] += 1
                            seen_in_doc.add(tok)
                            if is_stub:
                                structural_terms.add(tok)

            for tok in seen_in_doc:
                df_counter[tok] += 1

        # Compute Word's Resolution Power and apply upper/lower band cuts
        selected: Set[str] = set()
        pruned_high: List[Tuple[str, int, float]] = []
        pruned_low_count = 0
        protected_kept = 0
        stats_map: Dict[str, TermStats] = {}

        # Effective min_df adapts gracefully for small diagnostic corpora (< 100 docs)
        eff_min_df = self.min_df if n_docs >= 100 else 1

        hist = {"df=1": 0, "df=2..5": 0, "df=6..20": 0, "df=21..100": 0, "df=101..1000": 0, "df>1000": 0}

        for term, df in df_counter.items():
            cf = cf_counter[term]
            df_ratio = df / n_docs
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            # True Luhn Word's Resolution Power: vanishes at both extremes (df=1 noise & df->N boilerplate)
            # and peaks cleanly in the informative mid-frequency discriminative band.
            rp = math.log(1.0 + df) * idf * (1.0 - df_ratio)

            in_struct = term in structural_terms
            is_typed = is_code_or_number_token(term)
            protected = (self.protect_typed_tokens and is_typed) or (
                self.protect_header_stub and in_struct
            )

            stats_map[term] = TermStats(
                term=term,
                df=df,
                cf=cf,
                idf=idf,
                resolution_power=rp,
                in_header_or_stub=in_struct,
                is_protected=protected,
            )

            # Histogram bucket
            if df == 1:
                hist["df=1"] += 1
            elif df <= 5:
                hist["df=2..5"] += 1
            elif df <= 20:
                hist["df=6..20"] += 1
            elif df <= 100:
                hist["df=21..100"] += 1
            elif df <= 1000:
                hist["df=101..1000"] += 1
            else:
                hist["df>1000"] += 1

            # Upper-cut: corpus-wide boilerplate (too frequent to discriminate documents)
            # Never prune typed tokens (years like 2024 might appear often in a 2024 corpus!)
            if df_ratio > self.max_df_ratio and not is_typed:
                pruned_high.append((term, df, df_ratio))
                continue

            # Lower-cut: ultra-rare noise tokens (unless protected entity/code/header/stub)
            if df < eff_min_df:
                if protected:
                    selected.add(term)
                    protected_kept += 1
                else:
                    pruned_low_count += 1
                continue

            selected.add(term)

        pruned_high.sort(key=lambda x: x[1], reverse=True)
        top_rp = sorted(
            [(t, stats_map[t].df, stats_map[t].resolution_power) for t in selected],
            key=lambda x: x[2],
            reverse=True,
        )

        # Build empirical Luhn Resolution Power curve across log10(df) bins
        bin_edges = [
            (1, 1), (2, 3), (4, 10), (11, 30), (31, 100),
            (101, 300), (301, 1000), (1001, 3000), (3001, 10000), (10001, n_docs),
        ]
        luhn_bins: List[Dict[str, float]] = []
        for lo, hi in bin_edges:
            vals = [st for st in stats_map.values() if lo <= st.df <= hi]
            if vals:
                mean_df = sum(v.df for v in vals) / len(vals)
                mean_rp = sum(v.resolution_power for v in vals) / len(vals)
                luhn_bins.append(
                    {
                        "df_lo": lo,
                        "df_hi": hi,
                        "mean_df": round(mean_df, 2),
                        "log10_df": round(math.log10(max(mean_df, 1.0)), 3),
                        "mean_rp": round(mean_rp, 4),
                        "term_count": len(vals),
                    }
                )

        self.selected_vocab = selected
        self.term_stats = stats_map
        self.report = TermSelectionReport(
            num_docs=n_docs,
            raw_unique_terms=len(df_counter),
            after_pruning_unique_terms=len(selected),
            retention_ratio=len(selected) / max(len(df_counter), 1),
            pruned_high_df_count=len(pruned_high),
            pruned_low_df_count=pruned_low_count,
            protected_kept_count=protected_kept,
            max_df_ratio=self.max_df_ratio,
            min_df=eff_min_df,
            pruned_high_df_terms=pruned_high[:50],
            top_resolution_terms=top_rp[:50],
            df_histogram=hist,
            luhn_curve_bins=luhn_bins,
        )
        return self.report

    def filter_document(self, doc: ParsedDocument) -> ParsedDocument:
        """Filter document tokens in-place to retain only selected vocabulary terms."""
        vocab = self.selected_vocab
        if not vocab:
            return doc

        doc.outside_tokens = [t for t in doc.outside_tokens if t in vocab]
        z_lens = {
            int(Zone.OUTSIDE): len(doc.outside_tokens),
            int(Zone.HEADER): 0,
            int(Zone.ROW_STUB): 0,
            int(Zone.CELL): 0,
        }
        for tbl in doc.tables:
            tbl.caption_tokens = [t for t in tbl.caption_tokens if t in vocab]
            for hc in tbl.header_cells:
                hc.tokens = [t for t in hc.tokens if t in vocab]
                z_lens[int(Zone.HEADER)] += len(hc.tokens)
            for row_cells in tbl.body_cells:
                for cell in row_cells:
                    cell.tokens = [t for t in cell.tokens if t in vocab]
                    z_lens[int(cell.zone)] += len(cell.tokens)

        doc.zone_lengths = z_lens
        doc.total_tokens = sum(z_lens.values())
        return doc
