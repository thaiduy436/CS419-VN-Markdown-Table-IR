"""Unified Log-IDF/ICF Structure-, Value-, and Phrase-Aware Scoring Components (Huy — Ch. 4).

Computes three commensurable log-information-theoretic scoring signals directly on the
same BM25F IDF scale — eliminating the score-distortion caused by linear BM25/max rescaling
or uniform 1/|V_q| value averaging:

  1. S_Phrase-IDF(d, q): Same-coordinate consecutive bigram/phrase proximity weighted by
     mean term IDF (requires pos_{k+1} == pos_k + 1 inside the exact same (zone, tid, r, c)).
  2. S_Row-BM25(d, q): Probabilistic 2D Row-Schema BM25 evaluating the single best row r in
     table t that jointly matches entity (row stub / cells) and table schema (column headers),
     with length normalization by avg_row_length and a cross-axis synergy factor when both
     row-only and header-only query terms fire simultaneously.
  3. S_ICF-Val(d, q): Selectivity-weighted, strictly type-safe numeric, temporal, unit, and
     code matching weighted by Inverse Constraint Frequency ICF(v) = log((N+1)/(df(v)+1))
     plus active row and matched-column alignment multipliers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from vn_table_ir.inverted_index import CoordinateInvertedIndex, TableSchemaMeta
from vn_table_ir.schemas import (
    Comparator,
    MatchedCellInfo,
    NormalizedValue,
    Posting,
    QueryPlan,
)


# Temporal & code dimensions strictly require identical dimension matching
_STRICT_EXACT_DIMS: Set[str] = {
    "CODE",
    "DATE_ORD",
    "YM_ORD",
    "MD_ORD",
    "YQ_ORD",
    "TIME_YEAR",
}
_INEQUALITY_OR_RANGE: Set[Comparator] = {
    Comparator.GT,
    Comparator.GTE,
    Comparator.LT,
    Comparator.LTE,
    Comparator.RANGE,
}


def unit_compatibility(q_val: NormalizedValue, d_val: NormalizedValue) -> float:
    """Return strictly type-safe dimension compatibility multiplier in [0, 1].

    Rules:
      - Exact same dimension: 1.0
      - Temporal / Code dimensions: 0.0 for any cross-dimension pair
      - Inequalities / Ranges (>, >=, <, <=, range): 0.0 for cross-dimension pairs
        (prevents e.g. 'dưới 12,000,000 VND' from matching bare NUMBER '25'!)
      - Continuous equality/approx between explicit non-duration unit and bare NUMBER: 0.45
    """
    if q_val.dimension == d_val.dimension:
        return 1.0
    if q_val.dimension in _STRICT_EXACT_DIMS or d_val.dimension in _STRICT_EXACT_DIMS:
        return 0.0
    if q_val.comparator in _INEQUALITY_OR_RANGE:
        return 0.0
    if q_val.dimension == "DUR_DAY" or d_val.dimension == "DUR_DAY":
        return 0.0
    if q_val.dimension == "NUMBER" or d_val.dimension == "NUMBER":
        return 0.45
    return 0.0


def match_single_value(q_val: NormalizedValue, d_val: NormalizedValue) -> float:
    """Compute strictly type-safe value match score phi(v, u) in [0, 1]."""
    compat = unit_compatibility(q_val, d_val)
    if compat <= 0.0:
        return 0.0

    # Identifier codes (exact normalized string match)
    if q_val.dimension == "CODE":
        return 1.0 if (q_val.code_str and q_val.code_str == d_val.code_str) else 0.0

    # Multi-granularity temporal dimensions (DATE_ORD, YM_ORD, MD_ORD, YQ_ORD, TIME_YEAR)
    if q_val.dimension in _STRICT_EXACT_DIMS:
        if q_val.comparator == Comparator.EQ:
            return 1.0 if abs(d_val.value - q_val.value) < 0.5 else 0.0
        if q_val.comparator == Comparator.APPROX:
            if q_val.dimension == "DATE_ORD":
                diff_days = abs(d_val.value - q_val.value)
                return math.exp(-0.5 * (diff_days / 3.0) ** 2) if diff_days <= 14 else 0.0
            return 1.0 if abs(d_val.value - q_val.value) < 0.5 else 0.0
        if q_val.comparator == Comparator.GT:
            return 1.0 if d_val.value > q_val.value else 0.0
        if q_val.comparator == Comparator.GTE:
            return 1.0 if d_val.value >= q_val.value else 0.0
        if q_val.comparator == Comparator.LT:
            return 1.0 if d_val.value < q_val.value else 0.0
        if q_val.comparator == Comparator.LTE:
            return 1.0 if d_val.value <= q_val.value else 0.0
        if q_val.comparator == Comparator.RANGE and q_val.value_high is not None:
            return 1.0 if q_val.value <= d_val.value <= q_val.value_high else 0.0
        return 0.0

    # Continuous numeric dimensions (currency, mass, power, freq, score, %, counts...)
    u = d_val.value
    v = q_val.value
    scale = max(abs(v), 1e-9)

    if q_val.comparator == Comparator.EQ:
        if d_val.comparator == Comparator.RANGE and d_val.value_high is not None:
            if d_val.value <= v <= d_val.value_high:
                return compat
        rel_err = abs(u - v) / scale
        if rel_err <= 1e-6:
            return compat
        if rel_err > 0.10:
            return 0.0
        return compat * math.exp(-0.5 * (rel_err / 0.03) ** 2)

    if q_val.comparator == Comparator.APPROX:
        if d_val.comparator == Comparator.RANGE and d_val.value_high is not None:
            if d_val.value <= v <= d_val.value_high:
                return compat
        rel_err = abs(u - v) / scale
        if rel_err > 0.25:
            return 0.0
        return compat * math.exp(-0.5 * (rel_err / 0.10) ** 2)

    if q_val.comparator == Comparator.GT:
        u_cmp = d_val.value_high if d_val.value_high is not None else u
        return compat if u_cmp > v else 0.0

    if q_val.comparator == Comparator.GTE:
        u_cmp = d_val.value_high if d_val.value_high is not None else u
        return compat if u_cmp >= v - 1e-9 else 0.0

    if q_val.comparator == Comparator.LT:
        return compat if u < v else 0.0

    if q_val.comparator == Comparator.LTE:
        return compat if u <= v + 1e-9 else 0.0

    if q_val.comparator == Comparator.RANGE and q_val.value_high is not None:
        v_hi = q_val.value_high
        if d_val.comparator == Comparator.RANGE and d_val.value_high is not None:
            return compat if max(v, d_val.value) <= min(v_hi, d_val.value_high) else 0.0
        return compat if v <= u <= v_hi else 0.0

    return 0.0


def compute_tsv_components(
    index: CoordinateInvertedIndex,
    doc_int_id: int,
    plan: QueryPlan,
    q_terms: Sequence[str],
    doc_postings: Dict[str, Posting],
    vc_icfs: Sequence[Tuple[NormalizedValue, float]],
    enable_row: bool = True,
    enable_value: bool = True,
    enable_phrase: bool = True,
    min_icf: float = 1.2,
    k1_row: float = 1.2,
    b_row: float = 0.5,
    explain: bool = False,
) -> Tuple[float, float, float, Optional[MatchedCellInfo]]:
    """Compute commensurable log-IDF/ICF components:
        (row_bm25_score, icf_val_score, phrase_idf_score, matched_cell_info).
    """
    tables: List[TableSchemaMeta] = index.doc_tables[doc_int_id]
    doc_vals: List[NormalizedValue] = index.doc_values[doc_int_id]

    # 1. Organize coordinate occurrences from candidate's matched postings
    need_table_map = enable_row or enable_value or explain
    hdr_term_tf: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    hdr_col_terms: Dict[int, Dict[int, Set[str]]] = defaultdict(lambda: defaultdict(set))
    row_term_tf: Dict[Tuple[int, int], Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    cell_terms: Dict[Tuple[int, int, int], Set[str]] = defaultdict(set)

    coord_positions: Dict[Tuple[str, int, int, int, int], Set[int]] = defaultdict(set)
    term_coords: Dict[str, Set[Tuple[int, int, int, int]]] = defaultdict(set)

    for term, posting in doc_postings.items():
        for z, tid, r, c, pos in posting.occurrences:
            if enable_phrase:
                coord = (z, tid, r, c)
                term_coords[term].add(coord)
                coord_positions[(term, z, tid, r, c)].add(pos)

            if need_table_map and tid >= 0:
                if z == 1:
                    hdr_term_tf[tid][term] += 1
                    hdr_col_terms[tid][c].add(term)
                elif z == 2 and r >= 0:
                    row_term_tf[(tid, r)][term][0] += 1
                    if explain:
                        cell_terms[(tid, r, c)].add(term)
                elif z == 3 and r >= 0:
                    row_term_tf[(tid, r)][term][1] += 1
                    if explain:
                        cell_terms[(tid, r, c)].add(term)

    # 2. Probabilistic 2D Row-Schema BM25 (IDF scale)
    row_bm25_score = 0.0
    best_tid = -1
    best_row = -1
    best_col = -1

    if need_table_map and tables:
        active_tids = set(hdr_term_tf.keys()) | {tid for tid, _ in row_term_tf.keys()}
        rows_by_tid: Dict[int, List[int]] = defaultdict(list)
        for tid, r in row_term_tf.keys():
            rows_by_tid[tid].append(r)

        avg_rl = max(index.avg_row_length, 1.0)
        rl_map = index.doc_row_lengths[doc_int_id] if doc_int_id < len(index.doc_row_lengths) else {}
        idf_map = index.idf

        for tid in active_tids:
            h_tf = hdr_term_tf.get(tid, {})
            rows_in_t = rows_by_tid.get(tid) or [-1]
            for r in rows_in_t:
                rt_map = row_term_tf.get((tid, r), {}) if r >= 0 else {}
                rlen = float(rl_map.get((tid, r), avg_rl)) if r >= 0 else avg_rl
                norm_r = (1.0 - b_row) + b_row * (rlen / avg_rl)

                s_r = 0.0
                row_only_terms = 0
                hdr_only_terms = 0
                for term in q_terms:
                    pair = rt_map.get(term)
                    st_tf = pair[0] if pair is not None else 0
                    cl_tf = pair[1] if pair is not None else 0
                    ht_tf = h_tf.get(term, 0)

                    if st_tf or cl_tf:
                        if not ht_tf:
                            row_only_terms += 1
                    elif ht_tf:
                        hdr_only_terms += 1

                    eff_tf = (1.6 * st_tf + 1.2 * cl_tf) / norm_r + 0.9 * ht_tf
                    if eff_tf > 0.0:
                        s_r += idf_map[term] * (eff_tf * (k1_row + 1.0)) / (eff_tf + k1_row)

                # True 2D cross-axis synergy: disjoint row-entity AND column-header terms hit on ONE row
                if row_only_terms > 0 and hdr_only_terms > 0:
                    s_r *= 1.15

                if s_r > row_bm25_score:
                    row_bm25_score = s_r
                    best_tid = tid
                    best_row = r

        if best_tid >= 0 and hdr_col_terms.get(best_tid):
            best_col = max(
                hdr_col_terms[best_tid].keys(),
                key=lambda col_i: sum(idf_map.get(t, 0.0) for t in hdr_col_terms[best_tid][col_i]),
            )

    out_row_score = row_bm25_score if enable_row else 0.0

    # 3. Same-Coordinate Positional Phrase IDF Score
    phrase_idf_score = 0.0
    if enable_phrase and plan.phrases:
        idf_map = index.idf
        for ph in plan.phrases:
            if len(ph) < 2 or not all(t in term_coords for t in ph):
                continue
            common_coords = set(term_coords[ph[0]])
            for tok in ph[1:]:
                common_coords &= term_coords[tok]
                if not common_coords:
                    break
            if not common_coords:
                continue

            found_exact = False
            in_table = False
            for (z, tid, r, c) in common_coords:
                cur_pos = coord_positions[(ph[0], z, tid, r, c)]
                ok = True
                for tok in ph[1:]:
                    nxt_pos = coord_positions[(tok, z, tid, r, c)]
                    cur_pos = {p + 1 for p in cur_pos if (p + 1) in nxt_pos}
                    if not cur_pos:
                        ok = False
                        break
                if ok:
                    found_exact = True
                    if tid >= 0:
                        in_table = True
                        break
            if found_exact:
                mean_idf = sum(idf_map.get(t, 0.0) for t in ph) / len(ph)
                phrase_idf_score += mean_idf * (1.0 if in_table else 0.85)

    # 4. ICF-Weighted Strictly Type-Safe Value Matching Score
    icf_val_score = 0.0
    matched_val_strs: List[str] = []

    if enable_value and vc_icfs and doc_vals:
        for vc, icf in vc_icfs:
            if icf < min_icf:
                continue
            best_m = 0.0
            best_dv: Optional[NormalizedValue] = None
            for dv in doc_vals:
                raw_m = match_single_value(vc, dv)
                if raw_m <= 0.0:
                    continue
                if dv.table_id == best_tid and best_row >= 0 and dv.row == best_row:
                    row_align = 1.0
                elif dv.table_id >= 0:
                    row_align = 0.70
                else:
                    row_align = 0.45

                if dv.table_id >= 0 and dv.col >= 0 and hdr_col_terms.get(dv.table_id, {}).get(dv.col):
                    col_align = 1.20
                else:
                    col_align = 0.85

                m_w = raw_m * row_align * col_align
                if m_w > best_m:
                    best_m = m_w
                    best_dv = dv

            if best_m > 0.0:
                capped_m = min(1.0, best_m)
                icf_val_score += icf * capped_m
                if explain and best_dv is not None:
                    coord_tag = (
                        f"T{best_dv.table_id}[r={best_dv.row},c={best_dv.col}]"
                        if best_dv.table_id >= 0
                        else "OUTSIDE"
                    )
                    matched_val_strs.append(
                        f"{vc.raw_text} ↔ {best_dv.raw_text} ({vc.dimension} @ {coord_tag}, ICF={icf:.2f}, m={capped_m:.2f})"
                    )

    # 5. Build Explainability Metadata (only when requested)
    matched_info: Optional[MatchedCellInfo] = None
    if explain and best_tid >= 0 and best_tid < len(tables):
        tbl_meta = tables[best_tid]
        h_txt = tbl_meta.headers[best_col] if (0 <= best_col < len(tbl_meta.headers)) else ""
        r_terms = sorted(row_term_tf.get((best_tid, best_row), {}).keys()) if best_row >= 0 else []
        c_terms = sorted(hdr_col_terms.get(best_tid, {}).get(best_col, set()))
        cell_t = sorted(cell_terms.get((best_tid, best_row, best_col), set()))
        matched_info = MatchedCellInfo(
            table_id=best_tid,
            best_row=best_row,
            best_col=best_col,
            row_matched_terms=r_terms,
            col_matched_terms=c_terms,
            cell_matched_terms=cell_t,
            matched_values=matched_val_strs,
            header_text=h_txt,
        )

    return out_row_score, icf_val_score, phrase_idf_score, matched_info
