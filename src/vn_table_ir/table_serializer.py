"""Schema-Canonical Table Serialization & Coordinate-Grounded Row Evidence Compression (CoG-TabIR).

Provides a single unified representation bridge between the CS419 Fielded Coordinate Index
and GPU Dense Bi-Encoders / Cross-Encoder Rerankers:
  1. serialize_schema_canonical (SCT-Rep):
       Reuses MarkdownDocumentParser outputs (STT column removal, vertical empty-stub
       forward-fill, header unit inheritance) to linearize Vietnamese Markdown tables
       into clean schema-grounded text for Stage-1 dense bi-encoders.
  2. select_top_evidence_rows:
       Uses CoordinateInvertedIndex IDF statistics and strictly type-safe value matching
       (weighted by ICF) to identify the Top-m evidence rows inside a candidate document
       and emit deterministic Vietnamese symbolic verification tags ('KHỚP' / 'KHÔNG KHỚP').
  3. build_row_focused_evidence (Φ_Row / Φ_Row+Val):
       Compresses each candidate table to [Ngữ cảnh] + [Cấu trúc bảng] + [Top-m dòng
       liên quan nhất dạng Cột=Giá trị (Đơn vị)], optionally prepended with deterministic
       symbolic value verification tags, dramatically reducing Cross-Encoder input tokens
       while preserving row-column binding and quantitative correctness.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.models.scoring_components import match_single_value
from vn_table_ir.schemas import (
    COMPARATOR_SYMBOLS,
    Comparator,
    MarkdownTable,
    MatchedCellInfo,
    NormalizedValue,
    ParsedDocument,
    QueryPlan,
)


# Human-readable Vietnamese unit suffixes for header unit inheritance
_UNIT_DISPLAY: Dict[str, str] = {
    "CURRENCY_VND": "VND",
    "CURRENCY_USD": "USD",
    "PCT": "%",
    "LENGTH_M": "m",
    "MASS_KG": "kg",
    "AREA_M2": "m²",
    "VOLUME_L": "lít",
    "POWER_W": "W",
    "FREQ_HZ": "Hz",
    "VOLT_V": "V",
    "AMP_A": "A",
    "TEMP_C": "°C",
    "DATA_MB": "MB",
    "DUR_DAY": "ngày",
}

_PURE_NUMERIC_CELL_RE = re.compile(r"^\s*[-+]?[\d.,]+\s*$")
_INEQUALITY_OR_RANGE: Set[Comparator] = {
    Comparator.GT,
    Comparator.GTE,
    Comparator.LT,
    Comparator.LTE,
    Comparator.RANGE,
}
_WS_RE = re.compile(r"\s+")


def _clean_text(text: str, max_chars: int = 0) -> str:
    cleaned = _WS_RE.sub(" ", text).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip() + "..."
    return cleaned


def _format_cell_with_unit(
    cell_text: str,
    col_idx: int,
    inferred_col_units: Dict[int, str],
) -> str:
    """Attach inherited column unit to bare numeric cells (avoids duplicate unit labels)."""
    val = _clean_text(cell_text)
    if not val:
        return ""
    unit_dim = inferred_col_units.get(col_idx)
    if unit_dim and _PURE_NUMERIC_CELL_RE.match(val):
        unit_label = _UNIT_DISPLAY.get(unit_dim)
        if unit_label:
            return f"{val} {unit_label}"
    return val


def _active_columns(tbl: MarkdownTable) -> List[int]:
    """Skip leading sequential STT/ID index column when MarkdownDocumentParser detected stub_cols == [1]."""
    skip_col0 = bool(tbl.stub_cols and tbl.stub_cols[0] == 1 and tbl.num_cols > 1)
    return [c for c in range(tbl.num_cols) if not (skip_col0 and c == 0)]


def _format_row_kv(
    tbl: MarkdownTable,
    row_idx: int,
    active_cols: List[int],
    max_cell_chars: int = 80,
) -> str:
    """Serialize one table row as 'Header1=Value1; Header2=Value2' with forward-filled stubs & units."""
    pairs: List[str] = []
    raw_row = tbl.rows[row_idx] if row_idx < len(tbl.rows) else []
    body_row = tbl.body_cells[row_idx] if row_idx < len(tbl.body_cells) else []

    for c in active_cols:
        hdr = _clean_text(tbl.headers[c]) if c < len(tbl.headers) else f"Cột {c}"
        # Prefer body_cells[row][col].raw_text when available because it preserves empty-stub forward-fill
        if c < len(body_row) and body_row[c].raw_text:
            raw_cell = body_row[c].raw_text
        elif c < len(raw_row):
            raw_cell = raw_row[c]
        else:
            raw_cell = ""
        formatted = _format_cell_with_unit(raw_cell, c, tbl.inferred_col_units)
        if not formatted:
            continue
        if len(formatted) > max_cell_chars:
            formatted = formatted[:max_cell_chars].rstrip() + "..."
        pairs.append(f"{hdr}={formatted}")
    return "; ".join(pairs)


def serialize_schema_canonical(
    parsed_doc: ParsedDocument,
    max_rows: int = 12,
    max_chars: int = 1600,
) -> str:
    """Build SCT-Rep (Schema-Canonical Table Representation) for Stage-1 dense bi-encoders.

    Reuses MarkdownDocumentParser outputs:
      - Removes uninformative leading STT/ID column (55.78% of GN-TRVN tables)
      - Keeps forward-filled empty row stubs
      - Attaches inherited column units onto bare numeric cells (34.76% of GN-TRVN tables)
      - Uses explicit schema + 'Header=Value' row bindings instead of raw Markdown pipe grids.
    """
    parts: List[str] = []
    title = _clean_text(parsed_doc.title)
    if title:
        parts.append(f"Tiêu đề: {title}")

    outside = _clean_text(parsed_doc.outside_text, max_chars=360)
    if outside:
        parts.append(f"Ngữ cảnh: {outside}")

    for tbl in parsed_doc.tables:
        active_cols = _active_columns(tbl)
        hdr_names = []
        for c in active_cols:
            h = _clean_text(tbl.headers[c]) if c < len(tbl.headers) else ""
            if h:
                hdr_names.append(h)
        if hdr_names:
            parts.append(f"Bảng {tbl.table_id + 1} — Cột: {', '.join(hdr_names)}")

        n_rows_show = min(tbl.num_rows, max_rows)
        for r_idx in range(n_rows_show):
            kv = _format_row_kv(tbl, r_idx, active_cols, max_cell_chars=80)
            if kv:
                parts.append(f"Dòng {r_idx + 1}: {kv}")
        if tbl.num_rows > n_rows_show:
            parts.append(f"... ({tbl.num_rows - n_rows_show} dòng khác)")

        if sum(len(p) + 1 for p in parts) >= max_chars:
            break

    text = "\n".join(parts).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text


def _format_constraint_short(vc: NormalizedValue) -> str:
    sym = COMPARATOR_SYMBOLS.get(vc.comparator, "=")
    if vc.comparator == Comparator.RANGE and vc.value_high is not None:
        return f"[{vc.value:g}..{vc.value_high:g}] {vc.dimension}"
    if vc.dimension == "CODE" and vc.code_str:
        return f"={vc.code_str}"
    if vc.dimension in ("DATE_ORD", "YM_ORD", "MD_ORD", "YQ_ORD", "TIME_YEAR") and vc.code_str:
        return f"{sym} {vc.code_str}"
    return f"{sym} {vc.raw_text}"


def select_top_evidence_rows(
    parsed_doc: ParsedDocument,
    index: Optional[CoordinateInvertedIndex],
    doc_int_id: int,
    plan: QueryPlan,
    top_m: int = 3,
    min_icf: float = 1.2,
) -> Tuple[List[Tuple[int, int, float]], Optional[MatchedCellInfo], List[str]]:
    """Score every row (tid, row_idx) in parsed_doc via IDF overlap + ICF-weighted value checks.

    Returns:
      - selected_rows: up to top_m (table_id, row_idx, row_score) sorted descending
      - best_match_info: MatchedCellInfo for 2D UI highlighting / explainability
      - value_tags: deterministic Vietnamese symbolic verification tags ('KHỚP' / 'KHÔNG KHỚP')
    """
    q_terms = list(dict.fromkeys(plan.tokens))
    idf_map = index.idf if index is not None else {}

    def _term_idf(t: str) -> float:
        return idf_map.get(t, 1.0) if idf_map else 1.0

    # Precompute ICF for each query value constraint
    vc_list: List[Tuple[NormalizedValue, float]] = []
    for vc in plan.value_constraints:
        if index is not None and doc_int_id >= 0:
            icf = index.compute_value_icf(vc)
        else:
            icf = 2.0  # Sensible default for standalone/unit-test usage without global corpus stats
        vc_list.append((vc, icf))

    # Track per-constraint best match across the document for deterministic symbolic verification
    constraint_best: List[Tuple[NormalizedValue, float, float, Optional[NormalizedValue]]] = []
    all_doc_vals = parsed_doc.all_values()
    row_value_bonus: Dict[Tuple[int, int], float] = defaultdict(float)
    row_matched_val_strs: Dict[Tuple[int, int], List[str]] = defaultdict(list)

    for vc, icf in vc_list:
        is_salient = (icf >= min_icf) or (vc.comparator in _INEQUALITY_OR_RANGE)
        best_m = 0.0
        best_dv: Optional[NormalizedValue] = None
        for dv in all_doc_vals:
            m = match_single_value(vc, dv)
            if m > best_m:
                best_m = m
                best_dv = dv
            if m > 0.0 and dv.table_id >= 0 and dv.row >= 0 and is_salient:
                row_value_bonus[(dv.table_id, dv.row)] += icf * m
        if is_salient:
            constraint_best.append((vc, icf, best_m, best_dv))
            if best_m > 0.0 and best_dv is not None and best_dv.table_id >= 0 and best_dv.row >= 0:
                row_matched_val_strs[(best_dv.table_id, best_dv.row)].append(
                    f"{vc.raw_text} ↔ {best_dv.raw_text} ({vc.dimension})"
                )

    # Emit compact, deterministic symbolic value verification tags
    value_tags: List[str] = []
    for vc, icf, best_m, best_dv in constraint_best:
        label = _format_constraint_short(vc)
        if best_m > 0.0 and best_dv is not None:
            loc = f"dòng {best_dv.row + 1}" if best_dv.row >= 0 else "ngoài bảng"
            value_tags.append(f"KHỚP {label} ({_clean_text(best_dv.raw_text, 24)} tại {loc})")
        else:
            value_tags.append(f"KHÔNG KHỚP {label}")

    # Score every table row (tid, r_idx) by IDF lexical overlap + header alignment + value bonus
    q_term_set = set(q_terms)
    row_scores: List[Tuple[int, int, float]] = []
    best_row_terms_map: Dict[Tuple[int, int], List[str]] = {}
    best_col_map: Dict[int, Tuple[int, List[str]]] = {}

    for tbl in parsed_doc.tables:
        col_scores: List[Tuple[float, int, List[str]]] = []
        hdr_bonus = 0.0
        for hc in tbl.header_cells:
            matched_hc = sorted(set(hc.tokens) & q_term_set)
            if matched_hc:
                c_sc = sum(_term_idf(t) for t in matched_hc)
                col_scores.append((c_sc, hc.col, matched_hc))
                hdr_bonus += 0.35 * c_sc
        if col_scores:
            col_scores.sort(key=lambda x: x[0], reverse=True)
            best_col_map[tbl.table_id] = (col_scores[0][1], col_scores[0][2])

        stub_set = set(tbl.stub_cols)
        for r_idx, row_cells in enumerate(tbl.body_cells):
            seen_terms: Set[str] = set()
            r_sc = 0.0
            for cell in row_cells:
                weight = 1.5 if cell.col in stub_set else 1.0
                for tok in cell.tokens:
                    if tok in q_term_set and tok not in seen_terms:
                        seen_terms.add(tok)
                        r_sc += weight * _term_idf(tok)
            v_bonus = row_value_bonus.get((tbl.table_id, r_idx), 0.0)
            total_r = r_sc + v_bonus + (0.25 * hdr_bonus if (r_sc > 0.0 or v_bonus > 0.0) else 0.0)
            row_scores.append((tbl.table_id, r_idx, total_r))
            best_row_terms_map[(tbl.table_id, r_idx)] = sorted(seen_terms)

    row_scores.sort(key=lambda x: x[2], reverse=True)
    # Always retain at least top_m rows (even with 0 lexical overlap) so Cross-Encoder sees real table data
    selected_rows = row_scores[: max(1, top_m)] if row_scores else []

    matched_info: Optional[MatchedCellInfo] = None
    if selected_rows:
        b_tid, b_row, _ = selected_rows[0]
        tbl_ref = next((t for t in parsed_doc.tables if t.table_id == b_tid), None)
        b_col, c_terms = best_col_map.get(b_tid, (-1, []))
        h_txt = (
            tbl_ref.headers[b_col]
            if (tbl_ref is not None and 0 <= b_col < len(tbl_ref.headers))
            else ""
        )
        matched_info = MatchedCellInfo(
            table_id=b_tid,
            best_row=b_row,
            best_col=b_col,
            row_matched_terms=best_row_terms_map.get((b_tid, b_row), []),
            col_matched_terms=c_terms,
            matched_values=row_matched_val_strs.get((b_tid, b_row), []),
            header_text=h_txt,
        )

    return selected_rows, matched_info, value_tags


def build_row_focused_evidence(
    parsed_doc: ParsedDocument,
    index: Optional[CoordinateInvertedIndex],
    doc_int_id: int,
    plan: QueryPlan,
    top_m: int = 3,
    include_value_tags: bool = True,
    max_outside_chars: int = 240,
    min_icf: float = 1.2,
) -> Tuple[str, Optional[MatchedCellInfo], List[str]]:
    """Build Φ_Row (include_value_tags=False) or Φ_Row+Val (include_value_tags=True) for Cross-Encoder.

    Format:
      [Kiểm chứng giá trị: ...]            (only if include_value_tags=True and tags non-empty)
      Ngữ cảnh: ...                        (compact surrounding prose / title)
      Cấu trúc bảng: Cột1 | Cột2 | ...     (STT skipped)
      - Dòng k: Cột1=Giá trị1; Cột2=...    (Top-m evidence rows in original row order per table)
    """
    selected_rows, matched_info, value_tags = select_top_evidence_rows(
        parsed_doc=parsed_doc,
        index=index,
        doc_int_id=doc_int_id,
        plan=plan,
        top_m=top_m,
        min_icf=min_icf,
    )

    parts: List[str] = []
    if include_value_tags and value_tags:
        parts.append("[Kiểm chứng giá trị: " + " | ".join(value_tags[:4]) + "]")

    title = _clean_text(parsed_doc.title)
    if title:
        parts.append(f"Tiêu đề: {title}")

    outside = _clean_text(parsed_doc.outside_text, max_chars=max_outside_chars)
    if outside:
        parts.append(f"Ngữ cảnh: {outside}")

    if parsed_doc.tables:
        # Group selected rows by table_id while preserving natural row order inside each table
        rows_by_tid: Dict[int, List[int]] = defaultdict(list)
        for tid, r_idx, _ in selected_rows:
            rows_by_tid[tid].append(r_idx)

        tbl_by_id = {t.table_id: t for t in parsed_doc.tables}
        # Show tables containing selected evidence rows first
        ordered_tids = list(rows_by_tid.keys()) or [parsed_doc.tables[0].table_id]

        for tid in ordered_tids:
            tbl = tbl_by_id.get(tid)
            if tbl is None:
                continue
            active_cols = _active_columns(tbl)
            hdrs = [_clean_text(tbl.headers[c]) for c in active_cols if c < len(tbl.headers) and _clean_text(tbl.headers[c])]
            if hdrs:
                parts.append(f"Cấu trúc bảng: {' | '.join(hdrs)}")

            r_list = sorted(set(rows_by_tid.get(tid, list(range(min(top_m, tbl.num_rows))))))
            for r_idx in r_list:
                kv = _format_row_kv(tbl, r_idx, active_cols, max_cell_chars=80)
                if kv:
                    parts.append(f"- Dòng {r_idx + 1}: {kv}")

    return "\n".join(parts).strip(), matched_info, value_tags


def _format_row_native_md(
    tbl: MarkdownTable,
    row_idx: int,
    active_cols: List[int],
    max_cell_chars: int = 96,
) -> str:
    """Format one cleaned table row in NATIVE Markdown '| c1 | c2 | ... |' (zero pretraining mismatch)."""
    raw_row = tbl.rows[row_idx] if row_idx < len(tbl.rows) else []
    body_row = tbl.body_cells[row_idx] if row_idx < len(tbl.body_cells) else []
    cells: List[str] = []
    for c in active_cols:
        if c < len(body_row) and body_row[c].raw_text:
            raw_cell = body_row[c].raw_text
        elif c < len(raw_row):
            raw_cell = raw_row[c]
        else:
            raw_cell = ""
        formatted = _format_cell_with_unit(raw_cell, c, tbl.inferred_col_units)
        formatted = formatted.replace("|", "/")
        if len(formatted) > max_cell_chars:
            formatted = formatted[:max_cell_chars].rstrip() + "..."
        cells.append(formatted)
    return "| " + " | ".join(cells) + " |"


def build_adaptive_native_markdown(
    parsed_doc: ParsedDocument,
    index: Optional[CoordinateInvertedIndex],
    doc_int_id: int,
    plan: QueryPlan,
    max_chars: int = 1500,
    min_rows: int = 3,
    include_value_tags: bool = False,
    max_outside_chars: int = 850,
    min_icf: float = 1.2,
    row_selector=None,
    row_sem_scores: Optional[Dict[Tuple[int, int], float]] = None,
    semantic_only: bool = False,
) -> Tuple[str, Optional[MatchedCellInfo], List[str], Dict[str, int]]:
    """Build AdaRow-MD / Learned-AdaRow-MD / Hybrid-AdaRow-MD: Native-Markdown Row Reordering.

    Supports four clean ablation modes:
      - Heuristic Lexical (`row_selector=None, semantic_only=False`)
      - Semantic-Only (`semantic_only=True, row_sem_scores=...`)
      - Lexical-Only Distilled (`row_selector` with `in_dim=10`, 396 params)
      - Hybrid Semantic+Lexical Distilled (`row_selector` with `in_dim=12`, 462 params + `row_sem_scores`)
    """
    total_rows = sum(t.num_rows for t in parsed_doc.tables)
    ranked_rows, matched_info, value_tags = select_top_evidence_rows(
        parsed_doc=parsed_doc,
        index=index,
        doc_int_id=doc_int_id,
        plan=plan,
        top_m=max(total_rows, 1),
        min_icf=min_icf,
    )

    if semantic_only and row_sem_scores is not None and total_rows > 0:
        ranked_rows = [
            (tbl.table_id, r_idx, float(row_sem_scores.get((tbl.table_id, r_idx), 0.0)))
            for tbl in parsed_doc.tables
            for r_idx in range(tbl.num_rows)
        ]
        ranked_rows.sort(key=lambda x: x[2], reverse=True)
    elif row_selector is not None and total_rows > 0:
        from vn_table_ir.learned_row_selector import (
            HYBRID_FEATURE_NAMES,
            append_semantic_row_features,
            extract_table_row_features,
        )

        r_keys, feats = extract_table_row_features(parsed_doc, index, doc_int_id, plan, min_icf=min_icf)
        if len(r_keys) > 0:
            if row_selector.in_dim == len(HYBRID_FEATURE_NAMES):
                cos_vec = [
                    float(row_sem_scores.get(k, 0.0)) if row_sem_scores is not None else 0.0
                    for k in r_keys
                ]
                feats = append_semantic_row_features(feats, cos_vec)
            learned_scores = row_selector.score_features(feats)
            ranked_rows = [(tid, r_idx, float(sc)) for (tid, r_idx), sc in zip(r_keys, learned_scores)]
            ranked_rows.sort(key=lambda x: x[2], reverse=True)

    # Group ranked rows per table in descending evidence-score order (tie-break by original row_idx)
    rows_by_tid: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for tid, r_idx, r_sc in ranked_rows:
        rows_by_tid[tid].append((r_idx, r_sc))

    # Order tables by their highest evidence row score (ties keep natural table_id order)
    tbl_order = sorted(
        parsed_doc.tables,
        key=lambda t: (rows_by_tid[t.table_id][0][1] if rows_by_tid.get(t.table_id) else -1.0, -t.table_id),
        reverse=True,
    )

    parts: List[str] = []
    used_chars = 0

    def _add(line: str) -> None:
        nonlocal used_chars
        if line:
            parts.append(line)
            used_chars += len(line) + 1

    if include_value_tags and value_tags:
        _add("[Kiểm chứng giá trị: " + " | ".join(value_tags[:4]) + "]")

    title = _clean_text(parsed_doc.title)
    if title:
        _add(title)

    outside = _clean_text(parsed_doc.outside_text, max_chars=max_outside_chars)
    if outside:
        _add(outside)

    kept_rows_total = 0
    pruned_rows_total = 0

    for tbl in tbl_order:
        active_cols = _active_columns(tbl)
        if not active_cols:
            continue
        hdrs = [
            (_clean_text(tbl.headers[c]).replace("|", "/") if c < len(tbl.headers) else "")
            for c in active_cols
        ]
        hdr_line = "| " + " | ".join(hdrs) + " |"
        sep_line = "| " + " | ".join(["---"] * len(active_cols)) + " |"

        # If this is a secondary table and budget is already exhausted, stop cleanly
        if kept_rows_total > 0 and used_chars + len(hdr_line) + len(sep_line) + 40 > max_chars:
            pruned_rows_total += tbl.num_rows
            continue

        _add(hdr_line)
        _add(sep_line)

        scored_r = rows_by_tid.get(tbl.table_id, [(r, 0.0) for r in range(tbl.num_rows)])
        # Preserve tie-order naturally when scores are equal so zero-overlap tables stay in reading order
        ordered_r = [r for r, _ in sorted(scored_r, key=lambda x: (-round(x[1], 6), x[0]))]

        kept_here = 0
        for r_idx in ordered_r:
            row_line = _format_row_native_md(tbl, r_idx, active_cols, max_cell_chars=96)
            if kept_here < min_rows or (used_chars + len(row_line) + 1 <= max_chars):
                _add(row_line)
                kept_here += 1
                kept_rows_total += 1
            else:
                pruned_rows_total += 1

        dropped_here = len(ordered_r) - kept_here
        if dropped_here > 0:
            _add(f"... (+{dropped_here} dòng khác)")

    stats_info = {
        "total_rows": total_rows,
        "kept_rows": kept_rows_total,
        "pruned_rows": pruned_rows_total,
    }
    return "\n".join(parts).strip(), matched_info, value_tags, stats_info
