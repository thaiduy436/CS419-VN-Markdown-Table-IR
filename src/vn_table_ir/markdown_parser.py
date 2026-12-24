"""Robust Markdown Table Parser for Vietnamese Documents (Quân — Chapter 1 & 2).

Key innovations grounded directly in empirical GN-TRVN corpus statistics:
  1. Separates each document into 4 disjoint structural zones:
       OUTSIDE (prose + caption), HEADER (column headers),
       ROW_STUB (row entity identifier), CELL (data values).
  2. Smart Row-Stub Detection: 48.42% of GN-TRVN tables begin with an index column
     ('STT', 'TT', '#', 'No', or sequential integers 1, 2, 3...). The parser
     automatically skips pure index columns so the true entity column becomes ROW_STUB.
  3. Vertical Empty-Stub Forward-Fill: Recovers hierarchical / merged-row Markdown
     tables where continuation rows leave the entity column blank ('| 2 | | ... |').
  4. Header-to-Cell Unit Inheritance: 24.54% of GN-TRVN tables put units in headers
     (e.g., 'Tần số (Hz)', 'Doanh thu (tỷ đồng)'). The parser infers canonical
     units from each header and attaches them to numeric cells in that column.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from vn_table_ir.schemas import MarkdownTable, ParsedDocument, TableCell, Zone
from vn_table_ir.value_normalizer import (
    extract_values_and_canonical_tokens,
    infer_header_unit,
)
from vn_table_ir.vn_tokenizer import VietnameseTokenizer


# Separator line in Markdown tables: | --- | :---: | ---: |
_SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")

# Index/serial column header names (should NOT be treated as semantic row stubs)
_INDEX_HEADER_NAMES = {
    "stt", "tt", "số thứ tự", "so thu tu", "#", "no", "no.", "st", "id",
    "mục", "thứ tự", "số tt", "sttt",
}


def _split_md_row(line: str) -> List[str]:
    """Split a Markdown table row into trimmed cell strings, handling escaped pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    # Split on unescaped '|'
    cells = re.split(r"(?<!\\)\|", s)
    return [c.replace(r"\|", "|").strip() for c in cells]


def _is_table_row_candidate(line: str) -> bool:
    s = line.strip()
    return "|" in s and len(s) >= 3


def _is_index_column(header: str, col_values: List[str]) -> bool:
    """Detect whether column 0 is merely a serial index ('STT', 1, 2, 3...)."""
    h_low = header.strip().lower().rstrip(".:")
    if h_low in _INDEX_HEADER_NAMES:
        return True
    non_empty = [v.strip() for v in col_values if v.strip()]
    if len(non_empty) >= 2:
        # Check if almost all cells are small sequential integers 1..N
        ints = []
        for v in non_empty[:10]:
            if re.fullmatch(r"\d{1,4}\.?", v):
                ints.append(int(v.rstrip(".")))
            else:
                return False
        if len(ints) >= 2 and ints == list(range(ints[0], ints[0] + len(ints))):
            return True
    return False


def _detect_stub_columns(headers: List[str], rows: List[List[str]]) -> List[int]:
    """Identify which column index (or indices) act as the semantic ROW_STUB."""
    if not headers:
        return []
    num_cols = len(headers)
    if num_cols == 1:
        return [0]

    col0_vals = [r[0] if len(r) > 0 else "" for r in rows]
    if _is_index_column(headers[0], col0_vals) and num_cols >= 2:
        # Skip STT/index column -> Column 1 is the real entity stub!
        return [1]
    return [0]


def extract_markdown_tables_raw(
    raw_text: str,
) -> Tuple[str, List[Tuple[str, List[str], List[List[str]]]]]:
    """Parse raw Markdown text into (outside_text, list of (caption, headers, rows))."""
    if not raw_text:
        return "", []

    lines = raw_text.splitlines()
    n = len(lines)
    outside_lines: List[str] = []
    tables_raw: List[Tuple[str, List[str], List[List[str]]]] = []

    i = 0
    while i < n:
        # Look ahead: a valid Markdown table needs header line at i and separator line at i+1
        if (
            i + 1 < n
            and _is_table_row_candidate(lines[i])
            and _SEP_LINE_RE.match(lines[i + 1])
        ):
            headers = _split_md_row(lines[i])
            num_cols = len(headers)

            # Find nearest non-empty preceding line as table caption/context
            caption = ""
            for back in range(len(outside_lines) - 1, max(-1, len(outside_lines) - 4), -1):
                cand = outside_lines[back].strip()
                if cand:
                    caption = cand
                    break

            i += 2  # Skip header and separator
            rows: List[List[str]] = []
            while i < n and _is_table_row_candidate(lines[i]) and not _SEP_LINE_RE.match(lines[i]):
                row_cells = _split_md_row(lines[i])
                # Normalize row width to match header column count
                if len(row_cells) < num_cols:
                    row_cells.extend([""] * (num_cols - len(row_cells)))
                elif len(row_cells) > num_cols:
                    row_cells = row_cells[: num_cols - 1] + [" | ".join(row_cells[num_cols - 1 :])]
                rows.append(row_cells)
                i += 1

            if headers and rows:
                tables_raw.append((caption, headers, rows))
            else:
                # Degenerate separator without body rows: keep header as outside text
                outside_lines.append(" ".join(headers))
        else:
            outside_lines.append(lines[i])
            i += 1

    outside_text = "\n".join(outside_lines).strip()
    return outside_text, tables_raw


class MarkdownDocumentParser:
    """End-to-end parser converting raw Vietnamese Markdown documents into
    structured ParsedDocument objects with 4 zones, inherited units, and normalized values.
    """

    def __init__(
        self,
        tokenizer: Optional[VietnameseTokenizer] = None,
        enable_stub_forward_fill: bool = True,
        enable_header_unit_inheritance: bool = True,
    ) -> None:
        self.tokenizer = tokenizer or VietnameseTokenizer()
        self.enable_stub_forward_fill = enable_stub_forward_fill
        self.enable_header_unit_inheritance = enable_header_unit_inheritance

    def parse(self, doc_id: str, int_id: int, raw_text: str, title: str = "") -> ParsedDocument:
        full_text = f"{title}\n{raw_text}" if (title and title != "None") else raw_text
        outside_text, tables_raw = extract_markdown_tables_raw(full_text)

        # Tokenize and extract values from OUTSIDE prose
        outside_vals, outside_extra = extract_values_and_canonical_tokens(
            outside_text, zone=Zone.OUTSIDE, table_id=-1, row=-1, col=-1
        )
        outside_tokens = self.tokenizer.tokenize(outside_text) + outside_extra

        parsed_tables: List[MarkdownTable] = []
        zone_lengths: Dict[int, int] = {
            int(Zone.OUTSIDE): len(outside_tokens),
            int(Zone.HEADER): 0,
            int(Zone.ROW_STUB): 0,
            int(Zone.CELL): 0,
        }

        for t_id, (caption, headers, raw_rows) in enumerate(tables_raw):
            stub_cols = _detect_stub_columns(headers, raw_rows)
            stub_col_set = set(stub_cols)

            # Vertical empty-stub forward-fill (recover merged row labels in Markdown)
            rows = [list(r) for r in raw_rows]
            if self.enable_stub_forward_fill and stub_cols:
                for sc in stub_cols:
                    last_val = ""
                    for r in rows:
                        if sc < len(r):
                            if r[sc].strip():
                                last_val = r[sc]
                            elif last_val:
                                r[sc] = last_val

            # Parse column headers & infer per-column units
            header_cells: List[TableCell] = []
            col_unit_specs: Dict[int, Optional[Tuple[str, float, str]]] = {}
            inferred_col_units: Dict[int, str] = {}

            for c_idx, h_text in enumerate(headers):
                unit_spec = infer_header_unit(h_text) if self.enable_header_unit_inheritance else None
                col_unit_specs[c_idx] = unit_spec
                if unit_spec is not None:
                    inferred_col_units[c_idx] = unit_spec[0]

                h_vals, h_extra = extract_values_and_canonical_tokens(
                    h_text, zone=Zone.HEADER, table_id=t_id, row=-1, col=c_idx
                )
                h_tokens = self.tokenizer.tokenize(h_text) + h_extra
                zone_lengths[int(Zone.HEADER)] += len(h_tokens)

                header_cells.append(
                    TableCell(
                        table_id=t_id,
                        row=-1,
                        col=c_idx,
                        zone=Zone.HEADER,
                        raw_text=h_text,
                        tokens=h_tokens,
                        values=h_vals,
                    )
                )

            # Parse body rows (ROW_STUB vs CELL)
            body_cells: List[List[TableCell]] = []
            for r_idx, row_vals in enumerate(rows):
                row_cell_objs: List[TableCell] = []
                for c_idx, cell_text in enumerate(row_vals):
                    cell_zone = Zone.ROW_STUB if c_idx in stub_col_set else Zone.CELL
                    inherited = col_unit_specs.get(c_idx) if cell_zone == Zone.CELL else None
                    c_vals, c_extra = extract_values_and_canonical_tokens(
                        cell_text,
                        zone=cell_zone,
                        table_id=t_id,
                        row=r_idx,
                        col=c_idx,
                        inherited_unit=inherited,
                    )
                    c_tokens = self.tokenizer.tokenize(cell_text) + c_extra
                    zone_lengths[int(cell_zone)] += len(c_tokens)

                    row_cell_objs.append(
                        TableCell(
                            table_id=t_id,
                            row=r_idx,
                            col=c_idx,
                            zone=cell_zone,
                            raw_text=cell_text,
                            tokens=c_tokens,
                            values=c_vals,
                        )
                    )
                body_cells.append(row_cell_objs)

            caption_tokens = self.tokenizer.tokenize(caption) if caption else []
            parsed_tables.append(
                MarkdownTable(
                    table_id=t_id,
                    caption=caption,
                    headers=headers,
                    rows=rows,
                    stub_cols=stub_cols,
                    header_cells=header_cells,
                    body_cells=body_cells,
                    caption_tokens=caption_tokens,
                    inferred_col_units=inferred_col_units,
                )
            )

        total_tokens = sum(zone_lengths.values())
        return ParsedDocument(
            doc_id=doc_id,
            int_id=int_id,
            title=title if title != "None" else "",
            raw_text=raw_text,
            outside_text=outside_text,
            tables=parsed_tables,
            outside_tokens=outside_tokens,
            outside_values=outside_vals,
            zone_lengths=zone_lengths,
            total_tokens=total_tokens,
        )
