"""Core data structures shared across all modules of the Vietnamese Markdown Table IR system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple


class Zone(IntEnum):
    """Structural zones of a Markdown document containing tables."""

    OUTSIDE = 0    # Surrounding prose, headings, document title
    HEADER = 1     # Column headers of a Markdown table
    ROW_STUB = 2   # Row entity/label column (typically column 0 or leading non-numeric identifier)
    CELL = 3       # Data cells inside a Markdown table body


ZONE_NAMES: Dict[int, str] = {
    Zone.OUTSIDE: "outside",
    Zone.HEADER: "header",
    Zone.ROW_STUB: "row_stub",
    Zone.CELL: "cell",
}


class Comparator(IntEnum):
    """Supported numeric/value comparison operators extracted from queries."""

    EQ = 0       # Exact or soft numeric equality (e.g., 25.5, 2024)
    GT = 1       # Strictly greater than (>, trên, hơn, lớn hơn, vượt)
    GTE = 2      # Greater than or equal (>=, tối thiểu, ít nhất, từ ... trở lên)
    LT = 3       # Strictly less than (<, dưới, nhỏ hơn, ít hơn)
    LTE = 4      # Less than or equal (<=, tối đa, không quá, không vượt quá)
    RANGE = 5    # Interval [low, high] (từ X đến Y, trong khoảng X-Y)
    APPROX = 6   # Approximate (~, khoảng, tầm, gần, xấp xỉ)


COMPARATOR_SYMBOLS: Dict[Comparator, str] = {
    Comparator.EQ: "=",
    Comparator.GT: ">",
    Comparator.GTE: ">=",
    Comparator.LT: "<",
    Comparator.LTE: "<=",
    Comparator.RANGE: "range",
    Comparator.APPROX: "~",
}


@dataclass(slots=True)
class NormalizedValue:
    """A canonicalized numeric, currency, percentage, date, year, or code value."""

    raw_text: str
    value: float                  # Primary canonical value (converted to base unit)
    value_high: Optional[float]   # Upper bound when comparator == RANGE
    dimension: str                # 'CURRENCY_VND', 'CURRENCY_USD', 'PCT', 'LENGTH_M', 'MASS_KG', 'AREA_M2', 'TIME_YEAR', 'DATE_ORD', 'COUNT', 'NUMBER', 'CODE'
    unit_raw: str                 # Original unit text if present
    comparator: Comparator = Comparator.EQ
    code_str: Optional[str] = None  # Canonical string for exact codes/dates (e.g. '2024-03-15', 'CS419')
    zone: Zone = Zone.OUTSIDE
    table_id: int = -1
    row: int = -1
    col: int = -1


@dataclass
class TableCell:
    """A single cell at coordinate (table_id, row, col)."""

    table_id: int
    row: int          # -1 for column header row; 0..R-1 for data rows
    col: int          # 0..C-1
    zone: Zone
    raw_text: str
    tokens: List[str] = field(default_factory=list)
    values: List[NormalizedValue] = field(default_factory=list)


@dataclass
class MarkdownTable:
    """Structured representation of one Markdown table inside a document."""

    table_id: int
    caption: str                       # Nearest heading or context sentence immediately above table
    headers: List[str]                 # Column header strings
    rows: List[List[str]]              # Raw 2D matrix [num_rows][num_cols]
    stub_cols: List[int]               # Column indices acting as row stubs (usually [0] or [0, 1])
    header_cells: List[TableCell] = field(default_factory=list)
    body_cells: List[List[TableCell]] = field(default_factory=list)
    caption_tokens: List[str] = field(default_factory=list)
    inferred_col_units: Dict[int, str] = field(default_factory=dict)  # Unit inferred from header (e.g., '(tỷ đồng)', '(%)')

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        return len(self.headers)


@dataclass
class TokenOccurrence:
    """Single occurrence of a term with exact 2D table coordinate and sequential position."""

    zone: int       # Zone enum value (0..3)
    table_id: int   # -1 if OUTSIDE
    row: int        # -1 if OUTSIDE or HEADER; 0..R-1 for body rows
    col: int        # -1 if OUTSIDE; 0..C-1 for table columns
    pos: int        # Sequential token position inside its zone/cell (for phrase proximity)


@dataclass
class ParsedDocument:
    """Complete parsed representation of a Vietnamese document containing Markdown tables."""

    doc_id: str
    int_id: int
    title: str
    raw_text: str
    outside_text: str
    tables: List[MarkdownTable] = field(default_factory=list)
    outside_tokens: List[str] = field(default_factory=list)
    outside_values: List[NormalizedValue] = field(default_factory=list)
    zone_lengths: Dict[int, int] = field(default_factory=dict)  # token counts per Zone
    total_tokens: int = 0

    def all_values(self) -> List[NormalizedValue]:
        vals = list(self.outside_values)
        for tbl in self.tables:
            for hc in tbl.header_cells:
                vals.extend(hc.values)
            for row_cells in tbl.body_cells:
                for c in row_cells:
                    vals.extend(c.values)
        return vals


@dataclass
class Posting:
    """Inverted index posting entry for one (term, document) pair."""

    doc_int_id: int
    tf: int
    zone_tfs: Tuple[int, int, int, int]       # (tf_outside, tf_header, tf_row_stub, tf_cell)
    occurrences: List[Tuple[int, int, int, int, int]]  # list of (zone, table_id, row, col, pos)


@dataclass
class QueryPlan:
    """Structured analysis result of a Vietnamese user query."""

    query_id: str
    raw_query: str
    tokens: List[str]                         # Selected semantic tokens (including equivalence classes)
    raw_tokens: List[str]                     # Tokens before stopword/RP pruning (for phrase alignment)
    phrases: List[List[str]]                  # Explicit quoted phrases and salient consecutive bigrams
    value_constraints: List[NormalizedValue]  # Extracted numeric/date/unit/comparison constraints
    query_category: str = "general"           # 'text_only' | 'structural' | 'value_numeric'


@dataclass
class MatchedCellInfo:
    """Explainability metadata for the best matching table region in a retrieved document."""

    table_id: int
    best_row: int
    best_col: int
    row_matched_terms: List[str] = field(default_factory=list)
    col_matched_terms: List[str] = field(default_factory=list)
    cell_matched_terms: List[str] = field(default_factory=list)
    matched_values: List[str] = field(default_factory=list)
    header_text: str = ""
    row_stub_text: str = ""
    cell_text: str = ""


@dataclass
class ScoreBreakdown:
    """Full transparent breakdown of how RSV(d, q) was computed."""

    total_score: float
    base_raw: float
    base_norm: float
    struct_score: float
    value_score: float
    phrase_score: float
    matched_cell: Optional[MatchedCellInfo] = None


@dataclass
class SearchResult:
    """Single ranked document returned by a retriever."""

    doc_id: str
    doc_int_id: int
    score: float
    rank: int
    breakdown: Optional[ScoreBreakdown] = None
