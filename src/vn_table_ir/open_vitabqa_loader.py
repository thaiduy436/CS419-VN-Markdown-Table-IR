"""HTML-to-Markdown Converter & Zero-Shot Loader for Open-ViTabQA (2nd Vietnamese Table Benchmark).

Converts tables from Dao et al. (Knowledge-Based Systems, 2025 — github.com/DuzDao/Open-ViTabQA)
into clean Vietnamese Markdown tables wrapped inside the project's standard RetrievalBenchmark
interface so CoG-TabIR can be evaluated zero-shot for cross-dataset generalization.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vn_table_ir.data_loader import RetrievalBenchmark, classify_query_category


_WS_RE = re.compile(r"\s+")


class _HTMLTableParser(HTMLParser):
    """Minimal stdlib HTML table parser extracting 2D rows of cell text (no bs4 dependency)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._cur_row: Optional[List[str]] = None
        self._cur_cell: Optional[List[str]] = None

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("th", "td") and self._cur_row is not None:
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("th", "td") and self._cur_cell is not None and self._cur_row is not None:
            cell_txt = _WS_RE.sub(" ", "".join(self._cur_cell)).strip()
            cell_txt = cell_txt.replace("|", "/")
            self._cur_row.append(cell_txt)
            self._cur_cell = None
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None


def html_table_to_markdown(html_str: str, title: str = "") -> str:
    """Convert an HTML <table> string into clean Markdown format preserving header & rows."""
    parser = _HTMLTableParser()
    parser.feed(html_str or "")
    rows = parser.rows
    if not rows:
        return title.strip()

    n_cols = max(len(r) for r in rows)
    if n_cols == 0:
        return title.strip()

    def _pad(row: List[str]) -> List[str]:
        return row + [""] * (n_cols - len(row))

    headers = _pad(rows[0])
    body = [_pad(r) for r in rows[1:]]

    lines: List[str] = []
    if title.strip():
        lines.append(title.strip())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * n_cols) + " |")
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def table_dict_to_markdown(table_dict: List[Dict], title: str = "") -> str:
    """Fallback converter when Open-ViTabQA provides table_dict (list of row dicts)."""
    if not table_dict or not isinstance(table_dict, list):
        return title.strip()
    headers = list(table_dict[0].keys())
    lines: List[str] = []
    if title.strip():
        lines.append(title.strip())
    lines.append("| " + " | ".join(str(h).replace("|", "/") for h in headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in table_dict:
        vals = [_WS_RE.sub(" ", str(row.get(h, ""))).strip().replace("|", "/") for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _load_json_or_jsonl(path: Path) -> List[Dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("data", "items", "tables", "qas", "rows"):
            if k in data and isinstance(data[k], list):
                return data[k]
        return list(data.values()) if all(isinstance(v, dict) for v in data.values()) else [data]
    return []


def load_open_vitabqa_benchmark(
    data_dir: Path,
    max_test_queries: int = 500,
    seed: int = 42,
) -> RetrievalBenchmark:
    """Auto-discover Open-ViTabQA table and QA JSON/JSONL files and build a RetrievalBenchmark.

    Supports official fields from github.com/DuzDao/Open-ViTabQA:
      - Tables: table_id, table_title, table_html (preferred) or table_dict
      - QAs   : qa_id, table_id, question
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Open-ViTabQA directory not found: {data_dir}")

    json_files = sorted(list(data_dir.rglob("*.json")) + list(data_dir.rglob("*.jsonl")))
    tables_map: Dict[str, Tuple[str, str]] = {}
    qas_list: List[Tuple[str, str, str]] = []  # (qa_id, table_id, question)

    for fp in json_files:
        try:
            records = _load_json_or_jsonl(fp)
        except Exception:
            continue
        if not records or not isinstance(records[0], dict):
            continue
        sample_keys = set(records[0].keys())
        if "table_id" in sample_keys and ("table_html" in sample_keys or "table_dict" in sample_keys):
            for rec in records:
                tid = str(rec.get("table_id", "")).strip()
                if not tid or tid in tables_map:
                    continue
                title = str(rec.get("table_title", "") or "").strip()
                if rec.get("table_html"):
                    md = html_table_to_markdown(str(rec["table_html"]), title=title)
                else:
                    md = table_dict_to_markdown(rec.get("table_dict", []), title=title)
                if md.strip():
                    tables_map[tid] = (title, md)
        elif "table_id" in sample_keys and "question" in sample_keys:
            for i, rec in enumerate(records):
                tid = str(rec.get("table_id", "")).strip()
                qtxt = str(rec.get("question", "") or "").strip()
                qid = str(rec.get("qa_id", f"{fp.stem}_{i}")).strip()
                if tid and qtxt:
                    qas_list.append((qid, tid, qtxt))

    if not tables_map or not qas_list:
        raise ValueError(
            f"Could not find valid Open-ViTabQA table/QA records under {data_dir} "
            f"(found {len(tables_map)} tables, {len(qas_list)} QAs)."
        )

    valid_qas = [(qid, tid, qtxt) for qid, tid, qtxt in qas_list if tid in tables_map]
    rng = np.random.default_rng(seed)
    n_pick = min(max_test_queries, len(valid_qas))
    pick_ix = rng.choice(len(valid_qas), size=n_pick, replace=False)

    test_queries: List[Tuple[str, str, str]] = []
    test_qrels: Dict[str, Dict[str, int]] = {}
    for ix in pick_ix:
        qid, tid, qtxt = valid_qas[int(ix)]
        cat = classify_query_category(qtxt)
        test_queries.append((qid, qtxt, cat))
        test_qrels[qid] = {tid: 1}

    docs = [(tid, title, md) for tid, (title, md) in sorted(tables_map.items())]
    return RetrievalBenchmark(
        name=f"Open-ViTabQA ({len(docs):,} tables, {len(test_queries)} zero-shot queries)",
        docs=docs,
        dev_queries=[],
        dev_qrels={},
        test_queries=test_queries,
        test_qrels=test_qrels,
        is_graded=False,
    )


def table_array_to_markdown(table_array: List[List[str]], title: str = "") -> str:
    """Convert a 2D list-of-lists table (e.g. FeTaQA table_array) into clean Markdown."""
    if not table_array or not isinstance(table_array, list):
        return title.strip()
    n_cols = max((len(r) for r in table_array if isinstance(r, list)), default=0)
    if n_cols == 0:
        return title.strip()

    def _clean_row(r: List) -> List[str]:
        vals = [_WS_RE.sub(" ", str(c or "")).strip().replace("|", "/") for c in r]
        return vals + [""] * (n_cols - len(vals))

    headers = _clean_row(table_array[0])
    body = [_clean_row(r) for r in table_array[1:]]
    lines: List[str] = []
    if title.strip():
        lines.append(title.strip())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * n_cols) + " |")
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_fetaqa_benchmark(
    max_test_queries: int = 500,
    seed: int = 42,
) -> RetrievalBenchmark:
    """Load FeTaQA (Nan et al., TACL 2022) from Hugging Face for cross-lingual long-table zero-shot eval.

    Builds a table retrieval benchmark over the official test split (~2,003 Wikipedia tables)
    using unique (page_title + section_title + table_array) table IDs.
    """
    from datasets import load_dataset

    ds = None
    last_err = None
    for repo in ("DongfuJiang/FeTaQA", "table-benchmark/fetaqa"):
        try:
            ds = load_dataset(repo, split="test")
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Could not load FeTaQA from Hugging Face: {last_err}")

    tables_map: Dict[str, Tuple[str, str]] = {}
    qas_list: List[Tuple[str, str, str]] = []

    for idx, rec in enumerate(ds):
        t_arr = rec.get("table_array")
        qtxt = str(rec.get("question", "") or "").strip()
        if not t_arr or not qtxt:
            continue
        page = str(rec.get("table_page_title", "") or "").strip()
        sec = str(rec.get("table_section_title", "") or "").strip()
        title = f"{page} — {sec}".strip(" —") if sec else page
        tid = str(rec.get("table_source_json") or rec.get("feta_id") or f"feta_{idx}")
        qid = str(rec.get("feta_id", f"fq_{idx}"))
        if tid not in tables_map:
            md = table_array_to_markdown(t_arr, title=title)
            if md.strip():
                tables_map[tid] = (title, md)
        if tid in tables_map:
            qas_list.append((qid, tid, qtxt))

    rng = np.random.default_rng(seed)
    n_pick = min(max_test_queries, len(qas_list))
    pick_ix = rng.choice(len(qas_list), size=n_pick, replace=False)

    test_queries: List[Tuple[str, str, str]] = []
    test_qrels: Dict[str, Dict[str, int]] = {}
    for ix in pick_ix:
        qid, tid, qtxt = qas_list[int(ix)]
        test_queries.append((qid, qtxt, "wikipedia_table"))
        test_qrels[qid] = {tid: 1}

    docs = [(tid, title, md) for tid, (title, md) in sorted(tables_map.items())]
    return RetrievalBenchmark(
        name=f"FeTaQA Zero-Shot ({len(docs):,} Wikipedia tables, {len(test_queries)} queries)",
        docs=docs,
        dev_queries=[],
        dev_qrels={},
        test_queries=test_queries,
        test_qrels=test_qrels,
        is_graded=False,
    )


def load_nqtables_benchmark(
    max_corpus_docs: int = 0,
    max_test_queries: int = 0,
    seed: int = 42,
) -> RetrievalBenchmark:
    """Load official NQ-Tables Markdown benchmark (`ibm-research/NQTablesRetrieval`, DTR NAACL 2021 / THYME EMNLP 2025).

    Uses native `corpus_md` Markdown tables, `queries/test_queries`, and `default/test` qrels.
    Set `max_corpus_docs=0` (default) to evaluate on the 100% unmodified full ~169,898-table corpus!
    """
    from datasets import load_dataset

    def _load_split_safe(repo: str, cfg: Optional[str], preferred_splits: Tuple[str, ...]):
        ds_dict = load_dataset(repo, cfg) if cfg else load_dataset(repo)
        if hasattr(ds_dict, "keys"):
            for sp_name in preferred_splits:
                if sp_name in ds_dict:
                    return ds_dict[sp_name]
            return ds_dict[next(iter(ds_dict.keys()))]
        return ds_dict

    corpus_ds = _load_split_safe("ibm-research/NQTablesRetrieval", "corpus_md", ("corpus_md", "corpus", "train", "test"))
    queries_ds = _load_split_safe("ibm-research/NQTablesRetrieval", "queries", ("test_queries", "test", "queries"))
    qrels_ds = _load_split_safe("ibm-research/NQTablesRetrieval", "default", ("test", "dev", "train"))

    def _pick(rec: Dict, keys: Tuple[str, ...]) -> str:
        for k in keys:
            if k in rec and rec[k] is not None:
                return str(rec[k]).strip()
        return ""

    qrels_map: Dict[str, Dict[str, int]] = {}
    gold_doc_ids: set = set()
    for rec in qrels_ds:
        qid = _pick(rec, ("query-id", "qid", "query_id"))
        did = _pick(rec, ("corpus-id", "did", "doc_id", "corpus_id"))
        sc_raw = rec.get("score", rec.get("relevance", 1))
        sc = int(float(sc_raw)) if sc_raw is not None else 1
        if qid and did and sc > 0:
            qrels_map.setdefault(qid, {})[did] = sc
            gold_doc_ids.add(did)

    all_queries: List[Tuple[str, str, str]] = []
    for rec in queries_ds:
        qid = _pick(rec, ("_id", "qid", "id", "query_id"))
        qtxt = _pick(rec, ("text", "query", "question"))
        if qid in qrels_map and qtxt:
            all_queries.append((qid, qtxt, "nq_table"))

    if max_test_queries and max_test_queries > 0 and len(all_queries) > max_test_queries:
        rng_q = np.random.default_rng(seed)
        pick_q = sorted(rng_q.choice(len(all_queries), size=max_test_queries, replace=False).tolist())
        all_queries = [all_queries[i] for i in pick_q]
        keep_qids = {q[0] for q in all_queries}
        qrels_map = {q: rel for q, rel in qrels_map.items() if q in keep_qids}
        gold_doc_ids = {d for rel in qrels_map.values() for d in rel}

    docs_all: List[Tuple[str, str, str]] = []
    for rec in corpus_ds:
        did = _pick(rec, ("_id", "did", "id", "doc_id"))
        title = _pick(rec, ("title", "page_title"))
        txt = _pick(rec, ("text", "table", "markdown", "content"))
        if did and (txt or title):
            docs_all.append((did, title, txt))

    if max_corpus_docs and max_corpus_docs > 0 and len(docs_all) > max_corpus_docs:
        gold_docs = [d for d in docs_all if d[0] in gold_doc_ids]
        other_docs = [d for d in docs_all if d[0] not in gold_doc_ids]
        n_extra = max(0, max_corpus_docs - len(gold_docs))
        rng_d = np.random.default_rng(seed)
        if n_extra < len(other_docs):
            pick_d = rng_d.choice(len(other_docs), size=n_extra, replace=False)
            other_docs = [other_docs[int(i)] for i in pick_d]
        docs = gold_docs + other_docs
    else:
        docs = docs_all

    valid_dids = {d[0] for d in docs}
    qrels_clean = {q: {d: s for d, s in rel.items() if d in valid_dids} for q, rel in qrels_map.items()}
    test_queries = [q for q in all_queries if qrels_clean.get(q[0])]
    qrels_clean = {q[0]: qrels_clean[q[0]] for q in test_queries}

    return RetrievalBenchmark(
        name=f"NQ-Tables Official ({len(docs):,} Markdown tables, {len(test_queries)} test queries)",
        docs=docs,
        dev_queries=[],
        dev_qrels={},
        test_queries=test_queries,
        test_qrels=qrels_clean,
        is_graded=False,
    )
