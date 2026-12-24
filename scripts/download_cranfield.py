"""Download the standard Cranfield IR test collection (1,400 docs, 225 queries, 1,837 qrels).

Saves clean JSON files into data/raw/cranfield/:
  - cran_docs.json:   [{"doc_id": "1", "title": "...", "text": "..."}, ...]
  - cran_queries.json: [{"query_id": "1", "text": "..."}, ...]
  - cran_qrels.json:   {"1": {"184": 2, ...}, ...}
"""

from __future__ import annotations

import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "cranfield"

# Reliable mirrors of the canonical Glasgow/TREC Cranfield collection
CRANFIELD_URLS = [
    "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/main/cran.all.1400",
    "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/main/cran.qry",
    "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/main/cranqrel",
]

FALLBACK_JSON_URLS = {
    "docs": "https://raw.githubusercontent.com/abhijeet3922/Information-Retrieval-System/master/cranfield/cran_docs.json",
    "queries": "https://raw.githubusercontent.com/abhijeet3922/Information-Retrieval-System/master/cranfield/cran_queries.json",
    "qrels": "https://raw.githubusercontent.com/abhijeet3922/Information-Retrieval-System/master/cranfield/cran_qrels.json",
}


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_cran_all_1400(raw: str) -> List[Dict[str, str]]:
    """Parse canonical TREC/Glasgow cran.all.1400 format (.I, .T, .A, .B, .W)."""
    docs: List[Dict[str, str]] = []
    cur_id = None
    cur_field = None
    buf = {"T": [], "A": [], "B": [], "W": []}

    def _flush() -> None:
        if cur_id is not None:
            title = " ".join(buf["T"]).strip()
            body = " ".join(buf["W"]).strip()
            docs.append({"doc_id": str(cur_id), "title": title, "text": body})

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith(".I "):
            _flush()
            cur_id = s.split()[1].strip()
            cur_field = None
            buf = {"T": [], "A": [], "B": [], "W": []}
        elif s in (".T", ".A", ".B", ".W"):
            cur_field = s[1]
        elif cur_field is not None:
            buf[cur_field].append(s)
    _flush()
    return docs


def parse_cran_qry(raw: str) -> List[Dict[str, str]]:
    """Parse canonical cran.qry format (.I, .W). Note: qrels index queries sequentially 1..225."""
    queries: List[Dict[str, str]] = []
    cur_id = None
    in_w = False
    buf: List[str] = []

    def _flush() -> None:
        if cur_id is not None:
            # Canonical Cranfield qrels use sequential query numbers 1..225
            seq_id = str(len(queries) + 1)
            queries.append({"query_id": seq_id, "orig_id": str(cur_id), "text": " ".join(buf).strip()})

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith(".I "):
            _flush()
            cur_id = s.split()[1].strip()
            in_w = False
            buf = []
        elif s == ".W":
            in_w = True
        elif in_w:
            buf.append(s)
    _flush()
    return queries


def parse_cran_qrel(raw: str) -> Dict[str, Dict[str, int]]:
    """Parse canonical cranqrel (qid docid rel_code).
    In original Cranfield: rel_code 1=most relevant .. 4=least relevant, -1=not relevant.
    Standard TREC/IR conversion maps 1->4, 2->3, 3->2, 4->1 (higher = more relevant) so NDCG works properly!
    """
    qrels: Dict[str, Dict[str, int]] = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        qid, did, code = parts[0].strip(), parts[1].strip(), int(parts[2])
        if code in (1, 2, 3, 4):
            grade = 5 - code  # 1->4 (highest), 2->3, 3->2, 4->1
            qrels.setdefault(qid, {})[did] = grade
    return qrels


def try_huggingface_cranfield() -> bool:
    """Try loading Cranfield via HuggingFace datasets (if available)."""
    try:
        from datasets import load_dataset
        ds_docs = load_dataset("irds/cranfield", "docs", trust_remote_code=False)
        ds_q = load_dataset("irds/cranfield", "queries", trust_remote_code=False)
        ds_r = load_dataset("irds/cranfield", "qrels", trust_remote_code=False)
        docs = [
            {"doc_id": str(x["doc_id"]), "title": str(x.get("title", "")), "text": str(x.get("text", ""))}
            for x in ds_docs["docs"]
        ]
        queries = [
            {"query_id": str(x["query_id"]), "text": str(x["text"])}
            for x in ds_q["queries"]
        ]
        qrels: Dict[str, Dict[str, int]] = {}
        for x in ds_r["qrels"]:
            rel = int(x["relevance"])
            if rel > 0:
                qrels.setdefault(str(x["query_id"]), {})[str(x["doc_id"])] = rel
        _save(docs, queries, qrels, source="huggingface:irds/cranfield")
        return True
    except Exception as exc:
        print(f"HF irds/cranfield unavailable ({exc}), trying canonical raw mirrors...")
        return False


def _save(docs: List[Dict], queries: List[Dict], qrels: Dict[str, Dict[str, int]], source: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cran_docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "cran_queries.json").write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "cran_qrels.json").write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "source": source,
        "num_docs": len(docs),
        "num_queries": len(queries),
        "num_queries_with_qrels": len(qrels),
        "total_relevant_pairs": sum(len(v) for v in qrels.values()),
    }
    (OUT_DIR / "cran_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved Cranfield cleanly:", json.dumps(meta, indent=2))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Try canonical GitHub mirror of cran.all.1400 / cran.qry / cranqrel
    try:
        print("Downloading canonical Cranfield files from GitHub mirror...")
        raw_docs = _fetch_text(CRANFIELD_URLS[0])
        raw_qry = _fetch_text(CRANFIELD_URLS[1])
        raw_qrel = _fetch_text(CRANFIELD_URLS[2])
        docs = parse_cran_all_1400(raw_docs)
        queries = parse_cran_qry(raw_qry)
        qrels = parse_cran_qrel(raw_qrel)
        if len(docs) == 1400 and len(queries) == 225 and len(qrels) >= 200:
            _save(docs, queries, qrels, source="github:oussbenk/cranfield-trec-dataset")
            return
    except Exception as exc:
        print(f"Canonical mirror 1 failed ({exc}), trying mirror 2...")

    # 2. Try Glasgow / ir_datasets mirror tar.gz
    try:
        url_tgz = "http://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz"
        tgz_path = OUT_DIR / "cran.tar.gz"
        print(f"Downloading {url_tgz} ...")
        urllib.request.urlretrieve(url_tgz, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            names = tar.getnames()
            raw_docs = tar.extractfile([n for n in names if n.endswith("cran.all.1400")][0]).read().decode("utf-8", errors="replace")
            raw_qry = tar.extractfile([n for n in names if n.endswith("cran.qry")][0]).read().decode("utf-8", errors="replace")
            raw_qrel = tar.extractfile([n for n in names if n.endswith("cranqrel")][0]).read().decode("utf-8", errors="replace")
        docs = parse_cran_all_1400(raw_docs)
        queries = parse_cran_qry(raw_qry)
        qrels = parse_cran_qrel(raw_qrel)
        _save(docs, queries, qrels, source="gla.ac.uk:cran.tar.gz")
        return
    except Exception as exc:
        print(f"Glasgow mirror failed ({exc}), trying HuggingFace...")

    if try_huggingface_cranfield():
        return

    raise RuntimeError("Could not download Cranfield from any mirror.")


if __name__ == "__main__":
    main()
