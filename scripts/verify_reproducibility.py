"""One-command scientific artifact & reproducibility verifier for CoG-TabIR.

Verifies without GPU or network access:
  1. All 6 experimental JSON suites exist and parse cleanly.
  2. Exact LearnedRowSelector parameter count (396 scalars) and validation metrics.
  3. Headline metrics in JSON artifacts match reported values (zero metric drift).
  4. All 13 publication figures (fig1..fig13) exist and are valid PNGs.
  5. Zero hardcoded local user paths, zero CS416 typos, and zero internal version labels in docs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def _assert_close(actual: float, expected: float, label: str, tol: float = 1e-4) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"Metric drift for {label}: actual={actual} vs expected={expected}")


def main() -> None:
    print("=" * 78)
    print("CoG-TabIR — Automated Scientific Reproducibility & Artifact Check")
    print("=" * 78)

    # 1. Verify all 6 JSON suites
    required_jsons = [
        RES / "cranfield_full_report.json",
        RES / "gntrvn_full_report.json",
        RES / "gpu_ann_ablation" / "cog_tabir_full_report.json",
        RES / "gpu_main" / "cog_tabir_master_report.json",
        RES / "gpu_main" / "learned_row_selector.json",
        RES / "gpu_qwen3" / "qwen3_supplement_report.json",
        RES / "gpu_pareto" / "pareto_master_report.json",
        RES / "gpu_pareto" / "pareto_error_analysis.json",
    ]
    for fp in required_jsons:
        assert fp.exists() and fp.stat().st_size > 100, f"Missing or empty artifact: {fp}"
    print(f"[PASS 1/5] All {len(required_jsons)} core JSON artifacts present and non-empty.")

    # 2. Verify LearnedRowSelector exact parameter count (396) & loadability
    sys.path.insert(0, str(ROOT / "src"))
    from vn_table_ir.learned_row_selector import LearnedRowSelector

    sel_path = RES / "gpu_main" / "learned_row_selector.json"
    sel_raw = json.loads(sel_path.read_text(encoding="utf-8"))
    n_params = (
        len(sel_raw["w_lin"])
        + 1
        + sum(len(r) for r in sel_raw["w1"])
        + len(sel_raw["b1"])
        + len(sel_raw["w2"])
        + 1
    )
    assert n_params == 396, f"Expected 396 scalar parameters, got {n_params}"
    sel = LearnedRowSelector.load(sel_path)
    assert sel.in_dim == 10 and sel.hidden_dim == 32
    _assert_close(sel_raw["metadata"]["val_teacher_top1_agreement"], 0.5933, "Selector Val Top-1")
    _assert_close(sel_raw["metadata"]["val_teacher_top3_agreement"], 0.8200, "Selector Val Top-3")
    print(f"[PASS 2/5] LearnedRowSelector verified: exact {n_params} params (10->32->1 + linear skip).")

    # 3. Verify key headline metrics across all 6 suites (anti-drift check)
    cran = json.loads((RES / "cranfield_full_report.json").read_text(encoding="utf-8"))
    gn_cpu = json.loads((RES / "gntrvn_full_report.json").read_text(encoding="utf-8"))
    ann = json.loads((RES / "gpu_ann_ablation" / "cog_tabir_full_report.json").read_text(encoding="utf-8"))
    main_gpu = json.loads((RES / "gpu_main" / "cog_tabir_master_report.json").read_text(encoding="utf-8"))
    q3 = json.loads((RES / "gpu_qwen3" / "qwen3_supplement_report.json").read_text(encoding="utf-8"))
    par = json.loads((RES / "gpu_pareto" / "pareto_master_report.json").read_text(encoding="utf-8"))

    cran_map = {r["Model"]: r for r in cran["summary_table"]}
    _assert_close(cran_map["BM25-Flat (Porter + RP)"]["MAP"], 0.3089, "Cranfield BM25-Flat Porter+RP MAP")

    cpu_map = {r["Model"]: r for r in gn_cpu["summary_table"]}
    _assert_close(cpu_map["P-BM25F (+Phrase-IDF)"]["MAP"], 0.6047, "GN-TRVN CPU P-BM25F MAP")
    _assert_close(cpu_map["TSV-BM25 (+ICF-Val Full)"]["MAP"], 0.6057, "GN-TRVN CPU TSV-BM25 MAP")

    # Exact 35,791-query population verification
    pop_map = {x["icisn_8936"]["model"]: x["icisn_8936"] for x in main_gpu["full_35k_population_verification"]}
    _assert_close(pop_map["bge-m3 Dense (1024)"]["Hit@1"], 0.4215, "35.8K bge-m3 ICISN Hit@1")
    _assert_close(pop_map["GreenNode-VN-V1 (1024)"]["Hit@1"], 0.4832, "35.8K GreenNode-VN ICISN Hit@1")

    # GN-TRVN Peak & BGE-M3 3-Way
    m44 = {r["Model"]: r for r in main_gpu["gntrvn_44k_summary"]}
    m89 = {r["Model"]: r for r in main_gpu["gntrvn_icisn_8936_summary"]}
    _assert_close(m44["Hybrid: bge-m3 3-Way (D+L+ColBERT) [ACL24]"]["MAP"], 0.4818, "BGE-M3 3-Way MAP")
    _assert_close(m44["CoG-TabIR + GreenNode-VN S1 (LoRA Learned-AdaRow-MD)"]["MAP"], 0.6950, "44.6K Peak MAP")
    _assert_close(m89["CoG-TabIR + GreenNode-VN S1 (LoRA Learned-AdaRow-MD)"]["P@1"], 0.7360, "8.9K Peak Hit@1")

    # Qwen3 Zero-Shot records
    q3_44 = {r["Model"]: r for r in q3["gntrvn_qwen3"]["gntrvn_44k_summary"]}
    q3_fq = {r["Model"]: r for r in q3["fetaqa_qwen3"]["summary_table"]}
    _assert_close(
        q3_44["S1-Q3 + Qwen3-Reranker-0.6B (Learned-AdaRow-MD) + S1 (β=0.80)"]["MAP"],
        0.6606,
        "Qwen3 44.6K Zero-Shot Record MAP",
    )
    _assert_close(q3_fq["Qwen3-Reranker-0.6B (Learned-AdaRow-MD) + S1"]["MAP"], 0.9698, "FeTaQA Qwen3 Peak MAP")

    # Pareto & NQ-Tables Symmetric S1
    par_bge = {r["variant"]: r for r in par["gntrvn_pareto"]["bge_pareto"]}
    par_q3 = {r["variant"]: r for r in par["gntrvn_pareto"]["qwen3_pareto"]}
    nq_sym = {r["Model"]: r for r in par["nqtables_pareto"]["symmetric_s1_all_summary"]}
    par_nq = {r["variant"]: r for r in par["nqtables_pareto"]["bge_pareto_long512"]}
    _assert_close(par_bge["Learned-AdaRow @ 512 (750c)"]["MAP"], 0.6584, "Pareto GN BGE 750c MAP")
    _assert_close(par_q3["Learned-AdaRow @ 512 (750c)"]["MAP_plus_S1"], 0.6991, "Pareto GN Qwen3 750c +S1 MAP")
    _assert_close(nq_sym["SymS1 + BGE-Reranker-ZS (Learned-AdaRow @ 512) + S1"]["MAP"], 0.6356, "NQ SymS1 Peak MAP")
    _assert_close(par_nq["Learned-AdaRow @ 512 (1500c)"]["MAP_plus_S1"], 0.5513, "Pareto NQ 1500c +S1 MAP")

    # FAISS HNSW check
    hnsw_rows = [r for r in ann["faiss_ivf_vs_hnsw"] if r["index_type"] == "IndexHNSWFlat" and "128" in r["param"]]
    assert hnsw_rows and hnsw_rows[0]["recall_at_10_vs_flat"] >= 0.97
    print("[PASS 3/5] All 14 cross-suite headline metrics verified (0.0000 drift).")

    # 4. Verify all 13 publication figures (PNG header check)
    fig_dir = RES / "figures"
    figs = sorted(fig_dir.glob("fig*.png"))
    assert len(figs) == 13, f"Expected 13 publication figures, found {len(figs)}"
    for fp in figs:
        hdr = fp.read_bytes()[:8]
        assert hdr == b"\x89PNG\r\n\x1a\n", f"Corrupt PNG header: {fp.name}"
    print(f"[PASS 4/5] All {len(figs)} publication figures (fig1..fig13) verified as valid PNGs.")

    # 5. Repository hygiene: zero hardcoded personal paths, zero CS416 typos, zero internal version tags
    bad_paths = []
    bad_code = []
    bad_ver = []
    ver_re = re.compile(r"\bv[345](\.\d+)?\b", re.IGNORECASE)
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(x in p.parts for x in ("output", "__pycache__", ".git", ".venv", "results", "data")):
            continue
        if p.name == "verify_reproducibility.py":
            continue
        if p.suffix.lower() in {".py", ".md", ".ipynb", ".toml", ".txt"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "C:\\Users\\" in txt or "C:/Users/" in txt or "/Users/" in txt:
                bad_paths.append(str(p.relative_to(ROOT)))
            if "cs416" in txt.lower():
                bad_code.append(str(p.relative_to(ROOT)))
            if p.suffix.lower() in {".md", ".toml"} and ver_re.search(txt):
                bad_ver.append(str(p.relative_to(ROOT)))
    assert not bad_paths, f"Hardcoded local user paths found in: {bad_paths}"
    assert not bad_code, f"CS416 typos found in: {bad_code}"
    assert not bad_ver, f"Internal version labels found in: {bad_ver}"
    print("[PASS 5/5] Repository hygiene verified: 0 hardcoded paths, 0 CS416 typos, 0 version tags.")

    print("=" * 78)
    print("ALL REPRODUCIBILITY & ARTIFACT CHECKS PASSED 100%!")
    print("=" * 78)


if __name__ == "__main__":
    main()
