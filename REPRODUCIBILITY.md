# Reproducibility & Artifact Verification Guide (`CoG-TabIR`)

This document provides exact end-to-end instructions to verify every number, table, statistical significance test, and figure (`fig1`–`fig13`) in this repository.

---

## 1. Experimental Integrity & Anti-Leakage Guarantees

- **Fixed Random Seed:** All corpus subsampling, uniform query sampling, distillation splits, and LoRA training runs use **`seed = 42`** (extended to **`seeds = {42, 123, 2026}`** in `scripts/run_hybrid_multiseed_experiments.py`).
- **Strict Split Isolation (`GN-TRVN`):**
  - `Dev` (`300` uniform queries) is sampled strictly from official `train`; `Test` (`1,000` uniform queries, zero category oversampling) strictly from official `test`.
  - Both `LearnedRowSelector` distillation (`1,000` tables from `train`, `850` train / `150` internal val) and Pure-PyTorch LoRA fine-tuning (`1,500` queries from `train`, `epochs = 2`) enforce runtime assertions confirming **`0` overlapping gold documents and `0` overlapping query IDs** with Dev/Test.
- **Full-Population Calibration Check:** Dense baselines (`bge-m3`, `GreenNode/GreenNode-Embedding-Large-VN-V1`, `Qwen3-Embedding-0.6B`) are verified on **all `35,791` official GN-TRVN test queries**, reproducing published *ICISN 2026* numbers (`bge-m3`: `42.15%`, `M3-GN-VN`: `48.32%`) within **`≤ 0.01%`**.
- **Statistical Testing:** Every comparison reports paired two-tailed Student's *t*-test (`t_pvalue`) and Wilcoxon signed-rank test (`wilcoxon_pvalue`), with step-down *Holm-Bonferroni* multiple-testing correction (`apply_holm_bonferroni`) in `src/vn_table_ir/evaluator.py`.

---

## 2. Environment Setup

### CPU Core (Tests, Verification, Cranfield + GN-TRVN Sparse Suite, Streamlit Demo)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -e ".[dev]"
```

### GPU Suite (Kaggle `T4 × 2` or Local CUDA GPU ≥ 16 GB VRAM)
```bash
pip install -r requirements-gpu.txt
# transformers >= 4.51.0 is required for Qwen3-0.6B.
# Zero FlagEmbedding / peft / torchao dependency (all LoRA & BGE-M3 ColBERT/Lexical ops are native PyTorch).
```

---

## 3. Instant Offline Artifact Verification (< 10 seconds)

```bash
# 1. Verify all JSON suites, exact LearnedRowSelector param count (396), 13 figures & zero drift
python scripts/verify_reproducibility.py

# 2. Run unit & integration test suites
pytest -q

# 3. Print formatted summary tables across all CPU & GPU suites
python scripts/audit_results.py
```

---

## 4. Data Acquisition (Real Public Benchmarks)

| Benchmark | Language | Corpus Size | Test Queries | Download Command / Auto-Loader |
|---|---|---:|---:|---|
| **Cranfield** (Univ. of Glasgow / TREC) | EN | `1,400` | `225` (graded 1–4) | `python scripts/download_cranfield.py` |
| **GN-TRVN** (*ICISN 2026*, HuggingFace) | VI | `44,678` (`8,936` test split) | `1,000` uniform (+ `35,791` full) | `python scripts/download_and_inspect_gntrvn.py` |
| **FeTaQA** (*TACL 2022*, `DongfuJiang/FeTaQA`) | EN | `2,003` | `500` (`184` Long >512) | Auto-loaded via `datasets` inside GPU scripts |
| **NQ-Tables** (*NAACL 2021*, `ibm-research/NQTablesRetrieval`) | EN | `169,898` | `958` (`419` Long >512) | Auto-loaded via `datasets` inside GPU scripts |

---

## 5. Exact Reproduction Commands

| Suite | Hardware & Est. Time | Exact Command / Kaggle Notebook | Output Artifacts & Figures |
|---|---|---|---|
| **1. CPU Core (`Cranfield` + `GN-TRVN` `44.6K`)** | CPU (`~8 GB RAM`, `~15 min`) | `python scripts/run_experiments.py --max-docs 0 --dev-queries 300 --test-queries 1000 --seed 42` | `results/cranfield_full_report.json`, `results/gntrvn_full_report.json`, `fig1`–`fig6` |
| **2. GPU ANN & Dual-Protocol (`FAISS Flat/IVF/HNSW`, `AdaRow-MD`)** | `T4 × 2` (`~45 min`) | `python scripts/run_kaggle_gpu_experiments.py --seed 42 --candidate-k 30 --ada-max-chars 1500` | `results/gpu_ann_ablation/cog_tabir_full_report.json`, `fig7`–`fig10` |
| **3. GPU Main (`LearnedRowSelector`, `BGE-M3 3-Way`, `35.8K`, `FeTaQA`, `NQ-Tables 169.9K`)** | `T4 × 2` (`~85 min`, `<5 GB RAM`) | `notebooks/CS419_CoG_TabIR_Kaggle_GPU.ipynb` (`scripts/run_main_gpu_experiments.py`) | `results/gpu_main/cog_tabir_master_report.json`, `learned_row_selector.json`, `fig11` |
| **4. GPU Cross-Backbone `Qwen3-0.6B` (`GN-TRVN` + `FeTaQA` + `NQ-Tables`)** | `T4 × 2` (`~60–90 min`) | `notebooks/CS419_CoG_TabIR_Qwen3_Kaggle_GPU.ipynb` (`scripts/run_qwen3_supplement.py`) | `results/gpu_qwen3/qwen3_supplement_report.json`, `fig12` |
| **5. GPU Pareto `512/1024/2048` Oracle + `NQ-Tables` Symmetry + Error Analysis** | `T4 × 2` (`~20–25 min` w/ cache) | `notebooks/CS419_CoG_TabIR_Pareto_Kaggle_GPU.ipynb` (`scripts/run_pareto_context_experiment.py`) | `results/gpu_pareto/pareto_master_report.json`, `pareto_error_analysis.json`, `fig13` |
| **6. GPU Hybrid Semantic+Lexical (`462p`) + 3-Seed + Holm-Bonferroni** | `T4 × 2` (`~35–48 min` w/ cache) | `notebooks/CS419_CoG_TabIR_Hybrid_MultiSeed_Kaggle.ipynb` (`scripts/run_hybrid_multiseed_experiments.py`) | Multi-seed `mean ± std`, 12-feature `ΔKL` & Holm-Bonferroni tables |

---

## 6. Key Artifacts

- **`results/gpu_main/learned_row_selector.json`:** Distilled `396`-parameter SiLU MLP weights (`w_lin[10]`, `b_lin[1]`, `w1[10×32]`, `b1[32]`, `w2[32]`, `b2[1]`), z-score statistics (`mean[10]`, `std[10]`), and permutation `ΔKL` feature importance.
- **`results/gpu_pareto/pareto_error_analysis.json`:** Real Top-10 wins and Top-10 losses of `Learned-AdaRow @ 512` vs `Raw Full MD @ 512` and `Raw Full MD @ 2048` on `GN-TRVN` and `NQ-Tables`.
- **`results/real_examples_for_report.json` & `results/slide13_corpus_and_term_survey.json`:** Real corpus statistics, Luhn top-RP terms, VByte hex dumps, and real query case studies from `GN-TRVN` & `Cranfield`.
