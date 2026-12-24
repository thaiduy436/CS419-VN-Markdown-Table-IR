# CoG-TabIR: Coordinate-Grounded Hybrid Retrieval & Distilled Native-Markdown Row Reordering for Table Search

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Course: CS419](https://img.shields.io/badge/UIT-CS419%20Information%20Retrieval-navy.svg)](REPRODUCIBILITY.md)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-Cranfield%20%7C%20GN--TRVN%20%7C%20FeTaQA%20%7C%20NQ--Tables-purple.svg)](REPRODUCIBILITY.md)

**Đề tài (`CS419 — UIT`):** *Nghiên cứu và xây dựng phương pháp truy xuất tài liệu tiếng Việt chứa bảng Markdown dựa trên cấu trúc bảng và đối sánh giá trị.*

---

## Overview & Method

Standard 1D bag-of-words retrieval models (`VSM`, `QL-Dirichlet`, `BM25`) flatten Markdown tables into unstructured token streams, losing 2D `(Row Stub, Column Header) → Cell Value` coordinates, retaining index-only `STT/ID` noise (`55.78%` of `GN-TRVN` tables), detaching header measurement units (`34.76%` of tables), and truncating tail evidence on long tables exceeding `512` reranker tokens.

**CoG-TabIR** addresses these bottlenecks through four modular components aligned with the **`CS419` evaluation rubric**:

1. **Term Selection Comparison (`Raw` vs `Atomic-VN / Porter + Equivalence + Multi-Granularity Date/Unit + Luhn RP`):** Preserves atomic Vietnamese technical compounds (`Atomic-VN`) or canonical Porter stems (`Cranfield`), normalizes units/dates/comparators, and prunes low-resolution noise via Luhn's Word Resolution Power (`70,246 → 62,556` terms on `GN-TRVN`; `8,783 → 3,227` on `Cranfield`).
2. **Multi-Family Retrieval Models & Ranking (`VSM` vs `Probabilistic/BM25F` vs `CoG-TabIR` Neural Hybrid):**
   - **Sparse Structured Stage-1 (`P-BM25F` / `TSV-BM25`):** 4-zone fielded weighting (`Outside / Header / Row Stub / Cell Body`) with `Phrase-IDF`, `Row-BM25`, and `ICF-Weighted Value Matching`.
   - **Hybrid Recall & Stage-2 `Learned-AdaRow-MD`:** Combines sparse `P-BM25F` with dense bi-encoders (`BGE-M3`, `GreenNode/GreenNode-Embedding-Large-VN-V1`, `Qwen3-Embedding-0.6B`) via Dev-calibrated Convex Fusion, then reorders candidate rows using a compact residual **SiLU** MLP (`LearnedRowSelector`: `396` lexical/coordinate params, extensible to `462` hybrid semantic+lexical params via `intfloat/multilingual-e5-small`) distilled via *Listwise KL-Divergence* from a Cross-Encoder teacher on disjoint training tables. Evidence rows are promoted immediately below the header while **preserving 100% native Markdown syntax**.
3. **Indexing & Query Processing:** Fielded Coordinate/Positional Inverted Index with lossless `Δ-gap + VByte` posting compression (`-74.77%` memory vs raw int32) paired with a typed value range index and `FAISS IndexHNSWFlat` vector search (`0.675 ms/query`, `97.24% Recall@10`, `33.6×` faster than exact `FlatIP`).
4. **Rigorous Evaluation (`seed = 42`, Zero Test Leakage):** Full `MAP, P, R, F1, P@1, R@10, NDCG@10`, paired Student's *t*-test, Wilcoxon signed-rank test, and step-down *Holm-Bonferroni* correction across **4 public benchmarks** (`Cranfield`, `GN-TRVN`, `FeTaQA`, `NQ-Tables`) and **2 reranker architecture families** (**Encoder** `BAAI/bge-reranker-v2-m3` & **Causal-LLM** `Qwen/Qwen3-Reranker-0.6B`).

---

## Verified Experimental Results

> All numbers below are verified offline with zero drift via `python scripts/verify_reproducibility.py`. Full-population calibration on all **`35,791`** official `GN-TRVN` test queries reproduces Pham et al. (*ICISN 2026*) within **`≤ 0.01%`** (`bge-m3`: `42.15%`, `GreenNode/GreenNode-Embedding-Large-VN-V1` [`M3-GN-VN`]: `48.32%`).

### 1. Mandatory `Cranfield` Benchmark (`1,400` Docs, `225` Queries, 5-Fold CV `τ`) — Term Selection & Model Comparison

| Model | Term Selection | **MAP** | **P** | **R** | **F1** | **NDCG@10** |
|---|---|---:|---:|---:|---:|---:|
| `VSM-Flat` | Raw Terms (`Vocab=8,783`) | `0.2695` | `0.2374` | `0.4015` | `0.2535` | `0.3163` |
| `VSM-Flat` | **Porter + Luhn RP (`Vocab=3,227`)** | `0.2905` | `0.2360` | `0.4362` | `0.2550` | `0.3315` |
| `QL-Dirichlet (μ=300)` | Porter + Luhn RP | `0.2790` | `0.2638` | `0.3431` | `0.2442` | `0.3266` |
| `BM25-Flat` | Raw Terms | `0.2825` | `0.2619` | `0.3341` | `0.2455` | `0.3368` |
| **`BM25-Flat`** | **Porter + Luhn RP** | **`0.3089`** *(+9.36% `***`)* | **`0.2779`** | **`0.3507`** | **`0.2587`** | **`0.3596`** |

### 2. Main Vietnamese Benchmark: `GN-TRVN` (`44,678` Hard Full & `8,936` Official *ICISN 2026*, `1,000` Uniform Test)

| Model | `44.6K` **MAP** | `44.6K` **Long>512** | `44.6K` **P@1** | `44.6K` **NDCG@10** | `8.9K ICISN` **MAP / Hit@1 / Hit@10** |
|---|---:|---:|---:|---:|---|
| `VSM-Flat (Raw Terms)` | `0.3850` | — | `31.3%` | `0.4136` | — |
| `QL-Dirichlet (Raw, Tuned)` | `0.5110` | — | `43.7%` | `0.5402` | — |
| `BM25-Flat (Raw, Tuned)` | `0.5469` | `0.5977` | `47.5%` | `0.5741` | `0.6598 / 59.6% / 77.7%` |
| `TSV-VSM (+Atomic-VN, Luhn RP, 4-Zone)` | `0.5539` | — | `48.3%` | `0.5824` | — |
| `BM25-Flat (+Atomic-VN + Luhn RP)` *(Term Sel.)* | `0.5687` *(+3.98% `**`)* | — | `50.1%` | `0.5934` | — |
| `BM25F (4-Zone Table Structure)` | `0.5814` | — | `51.3%` | `0.6064` | — |
| `P-BM25F (+Phrase-IDF)` *(Pure CPU Sparse)* | `0.6047` | `0.6377` | `54.0%` | `0.6277` | `0.7087 / 64.8% / 82.0%` |
| `TSV-BM25 (+Row-BM25 + ICF-Val)` *(Pure CPU)* | `0.6057` | — | `54.1%` | `0.6289` | — |
| `Dense: Qwen3-Embedding-0.6B` | `0.3604` | `0.3083` | `29.4%` | `0.3864` | `0.4778 / 40.0% / 62.8%` |
| `Dense: bge-m3 Dense` | `0.3896` | `0.3263` | `32.8%` | `0.4136` | `0.5020 / 43.1% / 63.2%` |
| `Dense: GreenNode-Embedding-Large-VN-V1` | `0.4515` | `0.4214` | `37.2%` | `0.4811` | `0.5736 / 49.6% / 72.0%` |
| `Hybrid: bge-m3 3-Way (D+L+ColBERT)` | `0.4818` | `0.4253` | `42.4%` | `0.5025` | `0.5833 / 50.6% / 72.7%` |
| `CoG-TabIR ZS (BGE + Learned-AdaRow + S1)` | `0.6458` | `0.6878` | `58.6%` | `0.6699` | — |
| `CoG-TabIR ZS (Qwen3-0.6B + Heuristic AdaRow + S1, β=0.70)` | `0.6607` | `0.6832` | `60.5%` | `0.6832` | — |
| **`CoG-TabIR ZS (Qwen3-0.6B + Learned-AdaRow + S1, β=0.80)`** | **`0.6606`** | **`0.6910`** | **`60.3%`** | **`0.6829`** | **`0.7546 / 70.0% / 85.2%`** |
| `CoG-TabIR LoRA (BGE + Learned-AdaRow + S1)` | `0.6857` | `0.7299` | `64.1%` | `0.7026` | `0.7755 / 72.6% / 86.0%` |
| **`CoG-TabIR Peak (+GreenNode-VN S1, LoRA Learned-AdaRow)`** | **`0.6950`** | **`0.7387`** | **`64.8%`** | **`0.7121`** | **`0.7857 / 73.6% / 87.4%`** |

### 3. Cross-Backbone & Cross-Lingual Long-Table Pareto Frontier (`512` vs `1024` vs `2048` Full-Table Oracle)

| Benchmark (`Long > 512` Subset) | Backbone | `Raw @ 512 + S1` | `Raw @ 1024 + S1` | `Raw @ 2048 + S1` *(Oracle)* | **`Learned-AdaRow @ 512 + S1`** | **Speedup vs `@1024` / `@2048`** |
|---|---|---:|---:|---:|---:|---:|
| **`GN-TRVN`** (`n=211`, max `817` tok) | `BGE-v2-m3` | `0.6299` | `0.6814` (`534.4 ms`) | `0.6814` (`625.6 ms`) | **`0.6878`** *(750c: `0.6855`)* | **`1.29×–1.53×`** / **`1.51×–1.79×`** |
| **`GN-TRVN`** (`n=211`, max `817` tok) | `Qwen3-0.6B` | `0.6311` | `0.6953` (`1743.9 ms`) | `0.6929` (`2404.0 ms`) | **`0.6991`** *(750c)* | **`1.52×`** / **`2.10×`** |
| **`NQ-Tables`** (`169.9K`, `n=419`, mean `4,026` tok) | `BGE-v2-m3` | `0.5316` | `0.5575` (`691.8 ms`) | `0.5662` (`1061.8 ms`) | **`0.5513`** *(97.4% Oracle, `p=0.19 ns`)* | **`1.73×–1.96×`** / **`2.66×–3.01×`** |
| **`FeTaQA`** (`2,003` tables, `500q`, `184` Long) | `Qwen3-0.6B` | `MAP 0.9697` | — | — | **`MAP 0.9698`** (`Long 0.9801`, beats Heuristic `**`) | — |

> **Experimental Transparency Notes:**
> - On `GN-TRVN Long>512` (max `817` tokens), `Raw @ 1024` is already `100%` untruncated (same accuracy as `Raw @ 2048`), so both `vs @1024` and `vs @2048` speedups are reported.
> - On `NQ-Tables Long>512` (`n=419`), purely-lexical `Learned-AdaRow @ 512` **standalone** (without `+S1`) scores `0.5170` vs `Raw @ 2048` `0.5573` (`-7.24%`, `t-p=0.0041 **`, `w-p=0.0052`) due to English paraphrase queries on ultra-long tables; similarly, post-LoRA Stage-2 gains on `GN-TRVN` narrow (`0.6857` vs `0.6843`, `ns`). To address lexical-only paraphrase gaps and multi-seed variance, the repository includes `scripts/run_hybrid_multiseed_experiments.py` (12-feature Hybrid Semantic+Lexical `462`-param selector with `intfloat/multilingual-e5-small`, uncapped row distillation, 3 seeds, and Holm-Bonferroni correction).

### 4. Indexing & Compression Summary (`GN-TRVN`, `44,678` Docs)

- **Lexical Index Compression (Lossless `Δ-gap + VByte`):** `Standard Inverted Index`: `31.52 → 8.44 MB (-73.23%)` | `Fielded Coordinate/Positional Index`: `240.69 → 60.73 MB (-74.77%, 100% lossless)`.
- **Vector Index (`FAISS`, `44,678 × 1,024`):** `IndexHNSWFlat (M=32, efSearch=128)` achieves **`0.675 ms/query`** and **`97.24% Recall@10`** (`33.6×` faster than exact `IndexFlatIP`).

![Cross-Backbone & Multi-Benchmark Generalization](results/figures/fig12_multibenchmark_qwen3_and_nqtables.png)
![Pareto Accuracy vs Latency 512/1024/2048](results/figures/fig13_pareto_accuracy_vs_latency.png)

---

## Quick Start

```bash
# 1. Clone & install editable package (CPU core + test tools)
git clone https://github.com/thaiduy436/CS419-VN-Markdown-Table-IR.git
cd CS419-VN-Markdown-Table-IR
pip install -e ".[dev]"

# 2. Verify all JSON suites, exact 396-param LearnedRowSelector & all 13 figures (<10s, offline)
python scripts/verify_reproducibility.py

# 3. Run full unit & integration test suites
pytest -q

# 4. Print verified summary tables (CPU + GPU suites)
python scripts/audit_results.py

# 5. Launch interactive Streamlit demo (requires GN-TRVN data via download script)
streamlit run app.py
```

For full data acquisition and CPU / Kaggle `T4 × 2` GPU reproduction steps, see **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**.

---

## Repository Structure

```text
CS419-VN-Markdown-Table-IR/
├── pyproject.toml                         # PEP 621 package configuration (cog-tabir)
├── requirements.txt                       # Core CPU dependencies
├── requirements-gpu.txt                   # GPU dependencies (PyTorch, transformers>=4.51, FAISS)
├── REPRODUCIBILITY.md                     # Artifact verification & exact command matrix
├── LICENSE                                # MIT License
├── app.py                                 # Interactive Streamlit search & highlight demo
│
├── src/vn_table_ir/
│   ├── schemas.py                         # Core data structures (Zone, NormalizedValue, Posting, QueryPlan)
│   ├── data_loader.py                     # Official GN-TRVN (44,678) & Cranfield (1,400) loaders
│   ├── markdown_parser.py                 # 4-zone Markdown parser (STT skip, forward-fill, unit inheritance)
│   ├── vn_tokenizer.py                    # Atomic-VN compound segmentation, stopwords & equivalence classes
│   ├── en_tokenizer.py                    # English tokenizer + canonical Porter Stemmer (1980)
│   ├── value_normalizer.py                # Numeric/unit/multi-granularity Vietnamese date & comparator parser
│   ├── term_selector.py                   # Luhn Word's Resolution Power term selector
│   ├── compression.py                     # Lossless Δ-gap + Variable-Byte (VByte) posting compression
│   ├── inverted_index.py                  # Standard Inverted Index vs Fielded Coordinate + Typed Value Index
│   ├── query_processor.py                 # Query analysis (terms, phrase bigrams, typed value constraints)
│   ├── models/                            # VSM (Flat/Field/TSV-VSM) & Probabilistic (QL, BM25, BM25F, P/RP/TSV-BM25)
│   ├── learned_row_selector.py            # Listwise KL-distilled SiLU MLP (10-dim 396p & 12-dim 462p Hybrid)
│   ├── table_serializer.py                # SCT-Rep & Heuristic/Semantic/Lexical/Hybrid AdaRow-MD
│   ├── hybrid_fusion.py                   # RRF (k=60), Convex Fusion (Dev α) & Stage-1/2 residual fusion (β)
│   ├── dense_indexer.py                   # PyTorch BGE-M3, Qwen3-0.6B, e5-small RowSemanticEncoder, FAISS & LoRA
│   ├── open_vitabqa_loader.py             # FeTaQA (2K), NQ-Tables (169.9K) & Open-ViTabQA loaders
│   ├── evaluator.py                       # MAP, P/R/F1, NDCG@10, Paired t-test, Wilcoxon & Holm-Bonferroni
│   └── visualization.py                   # 300-DPI figure generator (fig1..fig6)
│
├── scripts/
│   ├── verify_reproducibility.py          # Automated offline artifact, param-count & hygiene verifier
│   ├── audit_results.py                   # Console summary across all experimental suites
│   ├── download_cranfield.py              # Download canonical Cranfield collection
│   ├── download_and_inspect_gntrvn.py     # Download GN-TRVN from Hugging Face
│   ├── run_experiments.py                 # CPU suite (Cranfield + GN-TRVN 44.6K)
│   ├── run_kaggle_gpu_experiments.py      # GPU FAISS Flat/IVF/HNSW, Dual-Protocol & AdaRow-MD suite
│   ├── run_main_gpu_experiments.py        # Main GPU suite (LearnedRowSelector, BGE-M3 3-Way, 35.8K, FeTaQA, NQ-Tables)
│   ├── run_qwen3_supplement.py            # Qwen3-0.6B cross-backbone evaluation across 3 benchmarks
│   ├── run_pareto_context_experiment.py   # Pareto 512/1024/2048 Oracle + NQ-Tables Symmetry + Error Analysis
│   └── run_hybrid_multiseed_experiments.py # Hybrid Semantic+Lexical (462p) + 3-Seed + Holm-Bonferroni suite
│
├── notebooks/
│   ├── CS419_CoG_TabIR_Kaggle_GPU.ipynb             # Kaggle GPU Main Suite
│   ├── CS419_CoG_TabIR_Qwen3_Kaggle_GPU.ipynb       # Kaggle GPU Qwen3 Cross-Backbone
│   ├── CS419_CoG_TabIR_Pareto_Kaggle_GPU.ipynb      # Kaggle GPU Pareto 512/1024/2048
│   └── CS419_CoG_TabIR_Hybrid_MultiSeed_Kaggle.ipynb # Kaggle GPU Hybrid Sem+Lex + 3-Seed + Holm-Bonferroni
│
├── results/                               # Verified JSON/CSV artifacts + 13 publication figures (fig1..fig13)
└── tests/                                 # Unit & integration tests (test_core.py, test_cog_tabir.py)
```

---

## Citation

```bibtex
@misc{cogtabir2026,
  title  = {CoG-TabIR: Coordinate-Grounded Hybrid Retrieval and Distilled Native-Markdown Row Reordering for Table Search},
  author = {thaiduy436 and CS419 Information Retrieval Team, University of Information Technology (UIT -- VNU-HCM)},
  year   = {2026},
  url    = {https://github.com/thaiduy436/CS419-VN-Markdown-Table-IR}
}
```
