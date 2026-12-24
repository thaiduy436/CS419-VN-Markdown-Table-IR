"""Vietnamese Markdown Table Information Retrieval (CS419 - UIT).

Core package organizing the complete IR pipeline across three clean layers:
  - Module 1 (Quân): Dataset loading, Markdown Table Parser, Vietnamese Tokenizer,
    Value/Unit Normalizer (Equivalence Classes), Term Selection (Word's Resolution Power).
  - Module 2 (Duy): Coordinate Inverted Index with Delta-gap + Variable Byte Compression,
    Typed Value Index, and Structured Query Processor.
  - Module 3 (Huy): Retrieval Models (VSM family, Probabilistic/BM25/QL family,
    Proposed SV-BM25F & SV-VSM), Hyperparameter Tuning, TREC Evaluation & Visualization.
"""

__version__ = "1.0.0"
