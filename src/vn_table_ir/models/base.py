"""Abstract base class for all IR models in the benchmark suite."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import QueryPlan, SearchResult


class BaseRetriever(ABC):
    """Common interface for every baseline, ablation, and proposed retrieval model."""

    def __init__(
        self,
        index: CoordinateInvertedIndex,
        query_processor: Optional[QueryProcessor] = None,
        name: str = "BaseRetriever",
    ) -> None:
        self.index = index
        self.query_processor = query_processor or QueryProcessor(
            vocab=set(index.postings.keys())
        )
        self.name = name

    def search(
        self,
        raw_query: str,
        top_k: int = 10,
        query_id: str = "q0",
        explain: bool = False,
    ) -> List[SearchResult]:
        plan = self.query_processor.analyze(raw_query, query_id=query_id)
        return self.search_plan(plan, top_k=top_k, explain=explain)

    @abstractmethod
    def search_plan(
        self,
        plan: QueryPlan,
        top_k: int = 10,
        explain: bool = False,
    ) -> List[SearchResult]:
        """Execute a parsed QueryPlan and return top_k ranked SearchResults."""

    def get_config(self) -> Dict:
        return {"name": self.name}
