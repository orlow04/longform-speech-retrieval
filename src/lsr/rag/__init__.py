"""End-to-end speech RAG: retrieved audio -> generated answer -> graded answer.

``scoring`` needs nothing beyond the core; ``generate`` and ``judge`` load
models (the ``rag`` extra) and are imported only by the scripts that use them.
"""

from lsr.rag.scoring import exact_match, f1, is_abstention, merge_spans, normalize_answer

__all__ = ["exact_match", "f1", "is_abstention", "merge_spans", "normalize_answer"]
