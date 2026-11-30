"""Retriever backends behind one protocol."""

from lsr.retrievers.base import Retriever, ScoringRetriever, score_dense, score_maxsim

__all__ = ["Retriever", "ScoringRetriever", "score_dense", "score_maxsim"]
