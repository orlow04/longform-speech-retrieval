"""The retriever protocol.

One protocol, N backends. The protocol exists so that a comparison can change
the speech-to-text bridge while holding the task, the pool and the metric fixed.

Two ways to be a retriever:

1. **In-process** — implement ``Retriever`` and return embeddings directly.
   Convenient, and only possible when the backend's dependencies can be
   installed alongside the core.
2. **Out-of-process** — write the cached-embedding format described in
   ``lsr.store`` from whatever environment or container the backend needs, and
   let the core score it. This is the contract that matters; see docs/DESIGN.md.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from lsr.tasks.base import Document, Query


@runtime_checkable
class Retriever(Protocol):
    """Embeds queries and documents into one shared space.

    Scoring is not the retriever's job. A retriever that cannot express itself
    as two embedding matrices and a dot product — a late-interaction scorer, for
    instance — implements ``ScoringRetriever`` instead.
    """

    name: str

    @property
    def dim(self) -> int:
        """Dimensionality of the shared space."""
        ...

    def embed_queries(self, queries: list[Query]) -> np.ndarray:
        """Return ``[len(queries), dim]``, L2-normalised, rows aligned to input.

        Normalising here rather than at scoring time keeps every backend's
        embeddings directly comparable and makes a dot product the cosine.
        """
        ...

    def embed_documents(self, documents: list[Document]) -> np.ndarray:
        """Return ``[len(documents), dim]``, L2-normalised, rows aligned to input."""
        ...


@runtime_checkable
class ScoringRetriever(Protocol):
    """For retrievers whose score is not a dot product of two vectors.

    Late interaction (max-sim over per-token or per-chunk embeddings) is the
    case this exists for. Implementations own their own scoring, and therefore
    their own efficiency.
    """

    name: str

    def score(self, queries: list[Query], documents: list[Document]) -> np.ndarray:
        """Return a ``[len(queries), len(documents)]`` score matrix, higher is better."""
        ...


def score_dense(query_emb: np.ndarray, document_emb: np.ndarray) -> np.ndarray:
    """Score L2-normalised embeddings into a ``[Nq, Nd]`` cosine matrix.

    One matmul. Not a Python loop with a ``.item()`` per cell — that pattern is
    what made the inherited ``build_similarity_matrix`` unusable past a few
    thousand rows, and the pool here is meant to grow.

    No blocking over documents: at 2k x 2k the matrix is 16 MB. The constraint
    that will bite first is the ``[Nq, Nd]`` output itself, and fixing that
    means returning top-k per query rather than blocking the matmul — a change
    to the contract, to be made when a pool large enough to need it exists.
    """
    query_emb = np.asarray(query_emb)
    document_emb = np.asarray(document_emb)
    if query_emb.ndim != 2 or document_emb.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    if query_emb.shape[1] != document_emb.shape[1]:
        raise ValueError(
            f"dimension mismatch: queries {query_emb.shape[1]}, documents {document_emb.shape[1]}"
        )
    return query_emb @ document_emb.T


def score_maxsim(query_emb: np.ndarray, vector_emb: np.ndarray, offsets: np.ndarray,
                 block: int = 1024) -> np.ndarray:
    """``[Nq, Nd]`` max-sim: each document scores the cosine of its best vector.

    Document ``j`` owns rows ``offsets[j]:offsets[j + 1]`` of ``vector_emb``;
    every row is L2-normalised, as in ``score_dense``. With one vector per
    query this is ColBERT's MaxSim, and CLASP's ``max_sim_similarity_matrix``.
    Queries go in blocks, so the transient ``[block, n_vectors]`` product stays
    small however many vectors the documents hold.
    """
    query_emb = np.asarray(query_emb)
    vector_emb = np.asarray(vector_emb)
    offsets = np.asarray(offsets, dtype=np.int64)
    if query_emb.ndim != 2 or vector_emb.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    if query_emb.shape[1] != vector_emb.shape[1]:
        raise ValueError(
            f"dimension mismatch: queries {query_emb.shape[1]}, vectors {vector_emb.shape[1]}"
        )
    if (offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0
            or offsets[-1] != len(vector_emb) or np.any(np.diff(offsets) < 1)):
        raise ValueError("offsets must rise strictly from 0 to the number of vectors "
                         "(every document needs at least one vector)")
    out = np.empty((len(query_emb), len(offsets) - 1),
                   dtype=np.result_type(query_emb, vector_emb))
    for a in range(0, len(query_emb), block):
        out[a:a + block] = np.maximum.reduceat(query_emb[a:a + block] @ vector_emb.T,
                                               offsets[:-1], axis=1)
    return out
