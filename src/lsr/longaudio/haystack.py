"""Haystacks: each question searched in L seconds of its own recording.

Two things make long-audio retrieval hard, and assembled benchmarks tie them
together: how much audio there is to search, and what that audio is. A haystack
fixes the first. For each question it takes a crop of length L of the
question's recording that holds the whole gold span, at a seeded position drawn
uniformly among the valid ones, with crop edges on the window grid. Native and
assembled recordings are then compared at equal L. A generator given "the whole
context" hears exactly the crop the retrievers searched.

A question gets no crop at L when its recording is shorter than L, or when no
window inside a crop overlaps its gold span by the task's minimum. It is then
left out at that L, and the runner reports how many were.

``length=None`` is the whole recording, i.e. the usual within-recording pool.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-6


def query_rng(seed: int, key: str) -> np.random.Generator:
    """A generator that depends only on (seed, key): stable across runs and query order."""
    h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return np.random.default_rng([seed, h])


def choose_crop(gold: tuple[float, float], relevant: list[tuple[float, float]],
                duration: float, length: float, hop: float,
                rng: np.random.Generator) -> tuple[float, float] | None:
    """``(c0, c0 + length)`` with ``c0`` on the hop grid, inside ``[0, duration]``,
    containing all of ``gold`` and at least one ``relevant`` window entirely."""
    g0, g1 = gold
    if duration + _EPS < length or g1 - g0 > length or not relevant:
        return None
    lo, hi = max(0.0, g1 - length), min(g0, duration - length)
    if hi + _EPS < lo:
        return None
    starts = np.arange(np.ceil(lo / hop - _EPS) * hop, hi + _EPS, hop)
    ok = np.zeros(len(starts), dtype=bool)
    for s, e in relevant:
        ok |= (starts >= e - length - _EPS) & (starts <= s + _EPS)
    if not ok.any():
        return None
    c0 = float(starts[ok][rng.integers(ok.sum())])
    return c0, c0 + length


@dataclass
class Haystacks:
    """Per query: the crop and the candidate windows (column indices) inside it."""

    length: float | None
    crop: dict[str, tuple[float, float]] = field(default_factory=dict)
    cols: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "full" if self.length is None else f"L{self.length:g}"


def build_haystacks(task, document_ids: list[str], length: float | None, seed: int,
                    hop: float) -> Haystacks:
    """Crops for every question of a ``LongAudioTask`` that can have one at ``length``."""
    by_rec: dict[str, list[int]] = {}
    for j, d in enumerate(document_ids):
        by_rec.setdefault(task.document_group[d], []).append(j)
    seg = {s.id: s for segs in task.segments.values() for s in segs}
    qrels = task.qrels()
    hay = Haystacks(length)
    for q in task.queries():
        rid = task.query_group[q.id]
        cols = np.array(by_rec.get(rid, []), dtype=np.int64)
        duration = task.recordings[rid]["duration_s"]
        if length is None:
            hay.crop[q.id], hay.cols[q.id] = (0.0, duration), cols
            continue
        relevant = [(seg[d].start_s, seg[d].end_s) for d in qrels[q.id]]
        crop = choose_crop(task.gold_span[q.id], relevant, duration, length, hop,
                           query_rng(seed, f"{q.id}|{length:g}"))
        if crop is None:
            continue
        starts = np.array([seg[document_ids[j]].start_s for j in cols])
        ends = np.array([seg[document_ids[j]].end_s for j in cols])
        inside = (starts >= crop[0] - _EPS) & (ends <= crop[1] + _EPS)
        hay.crop[q.id], hay.cols[q.id] = crop, cols[inside]
    return hay


def rank_in_haystacks(scores: np.ndarray, query_ids: list[str], document_ids: list[str],
                      qrels: dict[str, set[str]], hay: Haystacks, k: int = 5
                      ) -> tuple[list[str], np.ndarray, list[list[str]]]:
    """Rank of the best relevant window among each query's candidates, pessimistic on ties.

    Returns the queries that have a haystack (in ``query_ids`` order), their
    1-based ranks, and their top-``k`` window ids (best first; ties broken by
    window order).
    """
    scores = np.asarray(scores)
    if scores.shape != (len(query_ids), len(document_ids)):
        raise ValueError(f"scores {scores.shape} vs ({len(query_ids)}, {len(document_ids)})")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain NaN or inf")
    index = {d: j for j, d in enumerate(document_ids)}
    kept, ranks, topk = [], [], []
    for i, q in enumerate(query_ids):
        if q not in hay.cols:
            continue
        cols = hay.cols[q]
        rel = np.isin(cols, [index[d] for d in qrels.get(q, ()) if d in index])
        if not rel.any():
            raise ValueError(f"query {q!r}: no relevant window inside its haystack")
        row = scores[i, cols]
        best = row[rel].max()
        kept.append(q)
        ranks.append(1 + int(np.count_nonzero((row >= best) & ~rel)))
        order = np.argsort(-row, kind="stable")[:k]
        topk.append([document_ids[cols[j]] for j in order])
    return kept, np.array(ranks, dtype=np.int64), topk
