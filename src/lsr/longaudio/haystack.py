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

``build_cross_haystacks`` is the assembled control for a native build: the
same questions and the same number of candidate windows as the native crop,
but only a short block around the gold comes from the question's recording;
the rest is blocks of consecutive windows from *other* recordings (never the
same speaker or interview), in random order. Speech style stays native, the
structure becomes that of a joined dataset. Every embedder scores windows one
at a time, so these haystacks reuse the native window embeddings exactly. In a
real joined file, the few windows that straddle two blocks would also exist;
here they do not.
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
    """Per query: the crop and the candidate windows (column indices) inside it.

    ``pieces`` is set for assembled (cross) haystacks only: the audio a listener
    would hear, in order, as ``(recording_id, start_s, end_s)``. ``crop`` is then
    the gold block inside the question's own recording.
    """

    length: float | None
    crop: dict[str, tuple[float, float]] = field(default_factory=dict)
    cols: dict[str, np.ndarray] = field(default_factory=dict)
    pieces: dict[str, list[tuple[str, float, float]]] = field(default_factory=dict)
    filler: str = "own"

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


def speaker_of(recording_id: str) -> str:
    """CORAAL ids end in ``_<part>`` (``DCB_se1_ag1_f_01_1``): parts of one interview share
    the rest. For other builds this only keeps a recording from filling its own haystack."""
    return recording_id.rsplit("_", 1)[0]


def build_cross_haystacks(task, document_ids: list[str], length: float | None, seed: int,
                          hop: float, block_windows: int = 5, same_source=speaker_of
                          ) -> Haystacks:
    """Assembled haystacks: a gold block from the question's recording plus filler blocks
    of ``block_windows`` consecutive windows from other speakers' recordings.

    A question gets one exactly when it has a native crop at ``length`` (same
    questions as ``build_haystacks``), with as many candidate windows as that
    crop. The gold block is the shortest grid crop of at least
    ``block_windows`` windows that holds the gold span and a relevant window.
    Filler blocks never repeat a window; the last one is cut to fit.
    """
    by_rec: dict[str, list[int]] = {}
    seg = {s.id: s for segs in task.segments.values() for s in segs}
    for j, d in enumerate(document_ids):
        by_rec.setdefault(task.document_group[d], []).append(j)
    for rid in by_rec:
        by_rec[rid].sort(key=lambda j: seg[document_ids[j]].start_s)
    window_s = max(s.end_s - s.start_s for s in seg.values())
    qrels = task.qrels()
    hay = Haystacks(length, filler="other")
    for q in task.queries():
        rid = task.query_group[q.id]
        own = np.array(by_rec.get(rid, []), dtype=np.int64)
        duration = task.recordings[rid]["duration_s"]
        relevant = [(seg[d].start_s, seg[d].end_s) for d in qrels[q.id]]
        starts = np.array([seg[document_ids[j]].start_s for j in own])
        ends = np.array([seg[document_ids[j]].end_s for j in own])
        if length is None:
            n_target = len(own)
        else:
            native = choose_crop(task.gold_span[q.id], relevant, duration, length, hop,
                                 query_rng(seed, f"{q.id}|{length:g}"))
            if native is None:
                continue
            n_target = int(np.count_nonzero((starts >= native[0] - _EPS)
                                            & (ends <= native[1] + _EPS)))
        rng = query_rng(seed, f"{q.id}|{length}|cross")
        block = None
        for m in range(block_windows, max(n_target, block_windows) + 1):
            block = choose_crop(task.gold_span[q.id], relevant, duration,
                                (m - 1) * hop + window_s, hop, rng)
            if block is not None:
                break
        if block is None:
            continue
        gold_cols = own[(starts >= block[0] - _EPS) & (ends <= block[1] + _EPS)]
        donors = [r for r in by_rec if same_source(r) != same_source(rid)
                  and len(by_rec[r]) >= block_windows]
        need, used, blocks = n_target - len(gold_cols), set(), []
        tries = 0
        while need > 0 and donors and tries < 1000:
            tries += 1
            r = donors[rng.integers(len(donors))]
            cols = by_rec[r]
            a = int(rng.integers(len(cols) - block_windows + 1))
            take = cols[a:a + min(block_windows, need)]
            if used & set(take):
                continue
            used |= set(take)
            blocks.append((r, take))
            need -= len(take)
        if need > 0:
            continue
        blocks.insert(int(rng.integers(len(blocks) + 1)), (rid, list(gold_cols)))
        hay.crop[q.id] = block
        hay.cols[q.id] = np.array([j for _, take in blocks for j in take], dtype=np.int64)
        hay.pieces[q.id] = [(r, float(seg[document_ids[take[0]]].start_s),
                             float(seg[document_ids[take[-1]]].end_s)) for r, take in blocks]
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
