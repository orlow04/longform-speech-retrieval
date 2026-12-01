"""Locate a known sentence in time from ASR chunks.

SPIRAL gives the index of its key sentence, not its time, so out of the box its
gold span is the whole ~87 s recording, while Spoken-SQuAD's is a sentence and
CORAAL-QA's a ~8 s span. Comparing them at matched granularity needs a time for
the key sentence. Whisper's chunk timestamps provide one: the run of 1 to
``max_join`` consecutive chunks inside the source recording whose words best
match the sentence (token F1). The match score is kept, so poor alignments can
be left at recording level rather than trusted.
"""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def token_f1(a: list[str], b: list[str]) -> float:
    common = sum((Counter(a) & Counter(b)).values())
    if not common:
        return 0.0
    p, r = common / len(b), common / len(a)
    return 2 * p * r / (p + r)


def align_sentence(sentence: str, chunks, start_s: float, end_s: float,
                   max_join: int = 3) -> tuple[float, float, float] | None:
    """``(start_s, end_s, f1)`` of the best run of chunks whose midpoints lie in the span.

    ``chunks``: objects with ``start_s``, ``end_s``, ``text`` (``lsr.backends.asr.Chunk``).
    Ties go to the shorter run, then the earlier one. None if no chunk is inside.
    """
    target = words(sentence)
    inside = [c for c in chunks if start_s <= (c.start_s + c.end_s) / 2 < end_s]
    if not target or not inside:
        return None
    best = None
    for i in range(len(inside)):
        for n in range(1, max_join + 1):
            run = inside[i:i + n]
            if len(run) < n:
                break
            score = token_f1(target, words(" ".join(c.text for c in run)))
            if best is None or score > best[2] + 1e-12:
                best = (run[0].start_s, run[-1].end_s, score)
    return best


def align_sentences(sentences: list[str], chunks, start_s: float, end_s: float,
                    max_join: int = 3, min_f1: float = 0.3) -> list[tuple[float, float, float]]:
    """Times for consecutive sentences of one passage: ``[(start_s, end_s, f1)]``.

    Monotonic: each sentence's run of chunks starts no earlier than the
    previous sentence's. A sentence matched below ``min_f1`` takes the end of
    the previous one as a zero-length point, so its text still lands next to
    its neighbours when windows collect text by midpoint.
    """
    inside = [c for c in chunks if start_s <= (c.start_s + c.end_s) / 2 < end_s]
    out, first, prev_end = [], 0, start_s
    for sentence in sentences:
        target, best = words(sentence), None
        for i in range(first, len(inside)):
            for n in range(1, max_join + 1):
                run = inside[i:i + n]
                if len(run) < n or not target:
                    break
                score = token_f1(target, words(" ".join(c.text for c in run)))
                if best is None or score > best[3] + 1e-12:
                    best = (i, run[0].start_s, run[-1].end_s, score)
        if best is None or best[3] < min_f1:
            out.append((prev_end, prev_end, best[3] if best else 0.0))
            continue
        first, prev_end = best[0], best[2]
        out.append((best[1], best[2], best[3]))
    return out
