"""Answer-level scoring that needs no model: SQuAD EM / F1, abstentions, span merging."""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)
_ABSTAIN = re.compile(r"^(unknown|i don'?t know|not (stated|mentioned|specified|given)|"
                      r"(the )?(audio|recording|transcript|excerpt)s? (does|do) not)")


def normalize_answer(s: str) -> str:
    """The official SQuAD v1.1 normalisation: lowercase, no punctuation/articles/extra spaces."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def exact_match(prediction: str, references: list[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(r) for r in references))


def f1(prediction: str, references: list[str]) -> float:
    """Token F1, max over references (SQuAD v1.1)."""
    p = normalize_answer(prediction).split()
    best = 0.0
    for r in references:
        g = normalize_answer(r).split()
        common = sum((Counter(p) & Counter(g)).values())
        if common:
            prec, rec = common / len(p), common / len(g)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def is_abstention(answer: str) -> bool:
    """True for empty answers and for "unknown" / "I don't know" style refusals."""
    a = answer.strip().strip("\"'").lower()
    return not a or bool(_ABSTAIN.match(a))


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Overlapping or touching time spans merged, in time order."""
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def merge_pieces(windows: list[tuple[str, float, float]],
                 pieces: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Windows ``(recording, start, end)`` of an assembled haystack, merged where they touch
    inside one piece, in the order a listener of the joined file would hear them."""
    def where(w):
        r, s, e = w
        for i, (pr, ps, pe) in enumerate(pieces):
            if pr == r and ps - 1e-6 <= s and e <= pe + 1e-6:
                return i
        raise ValueError(f"window {w} is in no piece of its haystack")

    by_piece: dict[int, list[tuple[float, float]]] = {}
    for w in windows:
        by_piece.setdefault(where(w), []).append((w[1], w[2]))
    return [(pieces[i][0], s, e) for i in sorted(by_piece) for s, e in merge_spans(by_piece[i])]
