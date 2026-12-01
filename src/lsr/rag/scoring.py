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
