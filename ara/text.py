"""Small, dependency-free text utilities shared by BM25, the fake model and the evals."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-@][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")
_CAPITALIZED = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)")
_IDENTIFIER = re.compile(r"\b[A-Za-z]*\d[\w.\-]*\b|\b[A-Z]{2,}-\d+\b")

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "doing",
    "have", "has", "had", "having", "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
    "its", "they", "them", "their", "his", "her", "this", "that", "these", "those", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "can", "could", "should",
    "would", "will", "shall", "may", "might", "must", "not", "no", "yes", "so", "than", "then",
    "there", "here", "into", "about", "over", "under", "again", "further", "once", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "only", "own", "same", "too",
    "very", "s", "t", "just", "also", "get", "gets", "got", "per", "much", "many", "tell",
    "please", "according", "whats",
})


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def term_list(text: str) -> list[str]:
    """Lower-cased, stop-word-free, lightly stemmed terms, in order, with repeats."""
    return [_stem(t) for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def content_terms(text: str) -> set[str]:
    return set(term_list(text))


def key_terms(question: str) -> set[str]:
    """Terms an answer *must* mention: identifiers (codes, numbers, dates) and proper nouns
    that appear mid-sentence. Used by the fake model to avoid answering from a passage that
    merely shares common words with the question."""
    keys = {_stem(t) for m in _IDENTIFIER.findall(question) for t in tokens(m)}
    for m in _CAPITALIZED.findall(question.strip()):
        for t in tokens(m):
            if t not in STOPWORDS and len(t) > 1:
                keys.add(_stem(t))
    return keys


def overlap(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    return len(query_terms & content_terms(text)) / len(query_terms)


def sentences(text: str) -> list[str]:
    out = []
    for raw in _SENTENCE.split(text):
        s = raw.strip().lstrip("-*# ").strip()
        if len(s) > 3:
            out.append(s)
    return out
