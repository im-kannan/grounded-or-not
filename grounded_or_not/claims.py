"""Claim extraction helpers."""

import re


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_claims(answer: str) -> list[str]:
    """Split an answer into non-empty, sentence-sized claims."""
    if not answer or not answer.strip():
        return []

    return [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(answer.strip())
        if sentence.strip()
    ]
