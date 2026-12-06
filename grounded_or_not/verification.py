"""Deterministic evidence matching and claim verification."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
import re

from .claims import extract_claims


class Verdict(str, Enum):
    """A claim's relationship to the supplied reference."""

    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially supported"
    CONTRADICTED = "Contradicted"
    UNSUPPORTED = "Unsupported"


@dataclass(frozen=True)
class ClaimResult:
    """Structured verification result for one claim."""

    claim: str
    verdict: Verdict
    evidence: str | None
    explanation: str

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable representation."""
        result = asdict(self)
        result["verdict"] = self.verdict.value
        return result


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "for", "from", "in", "is", "it", "its", "of", "on", "or", "our",
    "that", "the", "their", "these", "this", "those", "to", "was", "were",
    "which", "who", "with", "you", "your",
}
_MIN_EVIDENCE_COVERAGE = 0.25
_MIN_SHARED_TERMS = 2
_TOKEN_PATTERN = re.compile(r"\b[\w]+(?:['’][\w]+)?\b", re.UNICODE)
_REFERENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")

_DATE_PATTERNS = (
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4}\b",
        re.IGNORECASE,
    ),
)
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%d/%m/%Y",
    "%d/%m/%y",
    "%B %d, %Y",
    "%B %d %Y",
    "%d %B %Y",
)
_QUANTITY_PATTERN = re.compile(
    r"(?P<currency>[$€£])?\s*"
    r"(?P<value>\b\d[\d,]*(?:\.\d+)?\b)\s*"
    r"(?P<unit>%|percent(?:age)?(?:\s+points?)?|days?|weeks?|months?|"
    r"years?|hours?|hrs?|minutes?|mins?|seconds?|secs?)?",
    re.IGNORECASE,
)
_DURATION_SECONDS = {
    "second": 1,
    "minute": 60,
    "hour": 3600,
    "day": 86400,
    "week": 604800,
}

_NEGATION_PATTERN = re.compile(
    r"\b(?:cannot|can['’]t|can\s+not|won['’]t|will\s+not|"
    r"don['’]t|do\s+not|doesn['’]t|does\s+not|"
    r"isn['’]t|is\s+not|aren['’]t|are\s+not|"
    r"wasn['’]t|was\s+not|weren['’]t|were\s+not|"
    r"not|no|never)\b",
    re.IGNORECASE,
)
_NEGATION_AUXILIARIES = {"are", "can", "do", "does", "is", "was", "were", "will"}
_POLARITY_PATTERNS = {
    "eligibility": (
        re.compile(r"\b(?:not\s+eligible|ineligible)\b", re.IGNORECASE),
        re.compile(r"\beligible\b", re.IGNORECASE),
    ),
    "permission": (
        re.compile(
            r"\b(?:not\s+allowed|not\s+permitted|prohibited|forbidden)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:allowed|permitted)\b", re.IGNORECASE),
    ),
    "ability": (
        re.compile(r"\b(?:cannot|can't|can\s+not)\b", re.IGNORECASE),
        re.compile(r"\bcan\b", re.IGNORECASE),
    ),
    "possibility": (
        re.compile(r"\bmay\s+not\b", re.IGNORECASE),
        re.compile(r"\bmay\b", re.IGNORECASE),
    ),
}
_QUALIFIER_PATTERN = re.compile(
    r"\b(?:except|unless|only\s+if|provided\s+that|subject\s+to|if)\b",
    re.IGNORECASE,
)


def split_reference(reference: str) -> list[str]:
    """Split reference text into non-empty sentences."""
    if not reference or not reference.strip():
        return []
    return [
        sentence.strip()
        for sentence in _REFERENCE_BOUNDARY.split(reference.strip())
        if sentence.strip()
    ]


def _tokens(text: str) -> list[str]:
    return [token.casefold().replace("’", "'") for token in _TOKEN_PATTERN.findall(text)]


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _tokens(text)
        if token not in _STOP_WORDS
    }


def _evidence_score(claim: str, sentence: str) -> tuple[float, int]:
    """Score a sentence for retrieval only; the score cannot establish support."""
    claim_terms = _content_tokens(claim)
    if not claim_terms:
        return (0.0, 0)
    shared = claim_terms & _content_tokens(sentence)
    return (len(shared) / len(claim_terms), len(shared))


def rank_evidence(claim: str, reference: str) -> str | None:
    """Return the best sufficiently relevant sentence, or None if no match qualifies."""
    sentences = split_reference(reference)
    if not sentences:
        return None
    best = max(sentences, key=lambda sentence: _evidence_score(claim, sentence))
    coverage, shared_terms = _evidence_score(claim, best)
    exact_phrase = _contains_contiguous_sequence(_tokens(claim), _tokens(best))
    shared_polarity = bool(_polarity_signs(claim).keys() & _polarity_signs(best).keys())
    if coverage < _MIN_EVIDENCE_COVERAGE:
        return None
    if shared_terms < _MIN_SHARED_TERMS and not exact_phrase and not (
        shared_terms and shared_polarity
    ):
        return None
    return best


def _parse_date(value: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", value.strip())
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, date_format).date().isoformat()
        except ValueError:
            continue
    return None


def _numeric_facts(text: str) -> list[tuple[str, float | str]]:
    """Extract comparable date and quantity facts from text."""
    facts: list[tuple[str, float | str]] = []
    masked = list(text)

    for date_pattern in _DATE_PATTERNS:
        for match in date_pattern.finditer(text):
            parsed = _parse_date(match.group())
            if parsed is not None:
                facts.append(("date", parsed))
                masked[match.start():match.end()] = " " * (match.end() - match.start())

    remaining = "".join(masked)
    for match in _QUANTITY_PATTERN.finditer(remaining):
        value = float(match.group("value").replace(",", ""))
        currency = match.group("currency")
        unit = (match.group("unit") or "").casefold()

        if currency:
            category = f"currency:{currency}"
        elif unit in {"%", "percent", "percentage", "percentage point", "percentage points"}:
            category = "percentage"
        elif unit:
            normalized_unit = unit.rstrip("s")
            if normalized_unit in _DURATION_SECONDS:
                category = "duration:seconds"
                value *= _DURATION_SECONDS[normalized_unit]
            elif normalized_unit in {"hr", "min", "sec"}:
                category = "duration:seconds"
                value *= {"hr": 3600, "min": 60, "sec": 1}[normalized_unit]
            else:
                category = f"duration:{normalized_unit}"
        else:
            category = "number"

        facts.append((category, value))
    return facts


def _numeric_comparison(claim: str, evidence: str) -> tuple[bool, bool]:
    """Return (has_conflict, all_claim_details_align)."""
    claim_facts = _numeric_facts(claim)
    evidence_facts = _numeric_facts(evidence)
    if not claim_facts and not evidence_facts:
        return (False, True)
    if not claim_facts or not evidence_facts:
        return (False, False)

    evidence_by_category: dict[str, list[float | str]] = {}
    for category, value in evidence_facts:
        evidence_by_category.setdefault(category, []).append(value)

    for category, claim_value in claim_facts:
        values = evidence_by_category.get(category, [])
        if values and claim_value not in values:
            return (True, False)

    if len(claim_facts) == len(evidence_facts) == 1:
        if claim_facts[0][0] != evidence_facts[0][0]:
            return (True, False)

    return (
        False,
        Counter(claim_facts) == Counter(evidence_facts),
    )


def _polarity_signs(text: str) -> dict[str, int]:
    signs: dict[str, int] = {}
    for family, (negative_pattern, positive_pattern) in _POLARITY_PATTERNS.items():
        if negative_pattern.search(text):
            signs[family] = -1
        elif positive_pattern.search(text):
            signs[family] = 1
    return signs


def _without_negation(text: str) -> list[str]:
    without_negation = _NEGATION_PATTERN.sub(" ", text)
    return [
        token
        for token in _tokens(without_negation)
        if token not in _NEGATION_AUXILIARIES
    ]


def _is_subsequence(needles: list[str], haystack: list[str]) -> bool:
    if not needles:
        return False
    position = 0
    for token in haystack:
        if token == needles[position]:
            position += 1
            if position == len(needles):
                return True
    return False


def _contains_contiguous_sequence(needles: list[str], haystack: list[str]) -> bool:
    if not needles or len(needles) > len(haystack):
        return False
    width = len(needles)
    return any(
        haystack[index:index + width] == needles
        for index in range(len(haystack) - width + 1)
    )


def _polarity_conflict(claim: str, evidence: str) -> bool:
    claim_signs = _polarity_signs(claim)
    evidence_signs = _polarity_signs(evidence)
    if any(
        claim_signs[family] != evidence_signs[family]
        for family in claim_signs.keys() & evidence_signs.keys()
    ):
        return True

    if bool(_NEGATION_PATTERN.search(claim)) == bool(_NEGATION_PATTERN.search(evidence)):
        return False

    claim_base = _without_negation(claim)
    evidence_base = _without_negation(evidence)
    return (
        _is_subsequence(claim_base, evidence_base)
        or _is_subsequence(evidence_base, claim_base)
    )


def _direct_phrase_match(claim: str, evidence: str) -> bool:
    """Require the claim's complete token sequence, not just overlapping keywords."""
    return _contains_contiguous_sequence(_tokens(claim), _tokens(evidence))


def _has_unmatched_qualifier(claim: str, evidence: str) -> bool:
    evidence_qualifiers = _QUALIFIER_PATTERN.findall(evidence)
    if not evidence_qualifiers:
        return False
    claim_text = claim.casefold()
    return any(qualifier.casefold() not in claim_text for qualifier in evidence_qualifiers)


def _has_partial_overlap(claim: str, evidence: str) -> bool:
    claim_terms = _content_tokens(claim)
    if len(claim_terms) < 2:
        return False
    shared = claim_terms & _content_tokens(evidence)
    return len(shared) >= 2 and len(shared) / len(claim_terms) >= 0.5


def verify_claim(claim: str, reference: str) -> ClaimResult:
    """Verify one claim and include its best available evidence sentence."""
    evidence = rank_evidence(claim, reference)
    if evidence is None:
        explanation = (
            "The reference is empty, so there is no evidence to verify this claim."
            if not split_reference(reference)
            else "No sufficiently relevant reference sentence was found for this claim."
        )
        return ClaimResult(
            claim=claim,
            verdict=Verdict.UNSUPPORTED,
            evidence=None,
            explanation=explanation,
        )

    if _polarity_conflict(claim, evidence):
        return ClaimResult(
            claim=claim,
            verdict=Verdict.CONTRADICTED,
            evidence=evidence,
            explanation="The reference expresses the opposite polarity for the same claim.",
        )

    numeric_conflict, numbers_align = _numeric_comparison(claim, evidence)
    if numeric_conflict:
        return ClaimResult(
            claim=claim,
            verdict=Verdict.CONTRADICTED,
            evidence=evidence,
            explanation=(
                "The claim's number, date, duration, or percentage conflicts "
                "with the value stated in the reference."
            ),
        )

    direct_match = _direct_phrase_match(claim, evidence)
    if direct_match and numbers_align and not _has_unmatched_qualifier(claim, evidence):
        return ClaimResult(
            claim=claim,
            verdict=Verdict.SUPPORTED,
            evidence=evidence,
            explanation=(
                "The complete claim appears as a direct phrase in the reference, "
                "and its extracted numerical details and polarity align."
            ),
        )

    if _has_partial_overlap(claim, evidence):
        return ClaimResult(
            claim=claim,
            verdict=Verdict.PARTIALLY_SUPPORTED,
            evidence=evidence,
            explanation=(
                "The reference matches some claim details, but does not directly "
                "establish the complete claim and all of its qualifications."
            ),
        )

    return ClaimResult(
        claim=claim,
        verdict=Verdict.UNSUPPORTED,
        evidence=evidence,
        explanation=(
            "The selected reference sentence does not directly establish this claim; "
            "word overlap alone is not treated as support."
        ),
    )


def verify_answer(reference: str, answer: str) -> list[ClaimResult]:
    """Extract answer claims and return one structured result per claim."""
    return [verify_claim(claim, reference) for claim in extract_claims(answer)]
