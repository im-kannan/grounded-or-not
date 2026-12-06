# Grounded or Not

A small, standard-library-only Python CLI that checks sentence-sized claims in
an AI answer against a reference text. Each result includes a verdict, the
highest-ranked reference sentence, and an explanation.

## Requirements

- Python 3.10 or later
- No API keys, external services, or third-party packages
- No install step is needed; run the commands below from the project root.

## Run

From the project root, provide UTF-8 text files:

```powershell
python -m grounded_or_not --reference examples\reference.txt --answer examples\answer.txt
```

The command prints a JSON array with `claim`, `verdict`, `evidence`, and
`explanation` fields for each claim. Verdicts are `Supported`,
`Partially supported`, `Contradicted`, or `Unsupported`.

## Verdicts

- **Supported:** The reference directly supports the claim.
- **Partially supported:** Some details are supported, but the complete claim is not.
- **Contradicted:** The reference contains a detectable conflicting fact.
- **Unsupported:** No sufficiently relevant supporting evidence was found.

Example output from the CLI command above:

```json
[
  {
    "claim": "Customers may cancel an order within 30 days of purchase.",
    "verdict": "Supported",
    "evidence": "Customers may cancel an order within 30 days of purchase.",
    "explanation": "The complete claim appears as a direct phrase in the reference, and its extracted numerical details and polarity align."
  },
  {
    "claim": "Customers receive a free replacement.",
    "verdict": "Unsupported",
    "evidence": null,
    "explanation": "No sufficiently relevant reference sentence was found for this claim."
  },
  {
    "claim": "Customers may cancel an order within 30 days and receive a full refund.",
    "verdict": "Partially supported",
    "evidence": "Customers may cancel an order within 30 days of purchase.",
    "explanation": "The reference matches some claim details, but does not directly establish the complete claim and all of its qualifications."
  }
]
```

## Test

Run the standard-library test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

## How it works

- The answer is split into sentence-sized claims.
- Reference sentences are ranked by informative-word overlap. A minimum
  relevance threshold is applied; when no sentence qualifies, evidence is
  `null` and the claim is Unsupported.
- A claim is Supported only when its complete token sequence appears in the
  evidence, extracted numerical details align, polarity agrees, and no
  unmatched qualifier is detected. Keyword overlap alone never establishes
  support.
- Clear mismatches in recognized numbers, dates, durations, percentages, or
  basic polarity are Contradicted. Partial overlap without a direct match is
  at most Partially supported.
- An empty answer returns an empty result list. With an empty reference, each
  extracted claim is Unsupported and has no evidence sentence.

## Known limitations

This is a deliberately conservative heuristic, not a natural-language
inference system. Sentence-based matching can miss evidence spread across
multiple sentences. Strict phrase matching may classify valid paraphrases as
Partially supported or Unsupported. Heuristic number and polarity detection
can miss unusual formats and complex grammatical scope. It may also select a
superficially similar sentence as evidence. Sentence splitting is basic and
may not handle abbreviations or complex punctuation correctly. Numeric
comparison recognizes common written date formats and common duration units;
ambiguous date formats and unusual unit conversions are not reliably resolved.
Slash-separated dates are tried as month/day before day/month, which can
misinterpret ambiguous dates. Review evidence and explanations rather than
treating the verdict as definitive.

One improvement would be testing broader paraphrases and claim boundaries,
then adding a carefully evaluated local entailment model if the heuristic's
limitations become unacceptable.
