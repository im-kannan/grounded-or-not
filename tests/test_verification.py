"""Focused tests for claim extraction and verification behavior."""

import unittest

from grounded_or_not.claims import extract_claims
from grounded_or_not.verification import Verdict, verify_answer, verify_claim


class ClaimExtractionTests(unittest.TestCase):
    def test_splits_sentences_and_ignores_empty_lines(self) -> None:
        self.assertEqual(
            extract_claims("First claim.\n\nSecond claim!"),
            ["First claim.", "Second claim!"],
        )

    def test_empty_answer_has_no_claims(self) -> None:
        self.assertEqual(extract_claims("  \n "), [])


class VerificationTests(unittest.TestCase):
    def test_supported_unsupported_and_partially_supported_examples(self) -> None:
        reference = (
            "Customers may cancel an order within 30 days of purchase. "
            "Customers are eligible for a refund when an order is cancelled within that period."
        )
        answer = (
            "Customers may cancel an order within 30 days of purchase. "
            "Customers receive a free replacement. "
            "Customers may cancel an order within 30 days and receive a full refund."
        )

        results = verify_answer(reference, answer)

        self.assertEqual(
            [result.verdict for result in results],
            [
                Verdict.SUPPORTED,
                Verdict.UNSUPPORTED,
                Verdict.PARTIALLY_SUPPORTED,
            ],
        )
        self.assertIsNotNone(results[0].evidence)
        self.assertIsNone(results[1].evidence)
        self.assertIsNotNone(results[2].evidence)
        self.assertTrue(all(result.explanation for result in results))

    def test_numerical_mismatch_is_contradicted(self) -> None:
        result = verify_claim(
            "Customers may cancel an order within 90 days of purchase.",
            "Customers may cancel an order within 30 days of purchase.",
        )

        self.assertEqual(result.verdict, Verdict.CONTRADICTED)
        self.assertIn("30 days", result.evidence)

    def test_numeric_comparison_uses_selected_sentence(self) -> None:
        reference = (
            "Customers may cancel within 30 days of purchase. "
            "Refunds are processed within 90 days."
        )
        result = verify_claim("Refunds are processed within 90 days.", reference)

        self.assertEqual(result.verdict, Verdict.SUPPORTED)
        self.assertEqual(result.evidence, "Refunds are processed within 90 days.")

    def test_date_and_percentage_mismatches_are_contradicted(self) -> None:
        cases = (
            (
                "The appointment is on March 6, 2025.",
                "The appointment is on March 5, 2025.",
            ),
            ("A fee of 15% applies.", "A fee of 10% applies."),
        )
        for claim, reference in cases:
            with self.subTest(claim=claim):
                self.assertEqual(
                    verify_claim(claim, reference).verdict,
                    Verdict.CONTRADICTED,
                )

    def test_negation_mismatch_is_contradicted(self) -> None:
        cases = (
            (
                "Customers are not eligible for a refund.",
                "Customers are eligible for a refund.",
            ),
            ("Returns are prohibited.", "Returns are allowed."),
            ("Customers cannot cancel orders.", "Customers can cancel orders."),
        )

        for claim, reference in cases:
            with self.subTest(claim=claim):
                self.assertEqual(
                    verify_claim(claim, reference).verdict,
                    Verdict.CONTRADICTED,
                )

    def test_negation_contractions_are_contradicted(self) -> None:
        cases = (
            ("The customer doesn't qualify for a refund.", "The customer does qualify for a refund."),
            ("The customer isn't eligible for a refund.", "The customer is eligible for a refund."),
            ("Customers aren't eligible for a refund.", "Customers are eligible for a refund."),
            ("The customer won't receive a refund.", "The customer will receive a refund."),
        )
        for claim, reference in cases:
            with self.subTest(claim=claim):
                result = verify_claim(claim, reference)
                self.assertEqual(result.verdict, Verdict.CONTRADICTED)

    def test_unrelated_claim_has_no_evidence(self) -> None:
        result = verify_claim(
            "The moon is made of cheese.",
            "Customers may cancel an order within 30 days of purchase.",
        )

        self.assertEqual(result.verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(result.evidence)

    def test_paraphrased_claim_is_not_marked_supported(self) -> None:
        result = verify_claim(
            "The order can be cancelled within 30 days.",
            "Customers may cancel an order within 30 days of purchase.",
        )

        self.assertEqual(result.verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual(
            result.evidence,
            "Customers may cancel an order within 30 days of purchase.",
        )

    def test_empty_reference_returns_unsupported_without_evidence(self) -> None:
        result = verify_claim("A refund is available.", "")

        self.assertEqual(result.verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(result.evidence)

    def test_empty_answer_returns_no_results(self) -> None:
        self.assertEqual(verify_answer("A refund is available.", ""), [])


if __name__ == "__main__":
    unittest.main()
