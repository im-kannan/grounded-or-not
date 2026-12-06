"""Grounded or Not: a small, rule-based claim checker."""

from .verification import ClaimResult, Verdict, verify_answer, verify_claim

__all__ = ["ClaimResult", "Verdict", "verify_answer", "verify_claim"]
