"""
Compressly exception hierarchy.

All library exceptions derive from CompresslyError so callers can catch
the whole family with a single ``except CompresslyError`` clause.
"""

from __future__ import annotations


class CompresslyError(Exception):
    """Base class for all Compressly exceptions."""


class BudgetError(CompresslyError):
    """
    Raised when a token-budget constraint cannot be satisfied.

    Examples
    --------
    - Requested budget is smaller than the minimum viable segment.
    - All candidate segments exceed the available token budget.
    """


class SegmentationError(CompresslyError):
    """
    Raised when text cannot be meaningfully segmented.

    Examples
    --------
    - Input text produces zero segments after normalization.
    - A segmenter encounters an internal inconsistency.
    """
