"""
Default weight constants and config-validation helpers.
"""

from __future__ import annotations

DEFAULT_WEIGHTS: dict[str, float] = {
    "importance": 0.35,
    "relevance": 0.35,
    "structural": 0.15,
    "redundancy": 0.15,
}


def validate_weights(weights: dict[str, float]) -> None:
    """
    Raise ``ValueError`` if *weights* is not a valid scoring-weight map.

    Rules
    -----
    - Must contain all four keys: ``importance``, ``relevance``,
      ``structural``, ``redundancy``.
    - All values must be non-negative.
    - At least one value must be positive (the total must be > 0).
    """
    required = {"importance", "relevance", "structural", "redundancy"}
    missing = required - weights.keys()
    if missing:
        raise ValueError(f"Missing weight keys: {missing}")

    for key, value in weights.items():
        if value < 0:
            raise ValueError(f"Weight '{key}' must be >= 0, got {value}")

    if sum(weights.values()) <= 0:
        raise ValueError("At least one weight must be positive.")


def redistribute_weights(
    weights: dict[str, float],
    zero_key: str,
) -> dict[str, float]:
    """
    Return a copy of *weights* where *zero_key*'s weight has been
    redistributed proportionally among the remaining keys.

    Used when ``relevance`` weight should be folded into the other dimensions
    because no query was provided.

    Parameters
    ----------
    weights:
        Original weight map (must sum to > 0 after removing *zero_key*).
    zero_key:
        The key whose weight will be zeroed and redistributed.

    Returns
    -------
    dict[str, float]
        New weight map where ``weights[zero_key] == 0.0`` and the total is
        preserved.
    """
    redistributed = dict(weights)
    extra = redistributed.pop(zero_key, 0.0)
    redistributed[zero_key] = 0.0

    remaining_total = sum(v for k, v in redistributed.items() if k != zero_key)
    if remaining_total <= 0 or extra == 0.0:
        return redistributed

    scale = (remaining_total + extra) / remaining_total
    return {
        k: (v * scale if k != zero_key else 0.0)
        for k, v in redistributed.items()
    }
