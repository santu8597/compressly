"""
Stage 11 — Token Budget Allocation (Greedy Knapsack).

Selects the optimal subset of segments that fits within the token budget
while maximising total utility (final_score).

Algorithm
---------
1. **Structural anchor reservation** (optional, when
   ``preserve_paragraph_breaks=True``): the first sentence of each paragraph
   is pre-selected up to a reserved-token ceiling (25 % of budget by default).
   This ensures at least one sentence per paragraph always appears.

2. **Primary greedy fill**: remaining candidates are sorted by *utility
   density* (``final_score / token_count``) and added greedily while
   ``running_total + segment_tokens <= available_tokens``.

3. **Local swap pass** (optional): for each un-selected candidate, check
   whether swapping it with the lowest-density selected segment improves
   total utility without exceeding the budget.  At most one pass is done.

Invariant
---------
``sum(token_count for selected) <= budget.available_tokens``
"""

from __future__ import annotations

from compressly.core.models import TextSegment, SegmentScore, TokenBudget, CompressionConfig

# Maximum fraction of the budget reserved for structural anchors.
_ANCHOR_RESERVE_FRACTION = 0.25


def allocate(
    segments: list[TextSegment],
    scores: list[SegmentScore],
    budget: TokenBudget,
    config: CompressionConfig,
) -> list[str]:
    """
    Select the best subset of segment IDs within *budget*.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects in source order.
    scores:
        Corresponding ``SegmentScore`` objects (same order as *segments*).
    budget:
        ``TokenBudget`` describing the available token space.
    config:
        Active ``CompressionConfig``.

    Returns
    -------
    list[str]
        Ordered list of selected ``segment_id`` values (source order preserved
        when ``config.preserve_order`` is ``True``).

    Raises
    ------
    BudgetError
        Implicitly — does not raise; returns empty list if no segment fits.
    """
    if not segments or budget.available_tokens <= 0:
        return []

    # Build a lookup map
    seg_by_id: dict[str, TextSegment] = {s.id: s for s in segments}
    score_by_id: dict[str, SegmentScore] = {sc.segment_id: sc for sc in scores}

    available = budget.available_tokens
    selected_ids: set[str] = set()
    selected_tokens: int = 0

    # -------------------------------------------------------------------
    # Step 1: Structural anchor reservation
    # -------------------------------------------------------------------
    if config.preserve_paragraph_breaks:
        anchor_budget = int(available * _ANCHOR_RESERVE_FRACTION)
        # Identify first sentence of each paragraph (lowest sentence_index per para)
        first_per_para: dict[int, TextSegment] = {}
        for seg in segments:
            pi = seg.paragraph_index
            if pi not in first_per_para or seg.sentence_index < first_per_para[pi].sentence_index:
                first_per_para[pi] = seg

        # Sort anchors by paragraph order and add if they fit
        for pi in sorted(first_per_para.keys()):
            anchor = first_per_para[pi]
            if anchor.id in selected_ids:
                continue
            if selected_tokens + anchor.token_count <= anchor_budget:
                selected_ids.add(anchor.id)
                selected_tokens += anchor.token_count

    # -------------------------------------------------------------------
    # Step 2: Greedy fill by utility density
    # -------------------------------------------------------------------
    candidates = [
        seg for seg in segments
        if seg.id not in selected_ids
    ]

    def utility_density(seg: TextSegment) -> float:
        sc = score_by_id.get(seg.id)
        if sc is None or seg.token_count == 0:
            return 0.0
        return sc.final_score / seg.token_count

    candidates.sort(key=utility_density, reverse=True)

    for seg in candidates:
        if selected_tokens + seg.token_count <= available:
            selected_ids.add(seg.id)
            selected_tokens += seg.token_count

    # -------------------------------------------------------------------
    # Step 3: Local swap pass (improve utility without breaking budget)
    # -------------------------------------------------------------------
    selected_list = [seg_by_id[sid] for sid in selected_ids]
    unselected = [seg for seg in segments if seg.id not in selected_ids]

    if selected_list and unselected:
        # Find lowest-utility selected segment
        selected_list.sort(key=lambda s: score_by_id[s.id].final_score)
        worst_selected = selected_list[0]
        worst_score = score_by_id[worst_selected.id].final_score

        # Find best unselected candidate that could improve utility
        unselected.sort(key=utility_density, reverse=True)
        for candidate in unselected:
            cand_score = score_by_id.get(candidate.id)
            if cand_score is None:
                continue
            if cand_score.final_score <= worst_score:
                break  # sorted descending; no improvement possible
            # Check if swap fits in budget
            new_tokens = selected_tokens - worst_selected.token_count + candidate.token_count
            if new_tokens <= available:
                selected_ids.discard(worst_selected.id)
                selected_ids.add(candidate.id)
                selected_tokens = new_tokens
                break

    # -------------------------------------------------------------------
    # Return IDs in source order
    # -------------------------------------------------------------------
    if config.preserve_order:
        id_to_global: dict[str, int] = {s.id: s.global_index for s in segments}
        return sorted(selected_ids, key=lambda sid: id_to_global[sid])

    return list(selected_ids)
