"""
Stage 12a — Extractive Reconstruction.

Takes the set of selected segment IDs and reconstructs the output text by:

1. Sorting selected segments by ``global_index`` (preserve source order).
2. Grouping consecutive selected segments by ``paragraph_index``.
3. Joining segments within the same paragraph with a single space.
4. Joining different paragraph groups with ``\\n\\n``.

The output is **strictly extractive** — no word is added, changed, or
removed from the selected sentences.
"""

from __future__ import annotations

from collections import defaultdict

from compressly.core.models import TextSegment, CompressionConfig


def reconstruct(
    segments: list[TextSegment],
    selected_ids: list[str],
    config: CompressionConfig,
) -> str:
    """
    Reconstruct the compressed output text from selected segment IDs.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects (needed to look up text by ID).
    selected_ids:
        IDs to include, **already sorted in source order** (output of
        ``allocate()`` with ``preserve_order=True``).
    config:
        Active ``CompressionConfig``.  ``preserve_paragraph_breaks``
        controls whether ``\\n\\n`` is inserted between paragraph groups.

    Returns
    -------
    str
        Reconstructed compressed text.  Empty string if no segments are
        selected.
    """
    if not selected_ids:
        return ""

    id_to_seg: dict[str, TextSegment] = {s.id: s for s in segments}

    # Retrieve selected segments in order
    ordered: list[TextSegment] = [
        id_to_seg[sid] for sid in selected_ids if sid in id_to_seg
    ]

    if not ordered:
        return ""

    if not config.preserve_paragraph_breaks:
        # Simple join — one space between all sentences
        return " ".join(seg.text for seg in ordered)

    # Group into consecutive paragraph runs
    # A "run" is a maximal sequence of selected segments with the same para_idx
    runs: list[list[TextSegment]] = []
    current_run: list[TextSegment] = [ordered[0]]

    for seg in ordered[1:]:
        if seg.paragraph_index == current_run[-1].paragraph_index:
            current_run.append(seg)
        else:
            runs.append(current_run)
            current_run = [seg]
    runs.append(current_run)

    # Join runs
    para_texts = [" ".join(s.text for s in run) for run in runs]
    return "\n\n".join(para_texts)
