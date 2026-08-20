"""
Stage 2 — Paragraph Boundary Detection.

Splits normalised text into paragraphs on blank-line boundaries (one or more
consecutive ``\\n\\n``).  Returns ordered ``Paragraph`` named-tuples that carry
character-offset information for downstream stages.
"""

from __future__ import annotations

import re
from typing import NamedTuple


class Paragraph(NamedTuple):
    """
    A single paragraph extracted from the source document.

    Attributes
    ----------
    index:
        0-based paragraph index.
    text:
        The paragraph text (leading/trailing whitespace stripped).
    start_char:
        Character offset in the normalised text where the paragraph begins.
    end_char:
        Character offset where the paragraph ends (exclusive).
    """

    index: int
    text: str
    start_char: int
    end_char: int


# One or more blank lines (two or more newlines) act as paragraph separators.
_PARAGRAPH_SPLIT = re.compile(r"\n{2,}")


def detect_paragraphs(text: str) -> list[Paragraph]:
    """
    Split *text* into paragraphs on blank-line boundaries.

    Parameters
    ----------
    text:
        Normalised input text (output of ``normalize()``).

    Returns
    -------
    list[Paragraph]
        Ordered list of ``Paragraph`` objects. Empty input → empty list.

    Examples
    --------
    >>> paras = detect_paragraphs("Hello world.\\n\\nGoodbye.")
    >>> len(paras)
    2
    >>> paras[0].text
    'Hello world.'
    >>> paras[0].start_char, paras[0].end_char
    (0, 12)
    """
    if not text:
        return []

    paragraphs: list[Paragraph] = []
    cursor = 0

    for idx, raw_para in enumerate(_PARAGRAPH_SPLIT.split(text)):
        stripped = raw_para.strip()
        if not stripped:
            cursor += len(raw_para) + 2  # skip the blank block + separator
            continue

        # Find where the stripped paragraph actually starts in the full text
        local_start = raw_para.index(stripped)
        abs_start = cursor + local_start
        abs_end = abs_start + len(stripped)

        paragraphs.append(
            Paragraph(
                index=len(paragraphs),  # reassigned so gaps don't affect numbering
                text=stripped,
                start_char=abs_start,
                end_char=abs_end,
            )
        )

        cursor += len(raw_para) + 2  # +2 for the '\n\n' separator consumed by split

    return paragraphs
