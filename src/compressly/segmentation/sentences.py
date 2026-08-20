"""
Stage 3 — Sentence Segmentation.

Splits each paragraph into individual sentences and returns a flat list of
``TextSegment`` objects with full index/offset metadata.

Default implementation
----------------------
A regex-based splitter that handles:
- Terminal punctuation: ``.``, ``!``, ``?``
- Common abbreviations: ``Mr.``, ``Dr.``, ``Prof.``, ``St.``, ``vs.``,
  ``e.g.``, ``i.e.``, ``etc.``, ``approx.``, ``fig.``, decimal numbers
- Quoted/parenthetical sentence ends
- Ellipsis (``...``)

Optional ``regex`` library
--------------------------
If the ``regex`` package is installed it will be used instead of ``re`` for
improved Unicode boundary handling.  Falls back to ``re`` silently.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from compressly.core.models import TextSegment
from compressly.segmentation.paragraphs import Paragraph
from compressly.tokenizer.counter import TokenCounter

if TYPE_CHECKING:
    pass

# Try to import the optional 'regex' library for better Unicode support
try:
    import regex as _re_module  # type: ignore[import]
except ImportError:
    import re as _re_module  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Abbreviation guard — these tokens are NOT sentence-ending dots
# ---------------------------------------------------------------------------

_ABBREVS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs",
    "e.g", "i.e", "etc", "approx", "fig", "dept", "est", "govt",
    "inc", "corp", "ltd", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec", "no", "vol", "pp",
    "op", "ed",
}

# Sentence boundary: terminal punctuation followed by whitespace + uppercase
# or end-of-string.  Uses a lookahead so the boundary is a split-point, not
# consumed text.
_SENT_BOUNDARY = _re_module.compile(
    r'(?<!\w\.\w.)'           # not word.word. (e.g. abbreviation in middle)
    r'(?<![A-Z][a-z]\.)'      # not common abbreviation like Mr. Dr.
    r'(?<=\.|\!|\?)'           # must follow . ! ?
    r'(?:\s*[\"\'»\)\]]*\s*)' # optional closing quote/bracket and space
    r'(?=[A-Z\"]|$)',          # followed by capital or end of string
    _re_module.MULTILINE,
)

# Fallback simple splitter (split on . ! ? followed by space+uppercase)
_SIMPLE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')


def _split_sentences_raw(text: str) -> list[str]:
    """
    Split *text* into raw sentence strings using the regex boundary.

    Uses the more powerful ``_SENT_BOUNDARY`` regex, then applies a
    post-filter to re-join sentences that ended with an abbreviation.
    """
    # Use the module-level regex (either `regex` lib or stdlib `re`)
    parts = _SENT_BOUNDARY.split(text.strip())
    sentences: list[str] = []

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Check if this part ends with a known abbreviation (word before last dot)
        # If so, merge with the next part
        if (
            sentences
            and _ends_with_abbreviation(sentences[-1])
        ):
            sentences[-1] = sentences[-1].rstrip() + " " + part
        else:
            sentences.append(part)

    return sentences if sentences else [text.strip()] if text.strip() else []


def _ends_with_abbreviation(sentence: str) -> bool:
    """Return True if *sentence* ends with a known abbreviation token."""
    words = sentence.split()
    if not words:
        return False
    last_word = words[-1].lower().rstrip(".")
    return last_word in _ABBREVS


def segment_sentences(
    paragraphs: list[Paragraph],
    counter: TokenCounter | None = None,
) -> list[TextSegment]:
    """
    Split each paragraph into sentences and return a flat list of
    ``TextSegment`` objects.

    Parameters
    ----------
    paragraphs:
        Ordered list of ``Paragraph`` objects from the paragraph detector.
    counter:
        ``TokenCounter`` used to populate ``TextSegment.token_count``.
        Defaults to the standard whitespace counter.

    Returns
    -------
    list[TextSegment]
        Flat, globally-ordered list of all sentence segments.

    Notes
    -----
    - ``global_index`` is monotonically increasing across all paragraphs.
    - ``start_char`` / ``end_char`` are offsets in the normalised document
      text (i.e. the same coordinate space as ``Paragraph.start_char``).
    """
    if counter is None:
        counter = TokenCounter()

    segments: list[TextSegment] = []
    global_idx = 0

    for para in paragraphs:
        raw_sentences = _split_sentences_raw(para.text)
        # Track position within the paragraph text for offset calculation
        search_start = 0

        for sent_idx, sent_text in enumerate(raw_sentences):
            sent_stripped = sent_text.strip()
            if not sent_stripped:
                continue

            # Find this sentence in the paragraph text to get its offsets
            local_start = para.text.find(sent_stripped, search_start)
            if local_start == -1:
                # Fallback: position approximately
                local_start = search_start
            local_end = local_start + len(sent_stripped)
            search_start = local_end

            abs_start = para.start_char + local_start
            abs_end = para.start_char + local_end

            seg_id = f"seg-{global_idx:04d}"
            segments.append(
                TextSegment(
                    id=seg_id,
                    text=sent_stripped,
                    paragraph_index=para.index,
                    sentence_index=sent_idx,
                    global_index=global_idx,
                    start_char=abs_start,
                    end_char=abs_end,
                    token_count=counter.count(sent_stripped),
                )
            )
            global_idx += 1

    return segments
