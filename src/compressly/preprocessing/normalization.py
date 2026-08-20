"""
Stage 1 — Text Normalisation.

Responsibilities
----------------
- Strip the UTF-8 BOM if present.
- Normalise Unicode to NFC (canonical decomposition, canonical composition).
- Normalise line endings to ``\\n`` (CRLF → LF, CR → LF).
- Collapse runs of more than two consecutive blank lines down to exactly two.
- Strip trailing whitespace from every line.
- Strip leading and trailing whitespace from the whole document.

The ``normalize`` function is **idempotent**: ``normalize(normalize(x)) == normalize(x)``
for all inputs *x*.
"""

from __future__ import annotations

import re
import unicodedata

# BOM characters (UTF-8 BOM when decoded, or the Unicode BOM code point)
_BOM = "\ufeff"

# Three or more consecutive blank lines → exactly two blank lines
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    """
    Return a normalised copy of *text*.

    Parameters
    ----------
    text:
        Raw input string (may contain BOM, CRLF, excess blank lines, etc.)

    Returns
    -------
    str
        Normalised string.  The function is idempotent.

    Examples
    --------
    >>> normalize("\\ufeffHello\\r\\nWorld\\r\\n")
    'Hello\\nWorld'
    >>> normalize("A\\n\\n\\n\\n\\nB")
    'A\\n\\nB'
    """
    if not text:
        return text

    # 1. Strip BOM
    if text.startswith(_BOM):
        text = text[len(_BOM):]

    # 2. NFC Unicode normalisation
    text = unicodedata.normalize("NFC", text)

    # 3. Normalise line endings (CRLF → LF, lone CR → LF)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 4. Strip trailing whitespace from each line (preserves indentation)
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 5. Collapse excessive blank lines (> 2 consecutive → 2)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)

    # 6. Strip leading/trailing whitespace from the whole document
    text = text.strip()

    return text
