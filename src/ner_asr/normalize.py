"""Text normalisation applied identically to references and predictions.

Based on the lecturer's `normalize()` in mmai_06/03_evaluation_granite.ipynb
(remove punctuation, lowercase, collapse whitespace), with two documented changes:

1. Unicode-aware: NFKC normalisation and removal of *all* Unicode punctuation
   (the lecturer's version only strips ASCII `string.punctuation`, so curly quotes
   or en-dashes survived and counted as errors).
2. Hyphens, dashes and slashes become spaces instead of being deleted, so
   "anti-poverty" -> "anti poverty" (which avoids scoring punctuation as a word difference)
   rather than "antipoverty".

Apostrophes are deleted, as in the lecturer's version ("I'm" -> "im").
Numbers are not verbalised. "120" and "one hundred and twenty" score differently.
`normalize_text_numbers` is the same normalisation with numbers written as words
("45%" -> "forty five per cent", "2031" -> "twenty thirty one"), for a second WER
that does not count number formatting as an error.

Raw texts are always stored unchanged; normalisation happens only at scoring time.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "v1-lecturer-based"

_SPACE_LIKE = re.compile(r"[-‐-―/]")
_WS = re.compile(r"\s+")


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _SPACE_LIKE.sub(" ", text)
    # Drop every Unicode punctuation character (category P*), incl. apostrophes.
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    return _WS.sub(" ", text).strip()


def lecturer_normalize(text: str) -> str:
    """Exact copy of the lecturer's normalize() for side-by-side comparison."""
    import string

    text = text.translate(str.maketrans("", "", string.punctuation)).lower().strip()
    return re.sub(r" +", " ", text).strip()


# --------------------------------------------------------------------------- #
# Numbers as words (English), for a WER that ignores number formatting
# --------------------------------------------------------------------------- #
_CURRENCY = {"£": "pounds", "$": "dollars", "€": "euros"}
_NUMBER = re.compile(
    r"(?<!\w)(?P<cur>[£$€])?(?P<num>\d[\d,]*(?:\.\d+)?)(?P<ord>st|nd|rd|th)?"
    r"(?P<scale>\s+(?:thousand|million|billion|trillion)\b)?(?P<pct>\s?%)?(?!\w)",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"\bpercent\b")


def _number_words(m: re.Match) -> str:
    from num2words import num2words

    raw = m.group("num").replace(",", "")
    if m.group("ord") and raw.isdigit():
        words = num2words(int(raw), to="ordinal")
    elif "." in raw:
        words = num2words(float(raw))
    elif len(raw) == 4 and 1100 <= int(raw) <= 2099 and not (m.group("cur") or m.group("pct")):
        words = num2words(int(raw), to="year")
    else:
        words = num2words(int(raw))
    if m.group("scale"):
        words += m.group("scale")
    if m.group("cur"):
        currency = _CURRENCY[m.group("cur")]
        if float(raw) == 1 and not m.group("scale"):
            currency = currency[:-1]
        words += " " + currency
    if m.group("pct"):
        words += " per cent"
    return words


def verbalise_numbers(text: str | None) -> str:
    """Write the numbers of an English text as words; everything else stays unchanged."""
    return _NUMBER.sub(_number_words, text or "")


def normalize_text_numbers(text: str | None) -> str:
    """`normalize_text` with numbers as words, so "37" and "thirty-seven" score the same."""
    return _PERCENT.sub("per cent", normalize_text(verbalise_numbers(text)))
