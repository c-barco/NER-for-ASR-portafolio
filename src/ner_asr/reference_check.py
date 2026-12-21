"""Flag clips whose EuroSpeech reference looks wrong for the audio.

EuroSpeech's reference (`human_transcript`) is the official parliamentary record
aligned to the audio, not a verbatim transcript. Some segments are clearly wrong
(the reference covers only part of the speech, or describes different speech),
and some contain glued words from the source text ("istestamenttothecommitmentof").

A clip is compared with two ASR transcripts:

* ``whisper``: EuroSpeech's own ``asr_transcript`` (Whisper Turbo, the model the
  corpus authors used for alignment), and
* ``granite``: the baseline Granite transcription (no keywords).

Flags (a clip can have several):

``glued_words``
    A token matches consecutive words in an ASR transcript. Long runs may
    also include function words or words elsewhere in the reference.
``both_asr_disagree``
    The reference differs from *both* ASR outputs by more than ``max_cer`` while
    the two ASR outputs agree with each other (their difference is at most
    ``max_cer``). If the two ASR outputs also disagree with each other, the audio
    is probably just hard, and the clip is not flagged.
``reference_shorter_than_speech``
    Granite's output is much longer than the reference, or both transcripts
    contain the same substantial passage missing from the reference.
``reference_longer_than_speech``
    The reference is much longer than both ASR outputs.
``no_granite_output``
    Granite failed or returned nothing, so the clip cannot be compared.
``previous_drop``
    A previously excluded recording no longer triggers automatic flags.
    The review table keeps it pending until a new decision is recorded.

Flags only select clips for listening; a person decides which clips are dropped.
Character error rates are computed on normalised text without spaces, digits
and number words, so glued words and "700" vs "seven hundred" do not count as
disagreement.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .normalize import normalize_text

FLAGS = (
    "glued_words",
    "both_asr_disagree",
    "reference_shorter_than_speech",
    "reference_longer_than_speech",
    "no_granite_output",
    "previous_drop",
)

_NUMBER_WORDS = {
    # English
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "millions", "billion", "billions", "trillion", "percent",
    # German
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn",
    "elf", "zwölf", "hundert", "tausend", "millionen", "milliarde", "milliarden", "prozent",
}
_WORD_RUN = re.compile(r"[^\W_]+")
_SINGLE_CHAR_WORDS = {"a", "i"}
# Glue words that join the pieces of a long glued run ("sudanwasalsoraisedbythehon").
# Used only for runs of >= LONG_RUN chars that split into >= 3 pieces.
_FUNCTION_WORDS = set(
    """
    a an the and or but nor of to in on at by for from with without into onto as than then so if
    is are was were be been being am have has had do does did not no yes that this these those
    it its he she they we you i me him her us them his their our my your who whom whose which what
    when where why how there here will would can could should shall may might must more most less
    also all any some such very only just even still about over under after before between up out
    hon mr mrs ms dr sir lady gentleman friend member members minister ministers government house
    der die das den dem des ein eine einen einem einer und oder aber von zu im in am an auf aus bei
    mit nach für über unter vor ist sind war waren hat haben wird werden nicht kein keine dass wir
    sie er es ich ihr auch noch nur sehr herr frau kollege kollegen
    """.split()
)
LONG_RUN = 12


def comparable_chars(text: str | None) -> str:
    """Normalised text without spaces, digits or number words."""
    tokens = [t for t in normalize_text(text).split() if t not in _NUMBER_WORDS]
    return "".join(ch for ch in "".join(tokens) if not ch.isdigit())


def char_error(reference: str | None, hypothesis: str | None) -> float:
    """CER of ``hypothesis`` against ``reference`` on `comparable_chars` text."""
    import jiwer

    ref, hyp = comparable_chars(reference), comparable_chars(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.cer(ref, hyp)) if hyp else 1.0


# --------------------------------------------------------------------------- #
# Glued words
# --------------------------------------------------------------------------- #
def _segment(word: str, vocab: set[str], max_piece: int = 30) -> list[str] | None:
    """Split ``word`` into the fewest pieces that are all in ``vocab``."""
    best: list[list[str] | None] = [None] * (len(word) + 1)
    best[0] = []
    for end in range(1, len(word) + 1):
        for start in range(max(0, end - max_piece), end):
            prev = best[start]
            if prev is None or word[start:end] not in vocab:
                continue
            if best[end] is None or len(prev) + 1 < len(best[end]):
                best[end] = prev + [word[start:end]]
    return best[-1]


def _acceptable(pieces: list[str] | None, minimum: int) -> bool:
    return bool(pieces) and len(pieces) >= minimum and not any(
        len(p) == 1 and p not in _SINGLE_CHAR_WORDS for p in pieces
    )


def find_glued_words(text: str, asr_texts: list[str | None], min_chars: int = 6) -> list[str]:
    """Word runs in ``text`` that are several spoken words written without spaces."""
    transcripts = [normalize_text(a).split() for a in asr_texts if a]
    vocab = {t for words in transcripts for t in words}
    if not text or not vocab:
        return []
    runs = [m.group(0) for m in _WORD_RUN.finditer(unicodedata.normalize("NFKC", text))]
    own = {run.lower() for run in runs}
    candidates = {w for w in own - vocab if len(w) >= min_chars}
    if not candidates:
        return []
    longest = max(map(len, candidates))
    consecutive = set()
    for words in transcripts:
        for start in range(len(words)):
            joined = ""
            for end in range(start, len(words)):
                piece = words[end]
                if len(piece) == 1 and piece not in _SINGLE_CHAR_WORDS:
                    break
                joined += piece
                if len(joined) > longest:
                    break
                if end > start and joined in candidates:
                    consecutive.add(joined)
    glued = []
    for run in runs:
        low = run.lower()
        if low not in candidates:
            continue
        if low in consecutive:
            glued.append(run)
        elif len(low) >= LONG_RUN:
            parts = _segment(low, (vocab | own | _FUNCTION_WORDS) - {low})
            if _acceptable(parts, 3) and sum(p in vocab for p in parts) >= 2:
                glued.append(run)
    return glued


def _extra_passages(reference: str, transcript: str) -> set[str]:
    ref = normalize_text(reference).split()
    spoken = normalize_text(transcript).split()
    passages = set()
    for tag, _, _, start, end in SequenceMatcher(None, ref, spoken, autojunk=False).get_opcodes():
        if tag == "insert" and end - start >= 5:
            passage = comparable_chars(" ".join(spoken[start:end]))
            if len(passage) >= 20 and passage not in comparable_chars(reference):
                passages.add(passage)
    return passages


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
@dataclass
class ReferenceFlags:
    flags: list[str] = field(default_factory=list)
    glued_words: list[str] = field(default_factory=list)
    cer_ref_vs_whisper: float | None = None
    cer_ref_vs_granite: float | None = None
    cer_whisper_vs_granite: float | None = None
    ref_chars: int = 0
    granite_chars: int = 0
    whisper_chars: int | None = None


def flag_reference(
    reference: str,
    granite_text: str | None,
    whisper_text: str | None,
    *,
    max_cer: float = 0.30,
    length_ratio: float = 1.5,
    min_length_gap_chars: int = 30,
) -> ReferenceFlags:
    has_whisper = bool((whisper_text or "").strip())
    has_granite = bool((granite_text or "").strip())
    out = ReferenceFlags(
        glued_words=find_glued_words(reference, [whisper_text, granite_text]),
        ref_chars=len(comparable_chars(reference)),
        granite_chars=len(comparable_chars(granite_text)),
        whisper_chars=len(comparable_chars(whisper_text)) if has_whisper else None,
    )
    if out.glued_words:
        out.flags.append("glued_words")
    if has_whisper:
        out.cer_ref_vs_whisper = char_error(reference, whisper_text)
    if not has_granite:
        out.flags.append("no_granite_output")
        return out
    out.cer_ref_vs_granite = char_error(reference, granite_text)
    if has_whisper:
        out.cer_whisper_vs_granite = char_error(whisper_text, granite_text)

    def much_longer(a: int, b: int) -> bool:
        return a > length_ratio * b and a - b >= min_length_gap_chars

    if (
        has_whisper
        and out.cer_ref_vs_whisper > max_cer
        and out.cer_ref_vs_granite > max_cer
        and out.cer_whisper_vs_granite <= max_cer
    ):
        out.flags.append("both_asr_disagree")
    if much_longer(out.granite_chars, out.ref_chars) or (
        has_whisper and _extra_passages(reference, granite_text) & _extra_passages(reference, whisper_text)
    ):
        out.flags.append("reference_shorter_than_speech")
    if much_longer(out.ref_chars, out.granite_chars) and (
        out.whisper_chars is None or much_longer(out.ref_chars, out.whisper_chars)
    ):
        out.flags.append("reference_longer_than_speech")
    return out
