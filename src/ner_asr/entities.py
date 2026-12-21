"""Named-entity extraction, keyword prompts and entity-aware error analysis.

Used by notebooks/02_ner_and_context_evaluation.ipynb (Steps 3-5).

Design notes
* Entities are extracted from the *cased, punctuated* reference text
  (EuroSpeech `human_transcript`). spaCy relies on capitalisation, so it must
  never see the normalised (lower-cased) text.
* Everything that is compared with ASR output goes through `normalize_text`,
  exactly like WER/CER scoring, so entity matches and WER agree on what a
  "word" is.
* The entity keywords for Step 5 come from the REFERENCE transcript. That is an
  oracle condition (an upper bound): in a real deployment the keyword list would
  come from a meeting invite, a participant list, etc.
"""

from __future__ import annotations

import difflib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from .normalize import normalize_text
from .records import AudioRecord


# --------------------------------------------------------------------------- #
# NER configuration
# --------------------------------------------------------------------------- #
@dataclass
class NERConfig:
    language: str = "en"
    # NOTE: `de_dep_news_trf` (named in the lecture notebook) has NO `ner`
    # component; the German models with NER are the `de_core_news_*` ones.
    models: dict[str, str] = field(
        default_factory=lambda: {"en": "en_core_web_trf", "de": "de_core_news_lg"}
    )
    # English models use OntoNotes labels, German models use WikiNER labels.
    labels: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "en": ("PERSON", "ORG", "GPE", "LOC", "FAC"),
            "de": ("PER", "ORG", "LOC"),
        }
    )
    strip_leading_determiners: bool = True
    min_chars: int = 3
    max_keywords: int = 15  # hard cap for the prompt
    n_distractors: int = 3  # extra, NOT-spoken keywords in the control condition
    seed: int = 42

    @property
    def model_name(self) -> str:
        return self.models[self.language]

    @property
    def keep_labels(self) -> tuple[str, ...]:
        return self.labels[self.language]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["labels"] = {lang: list(labels) for lang, labels in self.labels.items()}
        d["model_name"] = self.model_name
        d["keep_labels"] = list(self.keep_labels)
        return d


def extractor_info(cfg: NERConfig) -> dict:
    try:
        return {**cfg.to_dict(), "spacy_version": version("spacy"), "model_version": version(cfg.model_name)}
    except PackageNotFoundError as exc:
        raise RuntimeError(f"Missing package {exc.name}. Install spaCy and the {cfg.model_name} pipeline.") from exc


def load_nlp(cfg: NERConfig):
    import spacy

    try:
        nlp = spacy.load(cfg.model_name)
    except OSError as exc:
        raise OSError(
            f"spaCy model {cfg.model_name!r} is not installed. Run: "
            f"python -m spacy download {cfg.model_name}"
        ) from exc
    if nlp.lang != cfg.language or "ner" not in nlp.pipe_names:
        raise ValueError(f"{cfg.model_name} must provide NER for {cfg.language}.")
    if not set(cfg.keep_labels).issubset(nlp.get_pipe("ner").labels):
        raise ValueError(f"{cfg.model_name} does not support all configured labels.")
    return nlp


def entities_for_records(
    records: list[AudioRecord], cfg: NERConfig, out: Path, *, run_ner: bool = True, overwrite: bool = False
) -> tuple[dict[str, list[dict]], dict]:
    info = extractor_info(cfg)
    path = out / f"entities_{cfg.language}.jsonl"
    meta = out / f"ner_config_{cfg.language}.json"
    refs = {r.sample_id: r.reference_text for r in records}
    if len(refs) != len(records):
        raise ValueError("Duplicate sample IDs in the evaluation manifest.")
    if not overwrite and path.is_file() and meta.is_file():
        try:
            data = path.read_bytes()
            saved = json.loads(meta.read_bytes())
            if saved == {**info, "entities_sha256": sha256(data).hexdigest()}:
                rows = [json.loads(line) for line in data.splitlines() if line.strip()]
                if len(rows) == len(refs) and {r["sample_id"]: r["reference_text"] for r in rows} == refs:
                    return {r["sample_id"]: r["entities"] for r in rows}, info
        except (ValueError, KeyError, TypeError):
            pass
    if not run_ner:
        raise RuntimeError("No matching entity cache. Enable RUN_NER to extract entities.")
    nlp = load_nlp(cfg)
    extracted = extract_entities(nlp, list(refs.values()), cfg)
    entities = dict(zip(refs, extracted, strict=True))
    data = "".join(
        json.dumps({"sample_id": sid, "reference_text": text, "entities": entities[sid]}, ensure_ascii=False) + "\n"
        for sid, text in refs.items()
    ).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    meta.write_text(json.dumps({**info, "entities_sha256": sha256(data).hexdigest()}, indent=2), encoding="utf-8")
    return entities, info


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
_DETERMINER = re.compile(r"^(the|a|an|der|die|das|den|dem|des)\s+", flags=re.IGNORECASE)


def _clean_entity(text: str, cfg: NERConfig) -> str:
    text = text.strip()
    if cfg.strip_leading_determiners:
        text = _DETERMINER.sub("", text)
    return text.strip(" ,.;:!?\"'")


def filter_entities(items, cfg: NERConfig) -> list[dict]:
    """Apply the configured label set, determiner stripping, length limit and
    per-clip de-duplication.

    Accepts spaCy-style dicts ``{"text", "label"}`` as well as the older cache
    schema ``{"text", "type"}``, so a cached file can never bypass the
    configuration. Returns ``{"text", "norm", "label"}`` dicts in input order.
    """
    keep = set(cfg.keep_labels)
    seen: set[str] = set()
    out: list[dict] = []
    for item in items or []:
        label = str(item.get("label", item.get("type", "")))
        if label not in keep:
            continue
        text = _clean_entity(str(item.get("text", "")), cfg)
        norm = normalize_text(text)
        if len(text) < cfg.min_chars or not norm or norm in seen:
            continue
        seen.add(norm)
        out.append({"text": text, "norm": norm, "label": label})
    return out


def extract_entities(nlp, texts: list[str], cfg: NERConfig, batch_size: int = 32) -> list[list[dict]]:
    """One list of entity dicts per input text (filtered by `filter_entities`)."""
    return [
        filter_entities([{"text": ent.text, "label": ent.label_} for ent in doc.ents], cfg)
        for doc in nlp.pipe(texts, batch_size=batch_size)
    ]


# --------------------------------------------------------------------------- #
# Keyword prompts
# --------------------------------------------------------------------------- #
def sample_distractors(own: list[dict], reference_norm: str, pool: list[str], n: int, rng: random.Random) -> list[str]:
    """Entities from OTHER clips that are not spoken in this clip."""
    own_norm = {e["norm"] for e in own}
    candidates = [
        p for p in pool
        if normalize_text(p) not in own_norm and normalize_text(p) not in reference_norm
    ]
    return rng.sample(candidates, min(n, len(candidates)))


def build_keywords(entities: list[str], distractors: list[str], cfg: NERConfig, rng: random.Random) -> str:
    """Comma-separated keyword string; spoken + distractor keywords are shuffled
    together so position carries no information."""
    words = list(entities) + list(distractors)
    rng.shuffle(words)
    return ", ".join(words[: cfg.max_keywords])


# --------------------------------------------------------------------------- #
# Entity-aware error analysis (all on normalised text)
# --------------------------------------------------------------------------- #
def find_phrase(words: list[str], phrase: list[str]) -> int:
    """Start index of `phrase` as a contiguous sub-list of `words`, else -1."""
    n = len(phrase)
    if n == 0:
        return -1
    for i in range(len(words) - n + 1):
        if words[i : i + n] == phrase:
            return i
    return -1


def entity_word_indices(ref_norm: str, entities: list[dict]) -> set[int]:
    """Indices of reference words that belong to an entity."""
    words = ref_norm.split()
    idx: set[int] = set()
    for ent in entities:
        phrase = ent["norm"].split()
        start = find_phrase(words, phrase)
        if start >= 0:
            idx.update(range(start, start + len(phrase)))
    return idx


def entity_hits(pred_norm: str, entities: list[dict]) -> tuple[int, int]:
    """(entities found verbatim in the prediction, number of entities)."""
    words = (pred_norm or "").split()
    hit = sum(find_phrase(words, e["norm"].split()) >= 0 for e in entities)
    return hit, len(entities)


_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion", "first", "second", "third", "fourth", "fifth",
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn",
    "hundert", "tausend", "million", "millionen", "milliarde", "milliarden",
}


def _has_number(words: list[str]) -> bool:
    return any(w in _NUMBER_WORDS or any(ch.isdigit() for ch in w) for w in words)


def classify_substitution(ref_words: list[str], hyp_words: list[str]) -> str:
    """Heuristic error type for one substitution chunk."""
    if _has_number(ref_words) or _has_number(hyp_words):
        return "number / format"
    if "".join(ref_words) == "".join(hyp_words):
        return "compound split / merge"
    ratio = difflib.SequenceMatcher(None, " ".join(ref_words), " ".join(hyp_words)).ratio()
    if ratio >= 0.75:
        return "near-miss spelling / inflection"
    return "different word(s)"


def error_chunks(ref_norm: str, pred_norm: str, entities: list[dict] | None = None) -> list[dict]:
    """Word-level error chunks (S/D/I) with a heuristic type and an entity flag."""
    import jiwer

    ref_words, hyp_words = ref_norm.split(), (pred_norm or "").split()
    if not ref_words:
        return []
    ent_idx = entity_word_indices(ref_norm, entities or [])
    out = jiwer.process_words(ref_norm, pred_norm or "")
    chunks = []
    for ch in out.alignments[0]:
        if ch.type == "equal":
            continue
        r = ref_words[ch.ref_start_idx : ch.ref_end_idx]
        h = hyp_words[ch.hyp_start_idx : ch.hyp_end_idx]
        kind = {"substitute": "substitution", "delete": "deletion", "insert": "insertion"}[ch.type]
        etype = classify_substitution(r, h) if kind == "substitution" else kind
        in_entity = any(i in ent_idx for i in range(ch.ref_start_idx, ch.ref_end_idx))
        chunks.append(
            {
                "kind": kind,
                "error_type": etype,
                "ref": " ".join(r),
                "hyp": " ".join(h),
                "n_ref_words": len(r),
                "n_hyp_words": len(h),
                "in_entity": in_entity,
            }
        )
    return chunks


def entity_error_share(ref_norm: str, pred_norm: str, entities: list[dict]) -> dict:
    """Word edits inside vs. outside entity spans (insertions count as outside)."""
    chunks = error_chunks(ref_norm, pred_norm, entities)
    ent_edits = sum(max(c["n_ref_words"], c["n_hyp_words"]) for c in chunks if c["in_entity"])
    other_edits = sum(max(c["n_ref_words"], c["n_hyp_words"]) for c in chunks if not c["in_entity"])
    ent_words = len(entity_word_indices(ref_norm, entities))
    return {
        "entity_word_edits": ent_edits,
        "other_word_edits": other_edits,
        "entity_ref_words": ent_words,
        "other_ref_words": len(ref_norm.split()) - ent_words,
    }


def count_error_types(chunks: list[dict]) -> Counter:
    return Counter(c["error_type"] for c in chunks)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def paired_bootstrap_ci(deltas, n_boot: int = 10_000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of per-clip differences (context - baseline) with a percentile CI."""
    d = np.asarray([x for x in deltas if np.isfinite(x)], dtype=float)
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
