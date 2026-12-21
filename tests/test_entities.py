"""Entity helpers: pure-Python checks plus one spaCy check (skipped if no model)."""
import random
import sys
from types import SimpleNamespace

import pytest

from ner_asr import entities as E
from ner_asr.records import AudioRecord
from ner_asr.entities import (
    NERConfig, build_keywords, classify_substitution, entity_error_share, entity_hits,
    entity_word_indices, error_chunks, extract_entities, find_phrase, paired_bootstrap_ci,
    sample_distractors,
)

ENTS = [{"text": "Alice Smith", "norm": "alice smith", "label": "PERSON"},
        {"text": "Strasbourg", "norm": "strasbourg", "label": "GPE"}]


def test_phrase_and_entity_indices():
    assert find_phrase("a b c d".split(), ["b", "c"]) == 1 and find_phrase(["a"], ["z"]) == -1
    assert entity_word_indices("alice smith spoke in strasbourg", ENTS) == {0, 1, 4}


def test_entity_hits_and_error_share():
    ref = "alice smith spoke in strasbourg"
    assert entity_hits("alice smith spoke in strasbourg", ENTS) == (2, 2)
    assert entity_hits("alice smyth spoke in strasburg", ENTS) == (0, 2)
    share = entity_error_share(ref, "alice smyth spoke in strasburg", ENTS)
    assert share["entity_word_edits"] == 2 and share["other_word_edits"] == 0
    assert share["entity_ref_words"] == 3 and share["other_ref_words"] == 2


def test_error_types():
    assert classify_substitution(["120"], ["one", "hundred", "and", "twenty"]) == "number / format"
    assert classify_substitution(["anti", "poverty"], ["antipoverty"]) == "compound split / merge"
    assert classify_substitution(["commission"], ["commissions"]) == "near-miss spelling / inflection"
    assert classify_substitution(["cat"], ["dog"]) == "different word(s)"
    kinds = [c["kind"] for c in error_chunks("the cat sat", "the dog sat down")]
    assert kinds == ["substitution", "insertion"]


def test_distractors_exclude_spoken_entities_and_are_seeded():
    pool = ["Alice Smith", "Brussels", "Paris", "Strasbourg", "Nokia"]
    a = sample_distractors(ENTS, "alice smith spoke in strasbourg", pool, 2, random.Random(1))
    b = sample_distractors(ENTS, "alice smith spoke in strasbourg", pool, 2, random.Random(1))
    assert a == b and set(a) <= {"Brussels", "Paris", "Nokia"}
    cfg = NERConfig()
    s = build_keywords(["Alice Smith"], a, cfg, random.Random(0))
    assert "Alice Smith" in s and s.count(",") == len(a)


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = paired_bootstrap_ci([-0.1, -0.2, 0.0, -0.05, 0.1], n_boot=2000)
    assert lo <= mean <= hi


def test_entity_cache_matches_text_model_versions_and_filter(monkeypatch, tmp_path):
    cfg = NERConfig()
    versions = {"spacy": "3.8.18", "en_core_web_trf": "3.8.0", "en_core_web_sm": "3.8.0"}
    monkeypatch.setattr(E, "version", versions.__getitem__)
    doc = SimpleNamespace(ents=[SimpleNamespace(text="York", label_="GPE"),
                                SimpleNamespace(text="Monday", label_="DATE")])
    nlp = SimpleNamespace(pipe=lambda texts, batch_size: [doc for _ in texts])
    monkeypatch.setattr(E, "load_nlp", lambda cfg: nlp)
    records = [AudioRecord("a", "clip.wav", "York on Monday")]
    entities, info = E.entities_for_records(records, cfg, tmp_path)
    assert entities["a"] == [{"text": "York", "norm": "york", "label": "GPE"}]
    assert E.entities_for_records(records, cfg, tmp_path, run_ner=False) == (entities, info)

    def rejects_cache():
        with pytest.raises(RuntimeError, match="No matching"):
            E.entities_for_records(records, cfg, tmp_path, run_ner=False)

    cfg.models["en"] = "en_core_web_sm"
    rejects_cache()
    cfg.models["en"] = "en_core_web_trf"
    versions[cfg.model_name] = "3.8.1"
    rejects_cache()
    versions[cfg.model_name] = "3.8.0"
    cfg.min_chars = 5
    rejects_cache()
    cfg.min_chars = 3
    records[0].reference_text = "York on Tuesday"
    rejects_cache()
    records[0].reference_text = "York on Monday"
    assert E.entities_for_records(records, cfg, tmp_path, run_ner=False) == (entities, info)
    (tmp_path / "entities_en.jsonl").write_text("{}", encoding="utf-8")
    rejects_cache()


def test_spacy_extraction_filters_labels():
    spacy = pytest.importorskip("spacy")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("en_core_web_sm not installed")
    cfg = NERConfig()
    out = extract_entities(nlp, ["Mr. Kurz spoke for the European Commission in Strasbourg on Monday."], cfg)[0]
    labels = {e["label"] for e in out}
    assert labels <= set(cfg.keep_labels) and any(e["norm"] == "strasbourg" for e in out)


def test_pipeline_must_support_language_and_configured_labels(monkeypatch):
    cfg = NERConfig()
    ner = SimpleNamespace(labels=cfg.keep_labels)
    nlp = SimpleNamespace(lang="en", pipe_names=["ner"], get_pipe=lambda name: ner)
    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=lambda model: nlp))
    assert E.load_nlp(cfg) is nlp
    nlp.lang = "de"
    with pytest.raises(ValueError, match="provide NER"):
        E.load_nlp(cfg)
    nlp.lang, nlp.pipe_names = "en", []
    with pytest.raises(ValueError, match="provide NER"):
        E.load_nlp(cfg)
    nlp.pipe_names, ner.labels = ["ner"], ["DATE"]
    with pytest.raises(ValueError, match="configured labels"):
        E.load_nlp(cfg)
