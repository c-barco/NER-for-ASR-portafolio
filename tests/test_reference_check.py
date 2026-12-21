"""Reference flags, the reviewed dataset build, the entity filter and keyword-aware runs.

Texts are taken from real EuroSpeech `uk` test rows (reference, Whisper
alignment output, Granite output) so the flags are tested on the actual defects.
All audio here is a FIXTURE: the fake transcriber never reads it.
"""

from types import SimpleNamespace

import pytest

from ner_asr import entities as E
from ner_asr import review
from ner_asr.config import load_config
from ner_asr.pipeline import evaluation_records
from ner_asr.records import AudioRecord
from ner_asr.reference_check import char_error, find_glued_words, flag_reference
from ner_asr.runner import load_predictions, run_transcription
from ner_asr.selection import InsufficientAudioError, read_manifest, write_manifest

REF_GLUED = ("Members of Parliament and peers as members of the all-party group— it is the biggest "
             "all-party group out of, I think, over 700now—istestamenttothecommitmentof ourcolleagues "
             "to this issue. I also thank Ministers. I thank")
WHISPER = ("Members of Parliament and peers, as members of the All-Party Group, the biggest All-Party "
           "Group out of, I think, over 700 now, is a testament to the commitment of our colleagues "
           "here in this place to this issue. And I also want to thank government ministers. Jeremy Hunt.")
GRANITE = ("members of parliament and peers as members of the all party group the biggest all party group out "
           "of i think over seven hundred now is testament to the commitment of our colleagues here in this "
           "place to this issue and i also want to thank government ministers jeremy hunt")


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
def test_glued_words_are_found():
    assert find_glued_words(REF_GLUED, [WHISPER, GRANITE]) == ["700now", "istestamenttothecommitmentof", "ourcolleagues"]
    ref = "in Indian society. Sudanwasalsoraisedbythehon.MemberforWestHam."
    asr = "in Indian society. Sudan was also raised by the Honourable Member from West Ham."
    assert find_glued_words(ref, [asr]) == ["Sudanwasalsoraisedbythehon", "MemberforWestHam"]


def test_short_glued_words_require_consecutive_evidence():
    assert find_glued_words("together", ["to find a solution we should get better support for her"]) == []
    assert find_glued_words("together", ["to get", "her reply"]) == []
    assert find_glued_words("ourcolleagues", ["our colleagues agree"]) == ["ourcolleagues"]
    ref = "WelshGovernmentwearenotgivingmoneytoWales"
    assert find_glued_words(ref, ["Welsh government that's not giving money to Wales"]) == [ref]


def test_both_transcripts_supply_a_missing_passage_below_cer_threshold():
    ref = ("We will approve the final proposal in two weeks and provide a public report for everyone here "
           "today before this committee meets again to discuss the results of the inquiry.")
    extra = " We must protect our schools."
    assert char_error(ref, ref + extra) < 0.30
    assert flag_reference(ref, ref + extra, ref + extra).flags == ["reference_shorter_than_speech"]
    assert flag_reference(ref, ref + extra, ref).flags == []
    assert flag_reference(ref, ref + extra, None).flags == []


def test_real_long_words_are_not_glued():
    ref = "accountability and the recommendation were nevertheless underestimated"
    asr = "account ability and the recommend at ion were never the less under estimated"
    assert find_glued_words(ref, [asr, "accountability recommendation nevertheless underestimated"]) == []


def test_glue_and_numbers_do_not_count_as_disagreement():
    assert char_error("over 700now is", "over seven hundred now is") == 0.0
    fl = flag_reference(REF_GLUED, GRANITE, WHISPER)
    assert fl.flags == ["glued_words"]


def test_both_asr_disagree():
    ref = "The committee will publish its report on rail freight next month after consultation."
    asr = "We must now turn to the question of school funding in rural areas of the country."
    assert flag_reference(ref, asr, asr).flags == ["both_asr_disagree"]


def test_not_flagged_when_the_two_asr_outputs_disagree_too():
    ref = "The committee will publish its report on rail freight next month after consultation."
    whisper = "so whether we go below or up to them is mostly a guess on the floor"
    granite = "we must now turn to the question of school funding in rural areas of the country"
    fl = flag_reference(ref, granite, whisper)
    assert fl.cer_ref_vs_whisper > 0.3 and fl.cer_ref_vs_granite > 0.3 and fl.flags == []


def test_reference_shorter_than_speech():
    # Real case: 17 s of speech, 7-word reference, Whisper also stopped early.
    ref = "the terrible trade of illegally imported puppies."
    whisper = "this terrible trade of illegally imported puppies."
    granite = ("this terrible trade of illegally imported puppies mr president do you wish to wind up the "
               "debate i would like to thank you once again sir roger and i would like to particularly thank")
    assert flag_reference(ref, granite, whisper).flags == ["reference_shorter_than_speech"]


def test_small_edits_of_the_parliamentary_record_are_not_flagged():
    ref = "I also thank Ministers for their work on this issue."
    asr = "And I also want to thank the ministers for their work on this issue."
    assert flag_reference(ref, asr, asr).flags == []


def test_missing_granite_output_is_flagged():
    assert flag_reference("Some reference text.", None, "Some reference text.").flags == ["no_granite_output"]


# --------------------------------------------------------------------------- #
# Reviewed build
# --------------------------------------------------------------------------- #
GOOD = "I also thank Ministers for their work on this issue."
BAD = "The committee will publish its report on rail freight next month after consultation."
SPOKEN_INSTEAD = "We must now turn to the question of school funding in rural areas of the country."


class FakeGranite:
    """FIXTURE: echoes the Whisper text stored in the audio path's record."""

    def __init__(self, by_path):
        self.by_path = by_path
        self.calls = 0

    def transcribe_batch(self, paths, prompt=None):
        assert prompt is None
        self.calls += len(paths)
        return [SimpleNamespace(prediction=self.by_path[p], raw_output=self.by_path[p], n_generated_tokens=3,
                                hit_token_limit=False, runtime_s=0.0) for p in paths]


def make_cfg(tmp_path, rows=3, reserve=2, eval_rows=2):
    cfg = load_config("config/pilot_fixture.yaml")
    cfg.run_name = "fx_clean"
    cfg.output_dir = str(tmp_path / "out")
    cfg.manifest_dir = str(tmp_path / "manifests")
    cfg.clean_dataset.rows, cfg.clean_dataset.reserve, cfg.clean_dataset.eval_rows = rows, reserve, eval_rows
    cfg.clean_dataset.max_scan_items = 100
    return cfg


def make_records(n=8, bad=()):
    recs = []
    for i in range(n):
        sid = f"id{i:02d}"
        recs.append(AudioRecord(sid, f"/fx/{sid}.wav", BAD if sid in bad else GOOD, 5.0, None, "test", "fx",
                                alignment_asr_text=SPOKEN_INSTEAD if sid in bad else GOOD))
    return recs


def run_prepare(cfg, recs):
    granite = FakeGranite({r.audio_ref: r.alignment_asr_text for r in recs})
    rows = review.prepare_pool(cfg, records=recs, transcriber=granite)
    return rows, granite


def test_prepare_review_build_replaces_dropped_clips_from_the_reserve(tmp_path):
    cfg = make_cfg(tmp_path)
    plain, _ = run_prepare(make_cfg(tmp_path / "plain"), make_records())
    order = [r["sample_id"] for r in plain]
    bad = {order[0], order[2]}

    rows, _ = run_prepare(cfg, make_records(bad=bad))
    assert [r["sample_id"] for r in rows] == order  # pool order does not depend on the texts
    flagged = review.flagged(rows)
    assert [(r["sample_id"], r["review_no"], r["flags"]) for r in flagged] == [
        (order[0], 1, "both_asr_disagree"), (order[2], 2, "both_asr_disagree")]

    with pytest.raises(ValueError, match="no decision"):
        review.build_clean(cfg)
    review.apply_decisions(rows, drop="1", keep="2")
    review.write_review(rows, cfg.review_path)
    clean = review.build_clean(cfg)
    assert [r.sample_id for r in clean] == [order[1], order[2], order[3]]
    assert [r.sample_id for r in read_manifest(cfg.manifest_path)] == [order[1], order[2]]


def test_drop_all_uses_the_reserve_and_decisions_survive_a_rerun(tmp_path):
    cfg = make_cfg(tmp_path)
    plain, _ = run_prepare(make_cfg(tmp_path / "plain"), make_records())
    order = [r["sample_id"] for r in plain]
    bad = {order[0], order[2]}
    recs = make_records(bad=bad)
    rows, granite = run_prepare(cfg, recs)
    review.apply_decisions(rows, drop="all")
    review.write_review(rows, cfg.review_path)

    rows_again, granite_again = run_prepare(cfg, recs)  # rerun: pool and Granite output are reused
    assert granite_again.calls == 0
    assert {r["sample_id"]: r["decision"] for r in review.flagged(rows_again)} == {order[0]: "drop", order[2]: "drop"}
    clean = review.build_clean(cfg)
    assert [r.sample_id for r in clean] == [order[1], order[3], order[4]]


def test_not_enough_clean_clips_fails_loudly(tmp_path):
    cfg = make_cfg(tmp_path, rows=3, reserve=1)
    plain, _ = run_prepare(make_cfg(tmp_path / "plain", rows=3, reserve=1), make_records())
    bad = {r["sample_id"] for r in plain[:2]}
    rows, _ = run_prepare(cfg, make_records(bad=bad))
    with pytest.raises(InsufficientAudioError, match="Increase clean_dataset.reserve"):
        review.build_clean(cfg, undecided="drop")


def test_select_flagged_syntax():
    rows = [{"sample_id": f"s{i}", "review_no": i, "flags": "glued_words" if i % 2 else "both_asr_disagree",
             "decision": "keep" if i == 1 else ""} for i in range(1, 7)]
    assert [r["sample_id"] for r in review.select_flagged(rows, "2,4-5")] == ["s2", "s4", "s5"]
    assert [r["sample_id"] for r in review.select_flagged(rows, "all")] == ["s2", "s3", "s4", "s5", "s6"]
    assert [r["sample_id"] for r in review.select_flagged(rows, "glued_words")] == ["s1", "s3", "s5"]
    with pytest.raises(ValueError):
        review.select_flagged(rows, "99")
    with pytest.raises(ValueError, match="both keep and drop"):
        review.apply_decisions(rows, drop="1-3", keep="2")
    assert rows[0]["decision"] == "keep"


def test_old_auto_keep_is_not_a_listening_decision(tmp_path):
    cfg = make_cfg(tmp_path)
    record = make_records()[0]
    original = {record.sample_id: {"status": "ok", "prediction": GOOD}}
    initial = review.review_rows(cfg, [record], original, [])
    assert initial[0]["decision_source"] == "auto"
    record.reference_text = BAD
    pending = review.review_rows(cfg, [record], original, initial)
    assert pending[0]["flags"] and pending[0]["decision"] == ""
    review.apply_decisions(pending, keep="1")
    assert review.review_rows(cfg, [record], original, pending)[0]["decision"] == "keep"
    record.reference_text += " This changed."
    assert review.review_rows(cfg, [record], original, pending)[0]["decision"] == ""
    review.apply_decisions(pending, drop="1")
    record.reference_text = GOOD
    again = review.review_rows(cfg, [record], original, pending)
    assert again[0]["flags"] == "previous_drop" and again[0]["decision"] == ""


def test_resuming_without_model_or_inference_keeps_review(tmp_path):
    cfg = make_cfg(tmp_path)
    run_prepare(cfg, make_records(bad={"id00", "id01", "id02", "id03"}))
    before = cfg.review_path.read_bytes()
    assert review.prepare_pool(cfg, transcribe=False) == []
    assert cfg.review_path.read_bytes() == before
    review.prepare_pool(cfg)
    assert cfg.review_path.read_bytes() == before
    cfg.selection.seed += 1
    with pytest.raises(ValueError, match="settings"):
        review.prepare_pool(cfg)


def test_failed_inference_does_not_replace_review_or_select_failures(tmp_path):
    cfg = make_cfg(tmp_path)
    run_prepare(cfg, make_records())
    before = cfg.review_path.read_bytes()
    cfg.model.revision = "changed"
    with pytest.raises(RuntimeError, match="incomplete Granite"):
        review.prepare_pool(cfg, transcriber=FakeGranite({}))
    assert cfg.review_path.read_bytes() == before
    with pytest.raises(ValueError, match="stale baseline"):
        review.build_clean(cfg)
    assert not cfg.manifest_path.exists()
    _, model = run_prepare(cfg, make_records())
    assert model.calls == 5
    assert len(review.build_clean(cfg)) == cfg.clean_dataset.rows


@pytest.mark.parametrize("defect", ["duplicate", "typo", "stale"])
def test_build_rejects_bad_review_table(defect, tmp_path):
    cfg = make_cfg(tmp_path)
    rows, _ = run_prepare(cfg, make_records())
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "typo":
        rows[0]["decision"] = "dorp"
    else:
        rows[0]["human_text"] = BAD
    review.write_review(rows, cfg.review_path)
    with pytest.raises(ValueError, match="Duplicate|Invalid decision|Stale review"):
        review.build_clean(cfg)
    assert not cfg.manifest_path.exists()


def test_changed_review_blocks_use_of_old_manifests(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    cfg.dataset.name = "fx"
    cfg.reviewed_manifest = True
    rows, _ = run_prepare(cfg, make_records(bad={f"id{i:02d}" for i in range(8)}))
    answers = iter(["a", "cancel", "d", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review.interactive_review(cfg, play_audio=False)
    rows = review.read_review(cfg.review_path)
    assert rows[0]["decision_source"] == "interactive"
    assert [r["decision"] for r in rows] == ["drop", "", "", "", ""]
    review.apply_decisions(rows, keep="all")
    review.write_review(rows, cfg.review_path)
    review.build_clean(cfg)
    assert evaluation_records(cfg)[0].sample_id == rows[1]["sample_id"]
    review.apply_decisions(rows, keep="1")
    review.write_review(rows, cfg.review_path)
    with pytest.raises(ValueError, match="Rerun build"):
        evaluation_records(cfg)
    review.build_clean(cfg)
    assert evaluation_records(cfg)[0].sample_id == rows[0]["sample_id"]


def test_manifest_keeps_alignment_fields(tmp_path):
    rec = AudioRecord("a", "/a.wav", "text", 3.0, None, "test", alignment_asr_text="text", alignment_cer=0.12)
    write_manifest([rec], tmp_path / "m.csv")
    back = read_manifest(tmp_path / "m.csv")[0]
    assert back.alignment_asr_text == "text" and back.alignment_cer == pytest.approx(0.12)


def test_clean_dataset_config_is_validated(tmp_path):
    cfg = load_config("config/eurospeech_en.yaml")
    assert (cfg.clean_dataset.rows, cfg.clean_dataset.reserve, cfg.clean_dataset.eval_rows) == (1000, 200, 250)
    import yaml

    data = yaml.safe_load(open("config/eurospeech_en.yaml", encoding="utf-8"))
    data["clean_dataset"]["eval_rows"] = 2000
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_rows"):
        load_config(tmp_path / "c.yaml")


# --------------------------------------------------------------------------- #
# Entities and keyword-aware context runs
# --------------------------------------------------------------------------- #
def test_filter_entities_applies_config_to_old_cache_schema():
    cfg = E.NERConfig(language="en")
    cached = [{"text": "the Welsh Government", "type": "ORG"}, {"text": "2013", "type": "DATE"},
              {"text": "400", "type": "CARDINAL"}, {"text": "Welsh", "type": "NORP"},
              {"text": "Welsh Government", "type": "ORG"}, {"text": "UK", "type": "GPE"}]
    out = E.filter_entities(cached, cfg)
    # "UK" is shorter than min_chars; the duplicate "Welsh Government" is removed
    assert [(e["text"], e["label"]) for e in out] == [("Welsh Government", "ORG")]


def test_row_extra_is_saved_with_each_prediction(tmp_path):
    rec = AudioRecord("a", "/a.wav", "t", 1.0)
    fn = lambda paths: [SimpleNamespace(prediction="x", raw_output="x", n_generated_tokens=1,
                                        hit_token_limit=False, runtime_s=0.0)]
    out = tmp_path / "p.jsonl"
    run_transcription([rec], fn, out, run_info={}, progress=False, row_extra=lambda r: {"keywords": "Wales"})
    assert load_predictions(out)["a"]["keywords"] == "Wales"
