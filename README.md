# NER for ASR

We selected EuroSpeech for this project. Step 5 compares Granite 4 Speech
with and without named-entity keywords on the same 250 English test clips.

EuroSpeech references are the edited parliamentary record, and some do not
match their audio. [scripts/build_clean_dataset.py](scripts/build_clean_dataset.py)
rebuilds the dataset from the test split: it transcribes a fixed pool of
1,000 + 200 reserve clips per language with Granite, flags clips whose reference
disagrees with both Whisper (EuroSpeech's `asr_transcript`) and Granite or
contains glued words, records a listening decision for each flagged clip
(`results/review/`), and keeps the first 1,000 clips that were not dropped. The
first 250 of them are the evaluation set of Steps 2-5. Fine-tuning data must
come from the `train` and `validation` splits, never from these clips.

## Step 6: LoRA finetuning

[notebooks/03_finetune_granite_lora.ipynb](notebooks/03_finetune_granite_lora.ipynb)
finetunes `ibm-granite/granite-4.0-1b-speech` (the model of Steps 2-5) with a
LoRA adapter on the English EuroSpeech data (`uk`):

- Data: 6,000 candidate clips from the `train` split and 100 dev clips from
  `validation`, 2-20 s each. Train and dev share no parliamentary session, and
  none of them comes from the `test` split.
- Clean labels: the base Granite model transcribes every candidate, and each
  reference is compared with Granite and with Whisper (`asr_transcript`). Clips
  with glued words, a reference much shorter or longer than the speech, no
  Granite output, or more than 40% CER (`MAX_CER`) against both transcripts
  while the two transcripts agree with each other are dropped without
  listening. The dropped clips are listed in `data/finetune/dropped_*.tsv`.
- Selection (as in the lecture): spaCy (`en_core_web_trf`, as in Steps 4-5)
  finds the entities, and the training data is every clean clip where base
  Granite gets at least one entity wrong (up to 2,000), plus 20% clips that are
  already recognized well.
- Why 6,000 candidates: about 64% of the test clips contain an entity (160 of
  250), and Granite gets most names right, so only about 15-25% of the
  candidates are expected to have an entity error. 2,500 candidates would give
  about 250-600 training clips, 6,000 give about 600-1,500. The notebook prints
  the real number and warns below 500; then raise `N_CANDIDATES` and rerun
  (clips and Granite transcripts already done are reused).
- Pre-conditioning: the entities are added to the prompt as `Keywords: ...`.
  Every keyword prompt also contains 1-3 names that are not spoken, each spoken
  name is left out with probability 0.3, and 15% of the prompts have no
  keywords. The dev check reports WER and entity recall without keywords, with
  the spoken names, and with the spoken names plus distractors.
- LoRA: r=8, alpha 16, dropout 0.05, on `q_proj`/`k_proj`/`v_proj`/`o_proj`.
  Learning rate 1e-4, 2 epochs, batch 4 x 4 gradient accumulation (effective 16),
  bf16.
- Output: the adapter, not merged into the base model, in
  `results/step6_lora_adapter/` (with `training_info.json`), also zipped to
  `results/step6_lora_adapter.zip`.
- To check later (Step 7): numbers. `normalize_text` does not verbalise numbers,
  so a reference "45%" (`45`) against Granite's "forty five" counts as two
  errors although the transcript is right. The EuroSpeech references write
  numbers as digits, so the finetuned model may learn the digit format, and part
  of the WER gain after training can come from that format instead of from the
  entities. Entity recall is not affected (the entity types contain no numbers).
  For Step 7: count the dev/test clips with digits in the reference, add a
  second WER with numbers converted to words on both sides (e.g. `num2words`),
  report both WERs, and rescore Steps 2-5 from their saved predictions.
  The same holds for other conventions of the parliamentary record seen in the
  dev outputs: "right hon friend" (Granite: "right honourable friend"), "R&D"
  vs "research and development", and decimals ("2.4%" becomes `24` after
  normalisation). Granite itself is inconsistent (sometimes "2027", sometimes
  "twenty thirty one").

### First run (v1, 2026-12-19)

Numbers for plots are in `results/step6_runs/`: `v1_log_history.csv` (loss per
step), `v1_dev_metrics.csv` (dev table) and `v1_summary.json` (data counts,
LoRA, diagnostics).

- Data: 6,000 candidates (416 glued-word clips replaced at download), 175
  dropped by the reference check (151 reference shorter than speech, 13 glued
  words, 9 both ASR disagree, 5 no Granite output), 5,825 clean. 3,183 contain
  entities; base Granite gets 3,830 of 5,697 entities right (67.2%). Training
  data: 1,420 entity-error clips + 355 well-recognized = 1,775 clips from 18
  sessions.
- Training: 222 steps, 6.8 min. Eval loss 0.706 (epoch 1) and 0.669 (epoch 2).
  The logged train loss (5.43 -> 3.39) is probably summed over the 4
  gradient-accumulation steps.
- Dev results (100 clips, 121 entities):

  | condition | WER before | WER after | entity recall before | entity recall after |
  |---|---|---|---|---|
  | no keywords | 24.2% | 24.6% | 66.9% (81) | 54.5% (66) |
  | entity keywords | 24.0% | 26.9% | 68.6% (83) | 68.6% (83) |
  | entity keywords + distractors | 24.0% | 30.8% | 70.2% (85) | 63.6% (77) |

- The finetuned model got worse. Diagnosis: of the 1,867 entities that Granite
  misses in the training data, Whisper also misses 1,521 (81%). Most of them are
  not spoken in the clip: speaker headers of the parliamentary record
  ("Nick Thomas-Symonds (Torfaen) (Lab)"), the end of a header cut by the clip
  ("Newmark)"), or text outside the audio. Some are real hard names that both
  ASR systems miss ("Chelmsford"). The selection by entity errors therefore
  picked mostly misaligned references, and the model learned to write names it
  does not hear: it copies 8 of 301 distractors after training (0 before) and
  starts transcripts with the speaker name from the keywords ("philip davies
  it has been known..."). It also learned the style of the record ("right hon
  friend", "it is" instead of "it's").

## Environment

The GPU notebooks run on the course JupyterHub with this server configuration:

| Setting | Value |
|---|---|
| GPU | 40 GB |
| Image type | Pytorch Notebooks |
| Image | Python 3.14 / Cuda 13.0 / PyTorch 2.12.0 |
| Shared memory | default (64m) |

The image ships PyTorch 2.12, while [requirements.txt](requirements.txt) pins
`torch` 2.15.0, so the install cell upgrades torch. It must also reinstall
`torchvision` and `torchaudio` for that version
(`pip install -U "torch==2.15.0" torchvision torchaudio`); otherwise the image's
old torchvision breaks `from transformers import AutoProcessor` with
`operator torchvision::nms does not exist`. Restart the kernel after the install
cell. On a 10 GB GPU, use a batch size of 2 with 8 gradient accumulation steps
(the same effective batch of 16).

## Links

- [Step 5 report](reports/step5_report.pdf)
- [Step 5 results by clip](results/step3_5/comparison_en.tsv)
- [Dataset review and baseline results](reports/pilot_baseline_results.md)
- [Baseline notebook](notebooks/01_baseline_evaluation.ipynb)