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

- Data: 12,000 candidate clips from the `train` split and 100 dev clips (from
  200 candidates) from `validation`, 2-20 s each. Train and dev share no parliamentary session, and
  none of them comes from the `test` split.
- Clean labels: the base Granite model transcribes every candidate, and each
  reference is compared with Granite and with Whisper (`asr_transcript`). Clips
  with glued words, a reference much shorter or longer than the speech, no
  Granite output, or more than 40% CER (`MAX_CER`) against both transcripts
  while the two transcripts agree with each other are dropped without
  listening. The dropped clips are listed in `data/finetune/dropped_*.tsv`.
- Clips that do not match the audio (since v2, train and dev): clips whose
  reference has parentheses (speaker headers like "(Torfaen) (Lab)" and names
  like "(Mr Newmark)" are not spoken), clips whose reference differs by more
  than 30% CER from Granite (`MAX_CER_GRANITE`, numbers written as words first),
  and clips with an entity that neither Granite nor Whisper writes.
- Selection (as in the lecture): spaCy (`en_core_web_trf`, as in Steps 4-5)
  finds the entities. An entity error is an entity that Granite misses and
  Whisper writes, so the name is really spoken. The training data is every
  clip with an entity error (up to 2,000), plus 20% clips that are already
  recognized well.
- Why 12,000 candidates: in v1 (6,000 candidates) Whisper confirmed only 346 of
  the 1,867 entities Granite missed, so about 300 clips. 12,000 give about 600
  before the checks above. The notebook prints the real number and warns below
  300; then raise `N_CANDIDATES` and rerun (clips and Granite transcripts
  already done are reused).
- Pre-conditioning: the entities are added to the prompt as `Keywords: ...`.
  Every keyword prompt also contains 1-3 names that are not spoken, each spoken
  name is left out with probability 0.3, and 15% of the prompts have no
  keywords. The dev check reports WER, WER with numbers as words
  (`wer_numbers`), entity recall and the share of distractors copied into the
  transcript, without keywords, with the spoken names, and with the spoken names
  plus distractors.
- LoRA: r=8, alpha 16, dropout 0.05, on `q_proj`/`k_proj`/`v_proj`/`o_proj`.
  Learning rate 1e-4, 2 epochs, batch 4 x 4 gradient accumulation (effective 16),
  bf16.
- Output: the adapter, not merged into the base model, in
  `results/step6_lora_adapter/` (with `training_info.json`), also zipped to
  `results/step6_lora_adapter.zip`.
- Numbers: `normalize_text` does not verbalise numbers, so a reference "45%"
  (`45`) against Granite's "forty five" counted as two errors although the
  transcript is right (in the dev outputs: "37" vs "thirty seven", "2031" vs
  "twenty thirty one"). The EuroSpeech references write numbers as digits, so
  the finetuned model may also learn the digit format, and part of a WER gain
  could come from that instead of from the entities. Entity recall is not
  affected (the entity types contain no numbers).
  Fix (since v2): `normalize_text_numbers` in `src/ner_asr/normalize.py` writes
  numbers as words with `num2words` before normalising ("45%" -> "forty five per
  cent", "£4.76 million" -> "four point seven six million pounds", "21st" ->
  "twenty first", 4-digit years "2031" -> "twenty thirty one"). Notebook 03 uses
  it for the CER check against Granite and reports `wer_numbers` next to `wer`;
  `wer` stays as before, comparable with Steps 2-5. The training references are
  not changed. Still to do for Step 7: report `wer_numbers` on the test set and
  rescore Steps 2-5 from their saved predictions.
  Decimals are covered too ("2.4%" became `24` with `normalize_text`, now "two
  point four per cent"). Not fixed, same kind of problem: other conventions of
  the parliamentary record seen in the dev outputs, "right hon friend" (Granite:
  "right honourable friend") and "R&D" vs "research and development".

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
- Changes for v2: 12,000 candidates; drop train and dev clips whose reference
  has parentheses, differs by more than 30% CER from Granite, or has an entity
  that neither ASR system writes; an entity error must be confirmed by Whisper;
  `wer_numbers` and `distractors_copied` in the dev check; before/after examples
  of the same dev clips. The v1 dev set (100 clips) and the v2 dev set differ,
  so v1 and v2 are compared on the test set in Step 7.

### Second run (v2, 2026-12-21)

Numbers in `results/step6_runs/v2_summary.json` (the notebook also writes
`v2_log_history.csv` and `v2_dev_metrics.csv` on the GPU machine).

- Data: 12,000 candidates, 369 dropped by the reference check, 11,631 clean.
  The new checks drop 3,672 more (1,810 entity heard by neither ASR, 1,174 far
  from Granite, 688 parentheses), 7,959 remain. On them base Granite gets 5,535
  of 5,922 entities right (93.5%, against 67.2% in v1): most v1 "entity errors"
  were names that are not spoken. Training data: 358 confirmed entity-error
  clips + 90 well-recognized = 448 clips.
- Dev: 200 candidates, 2 dropped by the reference check, 71 by the new checks,
  first 100 of the remaining 127 used (70 entities).
- Training: 56 steps, 2 min. Logged loss 63.9 (step 1) -> 14.2 (step 50), eval
  loss 3.87 (epoch 1) and 2.96 (epoch 2). The step-1 loss uses the base weights
  (LoRA starts at zero), yet it is about 12x the v1 value (5.43), and the eval
  loss about 5x v1: not explained yet.
- Dev results (100 clips, 70 entities):

  | condition | WER before | WER after | wer_numbers before | wer_numbers after | entity recall before | entity recall after | distractors copied |
  |---|---|---|---|---|---|---|---|
  | no keywords | 18.9% | 24.6% | 17.4% | 23.6% | 91.4% | 85.7% | |
  | entity keywords | 18.6% | 27.1% | 17.0% | 26.2% | 95.7% | 91.4% | |
  | entity keywords + distractors | 18.8% | 38.4% | 17.0% | 38.7% | 94.3% | 91.4% | 0% -> 4.3% |

- Cleaning the dev set alone lowered the base WER from 24% (v1 dev) to 19%;
  number formatting accounts for about 1.5 points of it.
- The finetuned model got worse again, and in the distractor condition one dev
  clip degenerates into "and and and ..." until the token limit. Together with
  the very high step-1 loss this points to a problem in the training batches
  (inputs or labels), not only in the data selection.
- Cause: the base model's loss is 8-25 per token on single clips of both train
  and dev (no padding involved). `GraniteSpeechForConditionalGeneration`
  (transformers 5.23.0) computes the cross-entropy of `lm_head(hidden)` without
  dividing by `text_config.logits_scaling` (8.0), which the Granite language
  model does. Greedy decoding is not affected (same argmax), so the WER of the
  base model was right, but training mostly taught the LoRA to shrink the
  logits. The model also ignores `num_items_in_batch`, so with gradient
  accumulation every step used 4x the gradient. Fix (v3): the notebook computes
  the loss itself (`compute_loss_func=granite_loss`: logits / 8, normalized over
  the accumulated batch).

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
