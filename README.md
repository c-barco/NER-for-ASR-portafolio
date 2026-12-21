# NER for ASR

We evaluated Granite 4 Speech on 250 English EuroSpeech test clips without
keywords, with reference entities and with additional distractors.

EuroSpeech references are the edited parliamentary record, and some do not
match their audio. [scripts/build_clean_dataset.py](scripts/build_clean_dataset.py)
rebuilds the dataset from the test split: it transcribes a fixed pool of
1,000 + 200 reserve clips per language with Granite, flags clips whose reference
disagrees with both Whisper (EuroSpeech's `asr_transcript`) and Granite or
contains glued words, records a listening decision for each flagged clip
(`results/review/`), and keeps the first 1,000 accepted clips. The first 250 are intended to form the reviewed evaluation
sample for Steps 2-5; the rebuilt test evaluation is pending. Fine-tuning data must
come from the `train` and `validation` splits, never from these clips.

## Original pilot

In the distractor condition, WER fell on 39 clips, rose on 23 and stayed
unchanged on 188. The report's figure of 36 improvements applies to the
entity-only condition. The archived entity file contains 238 of 567 mentions
outside the five configured labels. The extractor used for that file cannot
be verified from its metadata.

New comparisons are saved under `results/step3_5/<run_name>/`.

## Step 6: LoRA finetuning

[notebooks/03_finetune_granite_lora.ipynb](notebooks/03_finetune_granite_lora.ipynb)
finetunes `ibm-granite/granite-4.0-1b-speech` (the model of Steps 2-5) with a
LoRA adapter on the English EuroSpeech data (`uk`):

- Data: An initial 12,000 candidate clips from the `train` split, additional candidates
  prefiltered by entities confirmed by Whisper, and 100 dev clips (from 200 candidates) from `validation`, 2-20 s each. Train and dev share no parliamentary session, and
  none of them comes from the `test` split.
- Clean labels: the base Granite model transcribes eligible candidates, and each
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
  Whisper writes, providing evidence that the name is spoken. The extended run selects 800 clips with confirmed entity errors and 200
  well-recognized clips.
- Why 12,000 candidates: in v1 (6,000 candidates) Whisper confirmed only 346 of
  the 1,867 entities Granite missed, so about 300 clips. The initial 12,000 yielded only 351 confirmed error clips in the extended run.
  A second train-only stream supplied the remaining 449; the final dataset
  contains 1,000 distinct training clips.
- Pre-conditioning: the entities are added to the prompt as `Keywords: ...`.
  Every keyword prompt also contains 1-3 names that are not spoken, each spoken
  name is left out with probability 0.3, and 15% of the prompts have no
  keywords. The dev check reports WER, WER with numbers as words
  (`wer_numbers`), entity recall and the share of distractors copied into the
  transcript, without keywords, with the spoken names, and with the spoken names
  plus distractors.
- LoRA: r=8, alpha 16, dropout 0.05, on `q_proj`/`k_proj`/`v_proj`/`o_proj`.
  Learning rate 1e-4, 2 epochs, batch 1 x 16 gradient accumulation (effective 16),
  bf16.
- Output: the adapter, not merged into the base model, in
  `results/step6_lora_adapter_<run>/` (with `training_info.json`), also zipped to
  `results/step6_lora_adapter_<run>.zip`.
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

### Extended run (v2_extended, 2026-12-21)

The initial pool produced 351 confirmed entity-error clips after filtering.
The additional stream (seed 43) extracted named entities and checked their
presence in the Whisper transcript before processing each eligible audio
with Granite. Of 6,072 additional reviewed candidates, 449 were confirmed
entity-error clips. The final set contained 800 error clips and 200
well-recognized clips, with 100 validation clips from distinct sessions.

We trained for two epochs (126 steps, 682 s) with an effective batch size of
16 on an A100 10 GB MIG instance. The adapter was saved, reloaded and tested.
The validation results deteriorated in all three conditions.

| Condition | WER before | WER after | Entity recall before | Entity recall after |
|---|---:|---:|---:|---:|
| No keywords | 18.81% | 43.33% | 91.30% | 78.26% |
| Entity keywords | 18.48% | 42.23% | 95.65% | 81.16% |
| Entity keywords + distractors | 18.75% | 34.55% | 95.65% | 84.06% |

[Executed v2 notebook](notebooks/03_finetune_granite_lora_v2_extended.ipynb) · [Run metadata](results/step6_runs/v2_extended_summary.json) · [Dev metrics](results/step6_runs/v2_extended_dev_metrics.csv)

The v3 notebook uses the same selected manifests, prompts and hyperparameters
when available. It implements the corrected loss described above, starting
from the original base model. The dev comparisons use the same 100 recordings.

### Corrected run (v3_extended, 2026-12-21)

The corrected loss was trained from the original base model on the identical
1,000 training and 100 validation clips, using the same keyword mixtures.
The initial probe gave a built-in loss of 20.10 and a scaled loss of 2.62.
Training completed in 126 steps (690 s); validation loss decreased from 0.625
to 0.564 over the two epochs. The adapter was saved, reloaded and tested.

| Condition | WER before | WER after | Entity recall before | Entity recall after |
|---|---:|---:|---:|---:|
| No keywords | 18.81% | 14.66% | 91.30% | 89.86% |
| Entity keywords | 18.48% | 14.66% | 95.65% | 95.65% |
| Entity keywords + distractors | 18.75% | 14.64% | 95.65% | 97.10% |

WER decreased in all three validation conditions. With entities and
distractors, entity recall increased and none of the 301 distractors were
copied. Without keywords, entity recall decreased slightly. These are
validation results; test-set comparisons and second-dataset degradation
remain for Steps 7 and 8.

[Executed training notebook](notebooks/03_finetune_granite_lora.ipynb) · [Run metadata](results/step6_runs/v3_extended_summary.json) · [Dev metrics](results/step6_runs/v3_extended_dev_metrics.csv)

## Environment

The extended Step 6 run used the university JupyterHub with an NVIDIA A100
10 GB MIG GPU, Python 3.12, PyTorch 2.7.1+cu126, torchaudio 2.7.1+cu126,
Transformers 5.23.0, PEFT 0.22.0, datasets 5.2.0 and spaCy 3.8.18 with
`en_core_web_trf` 3.8.0. TorchAudio must match the installed PyTorch wheel.
The other dependencies are listed in [requirements.txt](requirements.txt);
the GPU environment supplies the matching PyTorch and TorchAudio versions.

## Links

- [Step 5 report](reports/Step_5_report.pdf)
- [Step 5 results by clip](results/step3_5/comparison_en.tsv)
- [Dataset review and baseline results](reports/pilot_baseline_results.md)
- [Baseline notebook](notebooks/01_baseline_evaluation.ipynb)
- [Entity and context evaluation](notebooks/02_ner_and_context_evaluation.ipynb)
