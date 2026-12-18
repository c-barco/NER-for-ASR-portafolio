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

- Data: 2,000 training clips from the `train` split and 100 dev clips from
  `validation`, 2-20 s each. Train and dev share no parliamentary session, and
  none of them comes from the `test` split.
- Clean labels: Granite transcribes each candidate clip and its reference is
  compared with Granite and with Whisper (`asr_transcript`). Clips with glued
  words, a reference much shorter or longer than the speech, no Granite output,
  or more than 40% CER (`MAX_CER`) against both transcripts are dropped without
  listening. 25% spare candidates replace them. The dropped clips are listed in
  `data/finetune/dropped_*.tsv`.
- Pre-conditioning: spaCy entities (`en_core_web_trf`, as in Steps 4-5) are
  added to the prompt as `Keywords: ...`. Training mixes four prompt types:
  spoken entities, spoken entities plus distractors, distractors only, and no
  keywords.
- LoRA: r=8, alpha 16, dropout 0.05, on `q_proj`/`k_proj`/`v_proj`/`o_proj`.
  Learning rate 1e-4, 2 epochs, batch 4 x 4 gradient accumulation (effective 16),
  bf16.
- Output: the adapter, not merged into the base model, in
  `results/step6_lora_adapter/` (with `training_info.json`), also zipped to
  `results/step6_lora_adapter.zip`.

## Environment

The GPU notebooks run on the course JupyterHub with this server configuration:

| Setting | Value |
|---|---|
| GPU | 40 GB |
| Image type | Pytorch Notebooks |
| Image | Python 3.14 / Cuda 13.0 / PyTorch 2.12.0 |
| Shared memory | default (64m) |

The image already contains the pinned `torch` 2.15.0 and `transformers` 5.23.0
from [requirements.txt](requirements.txt), so the install cell does not replace
them. On a 10 GB GPU, use a batch size of 2 with 8 gradient accumulation steps
(the same effective batch of 16).

## Links

- [Step 5 report](reports/step5_report.pdf)
- [Step 5 results by clip](results/step3_5/comparison_en.tsv)
- [Dataset review and baseline results](reports/pilot_baseline_results.md)
- [Baseline notebook](notebooks/01_baseline_evaluation.ipynb)