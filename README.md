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

- [Step 5 report](reports/step5_report.pdf)
- [Step 5 results by clip](results/step3_5/comparison_en.tsv)
- [Dataset review and baseline results](reports/pilot_baseline_results.md)
- [Baseline notebook](notebooks/01_baseline_evaluation.ipynb)