"""Build the EuroSpeech dataset again, dropping clips whose reference is wrong.

For each language config (config/eurospeech_en.yaml, config/eurospeech_de.yaml):

  1. prepare   Take a fixed pool of rows + reserve clips (1000 + 200) from the
               test split in the seeded order, cache the audio, transcribe every
               clip with Granite (baseline prompt, resumable) and flag clips whose
               reference looks wrong: glued words, or the reference disagrees with
               both Whisper (EuroSpeech's asr_transcript) and Granite.
  2. review    List the flagged clips, then decide which ones to drop:
                 --list                 print every flagged clip
                 --drop all             drop every flagged clip still undecided
                 --drop 3,7,10-12       drop by review number
                 --drop glued_words     drop every clip with that flag
                 --keep 5,9             keep (reference is fine after listening)
                 --interactive          listen in Jupyter or open the WAV separately in a terminal
               To listen with an audio player, review in a notebook instead:
                 from ner_asr.config import load_config
                 from ner_asr.review import interactive_review
                 interactive_review(load_config("config/eurospeech_en.yaml"))
  3. build     Clean dataset = the first 1000 pool clips that were not dropped
               (the reserve replaces dropped clips). Its first 250 clips become
               the evaluation manifest used by notebooks 01 and 02; their Granite
               baseline predictions already exist from step 1.
  4. export    One bilingual Step 2 parquet from both clean manifests.

Example (repository root):
  python scripts/build_clean_dataset.py prepare --config config/eurospeech_en.yaml
  python scripts/build_clean_dataset.py review  --config config/eurospeech_en.yaml --list
  python scripts/build_clean_dataset.py review  --config config/eurospeech_en.yaml --drop 1-4,9 --keep 5-8
  python scripts/build_clean_dataset.py build   --config config/eurospeech_en.yaml
  (same for config/eurospeech_de.yaml)
  python scripts/build_clean_dataset.py export  --config config/eurospeech_en.yaml --config-de config/eurospeech_de.yaml

The review TSV records decisions and their source. Changed evidence reopens
flagged clips. An interrupted or failed transcription can resume with prepare.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ner_asr import review  # noqa: E402
from ner_asr.config import load_config, resolve  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "review", "build", "export"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--config-de", help="German config for the export step")
    ap.add_argument("--no-transcribe", action="store_true", help="prepare: cache audio without rewriting the review")
    ap.add_argument("--list", action="store_true", help="review: print the flagged clips")
    ap.add_argument("--drop", help="review: 'all', review numbers like 3,7,10-12, or a flag name")
    ap.add_argument("--keep", help="review: same syntax as --drop")
    ap.add_argument("--interactive", action="store_true", help="review: decide clip by clip")
    ap.add_argument("--undecided", choices=["drop", "keep"], help="build: decision for flagged clips not reviewed")
    ap.add_argument("--overwrite", action="store_true", help="export: replace an existing parquet")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.step == "prepare":
        review.prepare_pool(cfg, transcribe=not args.no_transcribe)

    elif args.step == "review":
        rows = review.read_review(cfg.review_path)
        if not rows:
            ap.error(f"{cfg.review_path} not found; run the prepare step first.")
        if args.drop or args.keep:
            changed = review.apply_decisions(rows, drop=args.drop, keep=args.keep)
            review.write_review(rows, cfg.review_path)
            print(f"{changed} decisions recorded in {cfg.review_path}")
        if args.list:
            items = review.flagged(rows)
            for r in items:
                print("=" * 100)
                print(review.describe_clip(r, len(items)))
        if args.interactive:
            review.interactive_review(cfg)
        else:
            review.print_summary(rows)

    elif args.step == "build":
        review.build_clean(cfg, undecided=args.undecided)

    elif args.step == "export":
        if not args.config_de:
            ap.error("export needs --config (English) and --config-de (German)")
        from ner_asr.adapters import eurospeech_ref
        from ner_asr.deliverable import export_step2_from_clean_manifests
        from ner_asr.selection import read_manifest

        cfgs = {"en": cfg, "de": load_config(args.config_de)}
        records, refs = {}, {}
        for language, c in cfgs.items():
            if c.dataset.language != language:
                ap.error(f"{language} config has dataset.language={c.dataset.language!r}")
            review.verify_review(c)
            records[language] = read_manifest(c.clean_manifest_path)
            if c.dataset.adapter == "hf_eurospeech":
                refs.update({r.sample_id: eurospeech_ref(c.dataset, r.sample_id) for r in records[language]})
            else:
                refs.update({r.sample_id: r.audio_ref for r in records[language]})
        if cfgs["en"].selection.seed != cfgs["de"].selection.seed:
            ap.error("English and German configs must use the same selection seed.")
        export_step2_from_clean_manifests(
            records,
            output_path=resolve("data/deliverable") / "step2_eurospeech_en_de_clean.parquet",
            seed=cfg.selection.seed,
            rows_per_language=cfg.clean_dataset.rows,
            source_refs=refs,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
