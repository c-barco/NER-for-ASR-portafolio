"""Reviewed dataset build: pool -> Granite -> flags -> listening -> clean manifest.

Used by ``scripts/build_clean_dataset.py``. The steps for one language config:

1. ``prepare_pool``: take ``rows + reserve`` clips in the seeded selection order
   (one official split only), cache their audio, transcribe them with Granite
   (baseline prompt, resumable) and write the review table: every pool clip with
   its flags (see ``reference_check.py``) and a ``decision`` column.
2. ``apply_decisions`` / ``interactive_review``: a person listens to the flagged
   clips and marks each one ``drop`` or ``keep``. Unflagged clips are ``keep``.
3. ``build_clean``: the clean dataset is the first ``rows`` pool clips, in pool
   order, that were not dropped; the reserve fills the gaps left by dropped
   clips. Its first ``eval_rows`` clips become the run manifest used by the
   baseline and Steps 3-5.

The review table records how each decision was made. A rerun reuses a
listening decision only while the same evidence is available.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .config import RunConfig, resolve
from .records import AudioRecord
from .reference_check import FLAGS, flag_reference
from .runner import load_predictions, prediction_matches, run_transcription
from .selection import InsufficientAudioError, cache_audio, read_manifest, select_by_duration, write_manifest

REVIEW_COLUMNS = [
    "review_no",
    "pool_rank",
    "sample_id",
    "flags",
    "decision",
    "decision_source",
    "duration_seconds",
    "cer_ref_vs_whisper",
    "cer_ref_vs_granite",
    "cer_whisper_vs_granite",
    "dataset_cer",
    "glued_words",
    "audio_path",
    "human_text",
    "whisper_text",
    "granite_text",
]
DECISIONS = ("keep", "drop")
EVIDENCE = ("flags", "glued_words", "human_text", "whisper_text", "granite_text", "audio_path")


# --------------------------------------------------------------------------- #
# 1. Pool and flags
# --------------------------------------------------------------------------- #
def _validate_pool(cfg: RunConfig, pool: list[AudioRecord]) -> None:
    if cfg.dataset.split != "test" or any(r.source_split != "test" for r in pool):
        raise ValueError("Reference review uses only the test split.")
    if len({r.sample_id for r in pool}) != len(pool):
        raise ValueError("Duplicate sample IDs in the pool manifest.")
    if cfg.dataset.adapter == "hf_eurospeech":
        if any((r.dataset, r.dataset_revision) != (cfg.dataset.name, cfg.dataset.revision) for r in pool):
            raise ValueError("Pool dataset or revision changed. Use a separate run name.")
        missing = [r.audio_ref for r in pool if not Path(r.audio_ref).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} cached recordings. First missing file: {missing[0]}")


def _pool_settings(cfg: RunConfig) -> dict:
    return {
        "seed": cfg.selection.seed,
        "min_duration_s": cfg.selection.min_duration_s,
        "max_duration_s": cfg.selection.max_duration_s,
        "dataset_options": cfg.dataset.options,
    }


def _read_pool(cfg: RunConfig) -> list[AudioRecord]:
    pool = read_manifest(cfg.pool_manifest_path)
    _validate_pool(cfg, pool)
    report = cfg.pool_manifest_path.with_suffix(".selection.json")
    if report.is_file():
        settings = json.loads(report.read_text(encoding="utf-8")).get("pool_settings")
        if settings is not None and settings != _pool_settings(cfg):
            raise ValueError("Pool selection settings changed. Use a separate run name.")
    return pool


def select_pool(cfg: RunConfig, records) -> list[AudioRecord]:
    """``rows + reserve`` clips in the seeded order, extending an existing pool.

    An existing pool manifest is kept as it is (its order defines the dataset);
    if the configured pool is now larger, new clips are appended after it.
    """
    cd = cfg.clean_dataset
    wanted = cd.rows + cd.reserve
    old = _read_pool(cfg) if cfg.pool_manifest_path.exists() else []
    if len(old) >= wanted:
        return old
    sel = cfg.selection
    ordered, report = select_by_duration(
        records,
        target_seconds=None,
        seed=sel.seed,
        min_duration_s=sel.min_duration_s,
        max_duration_s=sel.max_duration_s,
        max_scan_items=cd.max_scan_items,
        allow_insufficient=True,
    )
    old_ids = {r.sample_id for r in old}
    new = [r for r in ordered if r.sample_id not in old_ids][: wanted - len(old)]
    pool = old + new
    if len(pool) < wanted:
        raise InsufficientAudioError(
            f"Only {len(pool)} eligible clips in the first {cd.max_scan_items} stream items; "
            f"rows + reserve = {wanted}. Increase clean_dataset.max_scan_items."
        )
    cache_audio(new, resolve(cfg.audio_cache_dir))
    _validate_pool(cfg, pool)
    report.selected = len(pool)
    report.selected_seconds = sum(r.duration_seconds for r in pool)
    write_manifest(pool, cfg.pool_manifest_path)
    cfg.pool_manifest_path.with_suffix(".selection.json").write_text(
        json.dumps({**report.to_dict(), "pool_settings": _pool_settings(cfg)}, indent=2), encoding="utf-8"
    )
    return pool


def read_review(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"sample_id", "review_no", "decision", *EVIDENCE}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Incomplete review table. Check the original TSV before continuing.")
        rows = list(reader)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs in the review table.")
    for r in rows:
        if r.get("decision") not in ("", *DECISIONS):
            raise ValueError(f"Invalid decision for {r['sample_id']}. Use keep, drop or leave pending.")
    return rows


def write_review(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in REVIEW_COLUMNS})
    tmp.replace(path)


def _review_hash(path: Path) -> str:
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def review_rows(cfg: RunConfig, pool: list[AudioRecord], predictions: dict[str, dict], previous: list[dict]) -> list[dict]:
    """One row per pool clip; decisions of flagged clips are carried over from ``previous``."""
    cd = cfg.clean_dataset
    old = {r["sample_id"]: r for r in previous}
    rows, review_no = [], 0
    for rank, rec in enumerate(pool, start=1):
        pred = predictions.get(rec.sample_id) or {}
        granite = pred.get("prediction") if pred.get("status") == "ok" else None
        fl = flag_reference(
            rec.reference_text,
            granite,
            rec.alignment_asr_text,
            max_cer=cd.max_cer,
            length_ratio=cd.length_ratio,
            min_length_gap_chars=cd.min_length_gap_chars,
        )
        prior = old.get(rec.sample_id, {})
        if not fl.flags and (prior.get("decision") == "drop" or prior.get("flags") == "previous_drop"):
            fl.flags.append("previous_drop")
        row = {
            "pool_rank": rank,
            "sample_id": rec.sample_id,
            "flags": ",".join(fl.flags),
            "duration_seconds": f"{rec.duration_seconds:.2f}" if rec.duration_seconds else "",
            "cer_ref_vs_whisper": _fmt(fl.cer_ref_vs_whisper),
            "cer_ref_vs_granite": _fmt(fl.cer_ref_vs_granite),
            "cer_whisper_vs_granite": _fmt(fl.cer_whisper_vs_granite),
            "dataset_cer": _fmt(rec.alignment_cer),
            "glued_words": " | ".join(fl.glued_words),
            "audio_path": rec.audio_ref,
            "human_text": rec.reference_text,
            "whisper_text": rec.alignment_asr_text or "",
            "granite_text": granite or "",
        }
        decision, source = "keep", "auto"
        if fl.flags:
            review_no += 1
            decision, source = "", ""
            if (
                prior.get("decision") in DECISIONS
                and prior.get("decision_source") != "auto"
                and all(prior.get(k) == row[k] for k in EVIDENCE)
            ):
                decision = prior["decision"]
                source = prior.get("decision_source") or "imported"
        row.update(review_no=review_no if fl.flags else "", decision=decision, decision_source=source)
        rows.append(row)
    return rows


def _pending(pool, predictions, info):
    return [r for r in pool if not prediction_matches(predictions.get(r.sample_id), info)]


def prepare_pool(cfg: RunConfig, *, records=None, transcriber=None, transcribe: bool = True) -> list[dict]:
    from .adapters import iter_records
    from .pipeline import run_info

    if cfg.dataset.split != "test" or cfg.context_mode != "none":
        raise ValueError("Review requires the test split and a baseline without keywords.")
    if records is None:
        records = iter_records(cfg.dataset, cfg.selection)
    pool = select_pool(cfg, records)
    print(f"Pool: {len(pool)} clips ({cfg.clean_dataset.rows} + {cfg.clean_dataset.reserve} reserve) -> {cfg.pool_manifest_path}")
    if not transcribe:
        return []
    info = run_info(cfg)
    predictions = load_predictions(cfg.predictions_path)
    if _pending(pool, predictions, info):
        if transcriber is None:
            from .transcribe import Granite4ASRTranscriber

            transcriber = Granite4ASRTranscriber(cfg.model)
        # Same prompt as the baseline (no keywords), so these predictions are the baseline.
        stats = run_transcription(
            pool,
            lambda paths: transcriber.transcribe_batch(paths, prompt=None),
            cfg.predictions_path,
            run_info=info,
            batch_size=cfg.model.batch_size,
        )
        print("Granite:", stats)
        predictions = load_predictions(cfg.predictions_path)
        pending = _pending(pool, predictions, info)
        if pending:
            raise RuntimeError(
                f"{len(pending)} incomplete Granite predictions. Check {cfg.predictions_path} and rerun prepare. "
                "The previous review table was left unchanged."
            )
    rows = review_rows(cfg, pool, predictions, read_review(cfg.review_path))
    write_review(rows, cfg.review_path)
    print_summary(rows)
    print(f"Review table: {cfg.review_path}")
    return rows


# --------------------------------------------------------------------------- #
# 2. Decisions
# --------------------------------------------------------------------------- #
def flagged(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["flags"]]


def select_flagged(rows: list[dict], spec: str) -> list[dict]:
    """Flagged rows matching ``spec``: "all", review numbers ("3,7,10-12") or flag names ("glued_words")."""
    items = flagged(rows)
    chosen: dict[str, dict] = {}
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if token == "all":
            matches = [r for r in items if not r["decision"]]
        elif token in FLAGS:
            matches = [r for r in items if token in r["flags"].split(",")]
        elif re.fullmatch(r"\d+(-\d+)?", token):
            lo, _, hi = token.partition("-")
            numbers = set(range(int(lo), int(hi or lo) + 1))
            matches = [r for r in items if int(r["review_no"]) in numbers]
            missing = numbers - {int(r["review_no"]) for r in matches}
            if missing:
                raise ValueError(f"No flagged clip has review number(s) {sorted(missing)}")
        else:
            raise ValueError(f"Unknown selection {token!r}: use 'all', review numbers like 3,7,10-12, or a flag {FLAGS}")
        chosen.update({r["sample_id"]: r for r in matches})
    return list(chosen.values())


def apply_decisions(rows: list[dict], *, drop: str | None = None, keep: str | None = None) -> int:
    """Set decisions in place. "all" applies only to flagged clips without a decision yet."""
    drops = select_flagged(rows, drop) if drop else []
    keeps = select_flagged(rows, keep) if keep else []
    if {r["sample_id"] for r in drops} & {r["sample_id"] for r in keeps}:
        raise ValueError("The same clip cannot be marked both keep and drop.")
    changed = 0
    for selected, decision in ((drops, "drop"), (keeps, "keep")):
        for r in selected:
            if r["decision"] != decision:
                r.update(decision=decision, decision_source="cli")
                changed += 1
    return changed


def describe_clip(r: dict, total: int) -> str:
    lines = [
        f"[{r['review_no']}/{total}] {r['sample_id']}  (pool #{r['pool_rank']}, {r['duration_seconds']} s)  "
        f"flags: {r['flags']}  decision: {r['decision'] or 'PENDING'}",
        f"  audio  : {r['audio_path']}",
        f"  HUMAN  : {r['human_text']}",
        f"  WHISPER: {r['whisper_text']}",
        f"  GRANITE: {r['granite_text']}",
        f"  CER ref~whisper {r['cer_ref_vs_whisper'] or '-'} | ref~granite {r['cer_ref_vs_granite'] or '-'}"
        f" | whisper~granite {r['cer_whisper_vs_granite'] or '-'}"
        + (f" | glued: {r['glued_words']}" if r["glued_words"] else ""),
    ]
    return "\n".join(lines)


def print_summary(rows: list[dict]) -> None:
    items = flagged(rows)
    by_flag = Counter(f for r in items for f in r["flags"].split(","))
    by_decision = Counter(r["decision"] or "pending" for r in items)
    print(f"{len(items)} of {len(rows)} pool clips flagged: {dict(by_flag)}; decisions: {dict(by_decision)}")


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except ImportError:
        return False


def interactive_review(cfg: RunConfig, *, only_pending: bool = True, play_audio: bool | None = None) -> None:
    """Show flagged clips one by one and ask for a decision; saves after every answer.

    In Jupyter an audio player is shown above each prompt. In a terminal the audio
    path is printed (open it from the JupyterLab file browser to listen).
    Answers: d = drop, k = keep, s = skip, a = drop all remaining, q = quit.
    """
    rows = read_review(cfg.review_path)
    if not rows:
        raise FileNotFoundError(f"{cfg.review_path} not found. Run the prepare step first.")
    play = _in_notebook() if play_audio is None else play_audio
    items = [r for r in flagged(rows) if not (only_pending and r["decision"])]
    total = len(flagged(rows))
    for i, r in enumerate(items):
        print("=" * 100)
        print(describe_clip(r, total))
        if play:
            from IPython.display import Audio, display

            from .audio import load_audio

            display(Audio(load_audio(r["audio_path"]), rate=16_000))
        while True:
            answer = input("[d]rop  [k]eep  [s]kip  [a] drop all remaining  [q]uit > ").strip().lower()
            if answer == "a" and input("Drop all remaining pending clips? Type DROP to confirm: ").strip() != "DROP":
                continue
            if answer in {"d", "k", "s", "a", "q"}:
                break
        if answer == "q":
            break
        if answer == "a":
            for rest in items[i:]:
                if not rest["decision"]:
                    rest.update(decision="drop", decision_source="bulk")
            write_review(rows, cfg.review_path)
            break
        if answer in {"d", "k"}:
            r.update(decision="drop" if answer == "d" else "keep", decision_source="interactive")
            write_review(rows, cfg.review_path)
    print_summary(rows)


# --------------------------------------------------------------------------- #
# 3. Clean dataset
# --------------------------------------------------------------------------- #
def build_clean(cfg: RunConfig, *, undecided: str | None = None) -> list[AudioRecord]:
    """Write the clean manifest (``rows`` clips) and the evaluation manifest (first ``eval_rows``)."""
    from .pipeline import run_info

    cd = cfg.clean_dataset
    rows = read_review(cfg.review_path)
    if not rows:
        raise FileNotFoundError(f"{cfg.review_path} not found. Run the prepare step first.")
    pool = _read_pool(cfg)
    if len(pool) < cd.rows + cd.reserve or {r["sample_id"] for r in rows} != {r.sample_id for r in pool}:
        raise ValueError("Review table and configured pool differ. Rerun prepare.")
    predictions = load_predictions(cfg.predictions_path)
    if _pending(pool, predictions, run_info(cfg)):
        raise ValueError("Missing or stale baseline predictions. Rerun prepare.")
    current = review_rows(cfg, pool, predictions, rows)
    saved = {r["sample_id"]: r for r in rows}
    for r in current:
        old = saved[r["sample_id"]]
        if any(old[k] != r[k] for k in (*EVIDENCE, "decision")):
            raise ValueError(f"Stale review for {r['sample_id']}. Rerun prepare and review the pending clips.")
    rows = current
    pending = [r for r in flagged(rows) if not r["decision"]]
    if pending:
        if undecided not in DECISIONS:
            raise ValueError(
                f"{len(pending)} flagged clips have no decision yet (e.g. review numbers "
                f"{[int(r['review_no']) for r in pending[:10]]}). Review them, or pass undecided='drop'/'keep'."
            )
        for r in pending:
            r.update(decision=undecided, decision_source="bulk")

    decision = {r["sample_id"]: r["decision"] for r in rows}
    kept = [rec for rec in pool if decision[rec.sample_id] == "keep"]
    if len(kept) < cd.rows:
        raise InsufficientAudioError(
            f"Only {len(kept)} pool clips are kept but {cd.rows} are needed. Increase clean_dataset.reserve "
            "and run the prepare step again (existing decisions are kept), then review the new flagged clips."
        )
    clean = kept[: cd.rows]
    write_review(rows, cfg.review_path)
    write_manifest(clean, cfg.clean_manifest_path)
    write_manifest(clean[: cd.eval_rows], cfg.manifest_path)

    dropped = [r for r in rows if r["decision"] == "drop"]
    clean_ids = {c.sample_id for c in clean}
    last_rank = max(r["pool_rank"] for r in rows if r["sample_id"] in clean_ids)
    summary = {
        "run_name": cfg.run_name,
        "pool": len(pool),
        "rows": cd.rows,
        "reserve": cd.reserve,
        "flagged": len(flagged(rows)),
        "flags": dict(Counter(f for r in flagged(rows) for f in r["flags"].split(","))),
        "decision_sources": dict(Counter(r["decision_source"] for r in rows)),
        "review_sha256": _review_hash(cfg.review_path),
        "dropped": len(dropped),
        "dropped_by_flag": dict(Counter(f for r in dropped for f in r["flags"].split(","))),
        "kept_after_review": sum(1 for r in flagged(rows) if r["decision"] == "keep"),
        "reserve_clips_used": max(0, last_rank - cd.rows),
        "eval_rows": cd.eval_rows,
        "clean_manifest": str(cfg.clean_manifest_path),
        "eval_manifest": str(cfg.manifest_path),
    }
    path = cfg.review_path.with_name(f"{cfg.run_name}_build_summary.json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return clean


def verify_review(cfg: RunConfig) -> None:
    summary = cfg.review_path.with_name(f"{cfg.run_name}_build_summary.json")
    if not summary.exists() and not cfg.review_path.exists():
        return
    if not summary.is_file() or not cfg.review_path.is_file():
        raise ValueError("The review or build summary is missing. Complete the reviewed build.")
    saved = json.loads(summary.read_text(encoding="utf-8"))
    if saved.get("review_sha256") != _review_hash(cfg.review_path):
        raise ValueError("Review decisions changed or the review is unverified. Rerun build before evaluation.")
