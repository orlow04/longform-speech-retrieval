"""Build every long-audio dataset and variant named in a config.

    uv run python scripts/build_longaudio.py --config configs/longaudio.yaml

Sources first (Spoken-SQuAD, CORAAL-QA, SPIRAL), then variants derived from them
(shuffled, smoothed, spliced, asr_aligned), in config order. An existing build
is skipped, except that reference answers missing from an older Spoken-SQuAD or
SPIRAL build are added in place (its audio and caches are kept); delete a
build's directory to rebuild it. Each build leaves ``build.json`` with its
config, counts and git state.

``asr_aligned`` runs Whisper over its source build (cached as the source's
``asr_<model>.jsonl``, which the ASR arms of ``run_longaudio.py`` reuse), so it
wants the GPU.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from run_longaudio import load_config

from lsr.store import current_manifest
from lsr.tasks import variants
from lsr.tasks.coraal_qa import build_coraal_qa
from lsr.tasks.spiral import build_spiral, spiral_answers
from lsr.tasks.spoken_squad import build_spoken_squad, squad_answers


def asr_aligned(src: Path, out: Path, spec: dict) -> dict:
    import shutil

    from lsr.backends.asr import WhisperASR, asr_cache_path, read_asr_cache, transcribe_build
    from lsr.tasks.longform import read_jsonl

    recordings = {r["recording_id"]: r for r in read_jsonl(src / "recordings.jsonl")}
    cache = asr_cache_path(src, spec["asr"])
    chunks = read_asr_cache(cache)
    if set(recordings) - set(chunks):
        import torch

        asr = WhisperASR(spec["asr"], device="cuda" if torch.cuda.is_available() else "cpu",
                         batch_size=spec.get("asr_batch_size", 8))
        chunks = transcribe_build(asr, src, recordings)
    counts = variants.asr_aligned(src, out, chunks, min_f1=spec.get("min_f1", 0.6))
    shutil.copyfile(cache, asr_cache_path(out, spec["asr"]))
    return counts


def add_references(spec: dict, out: Path) -> int:
    """Answers (and SPIRAL's choices) for a build made before they were recorded."""
    from lsr.tasks.longform import annotate_questions

    if spec["build"] == "spoken_squad" and spec.get("text_json"):
        answers = squad_answers(Path(spec["text_json"]))
        return annotate_questions(out, {q: {"answers": a} for q, a in answers.items()})
    if spec["build"] == "spiral":
        return annotate_questions(out, spiral_answers(Path(spec["jsonl"])))
    return 0


def build_one(name: str, spec: dict, dirs: dict[str, Path]) -> dict:
    out = Path(spec["dir"])
    kind = spec["build"]
    if kind == "spoken_squad":
        return build_spoken_squad(Path(spec["json"]), Path(spec["wav_dir"]), out,
                                  spec.get("articles"),
                                  Path(spec["text_json"]) if spec.get("text_json") else None)
    if kind == "coraal_qa":
        return build_coraal_qa(Path(spec["qa_dir"]), Path(spec["coraal_dir"]), out)
    if kind == "spiral":
        return build_spiral(Path(spec["jsonl"]), Path(spec["wav_dir"]), out,
                            session_s=spec.get("session_s", 3600.0), seed=spec.get("seed", 0),
                            limit=spec.get("limit"))
    if kind == "shuffled":
        return variants.shuffled(dirs[spec["from"]], out, seed=spec.get("seed", 0))
    if kind == "smoothed":
        return variants.smoothed(dirs[spec["from"]], out)
    if kind == "asr_aligned":
        return asr_aligned(dirs[spec["from"]], out, spec)
    if kind == "spliced":
        return variants.spliced(dirs[spec["from"]], dirs[spec["host"]], out,
                                pieces_per_host=spec.get("pieces_per_host", 5),
                                seed=spec.get("seed", 0))
    raise ValueError(f"{name}: unknown build kind {kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    cfg = load_config(parser.parse_args().config)
    dirs = {name: Path(spec["dir"]) for name, spec in cfg["builds"].items()}
    for name, spec in cfg["builds"].items():
        out = dirs[name]
        if spec["build"] == "alias":
            continue
        if (out / "recordings.jsonl").exists():
            added = add_references(spec, out)
            print(f"[{name}] exists, skipped"
                  + (f"; reference answers added to {added} questions" if added else ""))
            continue
        missing = [d for d in (spec.get("from"), spec.get("host")) if d and
                   not (dirs[d] / "recordings.jsonl").exists()]
        if missing:
            print(f"[{name}] skipped: needs {missing} built first")
            continue
        counts = build_one(name, spec, dirs)
        manifest = current_manifest(run_id=f"build-{name}", task=name, retriever="none",
                                    config_hash="", seed=spec.get("seed", 0),
                                    n_queries=counts.get("questions", 0),
                                    n_documents=counts.get("recordings", counts.get("articles", 0)))
        (out / "build.json").write_text(json.dumps(
            {"spec": spec, "counts": counts, "provenance": asdict(manifest)}, indent=2))
        print(f"[{name}] {counts}")


if __name__ == "__main__":
    main()
