"""Is each embedder wired right? Transcript -> recording retrieval on LibriSpeech dev-clean.

    uv run --extra embed python scripts/check_embedders.py --config configs/stage2_4090.yaml
        [--n 1000] [--only sense,lco]

Every embedder in the config's ``embedders`` is scored as configured: each of
``n`` dev-clean utterances' transcript (lower-cased) retrieves its own
recording among the ``n`` (chance 1/n). A wired embedder is far above chance;
one near chance is a bug, not a result, and the script says so.

LibriSpeech dev-clean belongs to no test set here, so it is where choices about
an embedder may be made. Ovis-Omni-Embedding's input format is unpublished: an
embedder configured with ``format: auto`` is scored under every format in
``lsr.backends.embedders.OVIS_FORMATS``, and the best (MRR, then the margin
between gold and best-negative cosine) is written to
``runs/<stamp>_embedder_check.json``. ``run_longaudio.py`` resolves ``auto``
from the newest such file. The instruction used here is a transcription one,
not the question one: the check picks the structure (instruction or not,
where, an end token or not), not the wording.

The audio is downloaded once (337 MB, md5 checked against OpenSLR's list) to
``${LSR_DATA}/librispeech``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
from run_longaudio import load_config

from lsr import obs
from lsr.eval import compute_metrics, ranks_from_scores

REPO = Path(__file__).resolve().parents[1]
URL = "https://www.openslr.org/resources/12/"
CHECK_INSTRUCTION = "Retrieve the speech recording of the given text."


def ensure_dev_clean(root: Path) -> Path:
    target = root / "LibriSpeech" / "dev-clean"
    if target.exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    md5s = urllib.request.urlopen(URL + "md5sum.txt", timeout=60).read().decode()
    expected = next(line.split()[0] for line in md5s.splitlines()
                    if line.strip().endswith("dev-clean.tar.gz"))
    archive = root / "dev-clean.tar.gz"
    print(f"downloading {URL}dev-clean.tar.gz -> {archive}")
    urllib.request.urlretrieve(URL + "dev-clean.tar.gz", archive)
    got = hashlib.md5(archive.read_bytes()).hexdigest()
    if got != expected:
        raise SystemExit(f"{archive}: md5 {got}, expected {expected}")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    archive.unlink()
    return target


def sample_utterances(dev_clean: Path, n: int, seed: int) -> list[tuple[Path, str]]:
    rows = []
    for trans in sorted(dev_clean.glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, _, text = line.partition(" ")
            rows.append((trans.parent / f"{uid}.flac", text.lower()))
    pick = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(pick)]


def score(q: np.ndarray, a: np.ndarray) -> dict:
    ids = [str(i) for i in range(len(q))]
    s = q @ a.T
    ranks = ranks_from_scores(s, {i: {i} for i in ids}, ids, ids)
    m = compute_metrics(ranks, ks=(1, 5, 10))
    off = s.copy()
    np.fill_diagonal(off, -np.inf)
    m.update(gold_cos=float(np.mean(np.diag(s))), best_negative_cos=float(np.mean(off.max(1))))
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--only", help="comma-separated embedder names")
    args = parser.parse_args()
    cfg = load_config(args.config)

    import soundfile as sf

    from lsr.backends.embedders import (
        OVIS_FORMATS,
        QwenOmniEmbedder,
        default_device,
        load_embedder,
        resolve_format,
    )

    trace = obs.start("check_embedders")
    root = Path(cfg.get("librispeech_dir", "data/datasets/librispeech"))
    utts = sample_utterances(ensure_dev_clean(root), args.n, cfg["seed"])
    texts = [t for _, t in utts]
    waves = []
    for path, _ in utts:
        x, rate = sf.read(path, dtype="float32")
        if rate != 16_000:
            raise SystemExit(f"{path}: {rate} Hz, expected 16 kHz")
        waves.append(x)
    trace.datum("LibriSpeech dev-clean", utterances=len(utts),
                minutes=round(sum(map(len, waves)) / 16_000 / 60, 1),
                chance_hits1=round(1 / len(utts), 4))

    names = args.only.split(",") if args.only else list(cfg.get("embedders", {}))
    device, results, best = default_device(), [], {}
    for name in names:
        spec = dict(cfg["embedders"][name])
        auto = spec.get("format") == "auto"
        formats = list(OVIS_FORMATS) if auto else [spec.get("format", "as configured")]
        if auto:
            spec["format"] = formats[0]
        t0 = time.perf_counter()
        emb = load_embedder(name, spec, device)
        audio_cache: dict[str, np.ndarray] = {}
        for fmt_name in formats:
            label, key = name, "-"
            if isinstance(emb, QwenOmniEmbedder):
                if auto:  # the candidate format, with a transcription instruction
                    fmt = resolve_format({**spec, "format": fmt_name})
                    if fmt.query_instruction:
                        fmt = replace(fmt, query_instruction=CHECK_INSTRUCTION)
                    emb.fmt = fmt
                    label = f"{name}[{fmt_name}]"
                key = emb.audio_prompt()
            if key not in audio_cache:
                audio_cache[key] = emb.embed_audio(waves)
                trace.step("embed", label, f"{len(waves)} utterances (audio)", audio_cache[key])
            q = emb.embed_text(texts)
            trace.step("embed", label, f"{len(texts)} transcripts (text)", q)
            m = score(q, audio_cache[key])
            m.update(embedder=name, format=fmt_name, label=label)
            results.append(m)
            print(f"  {label:28s} Hits@1 {m['Hits@1']:.3f}  Hits@5 {m['Hits@5']:.3f}  "
                  f"MRR {m['MRR']:.3f}  gold cos {m['gold_cos']:.3f}  "
                  f"best neg {m['best_negative_cos']:.3f}", flush=True)
            if m["Hits@1"] < 10 / len(utts):
                print(f"  WARNING: {label} is within 10x of chance: check its wiring")
        if auto:
            mine = [r for r in results if r["embedder"] == name]
            # MRR first; dev-clean is easy, so ties go to the wider gold-vs-negative margin
            best[name] = max(mine, key=lambda r: (round(r["MRR"], 3),
                                                  r["gold_cos"] - r["best_negative_cos"]))["format"]
            print(f"  -> {name}: format {best[name]!r} (best MRR, then margin, on dev-clean)")
        print(f"  ({time.perf_counter() - t0:.0f}s)")
        del emb
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    out = REPO / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_embedder_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"n": len(utts), "seed": cfg["seed"], "results": results,
                               "best_format": best}, indent=2))
    trace.write(out.parent, stem=out.stem + "_pipeline")
    print(f"\n{out}")


if __name__ == "__main__":
    main()
