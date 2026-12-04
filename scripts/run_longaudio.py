"""Retrieval from long spoken context, native vs. concatenated.

    uv run python scripts/run_longaudio.py --config configs/longaudio.yaml

For every build x window configuration x haystack length x arm, a text
question is ranked against the windows of long recordings and scored with the
metric core:

    random       chance, averaged over 20 seeded permutations
    cue_only     acoustic boundary strength only; the question is never read
    bm25_clean   BM25 on the gold transcript of each window          (no GPU)
    dense_clean  sentence encoder on the gold transcript             (GPU helps)
    bm25_asr     BM25 on Whisper's transcript of each window         (GPU)
    dense_asr    sentence encoder on Whisper's transcript            (GPU)
    <embedder>   a speech-text embedder on the window's audio, one vector per
                 window; any key of the config's ``embedders`` (SENSE, LCO,
                 Ovis, CLASP: lsr.backends.embedders)
    <embedder>_text_clean, <embedder>_text_asr
                 the same embedder's *text* side on the window's gold or
                 Whisper transcript, with the same question vectors: the
                 modality control (audio vs. transcript, model held fixed)

Builds marked ``score: false`` are skipped (sources kept only to derive another
build). A build with ``filler: other`` is the assembled control of a native
build in the same directory: each question's haystack keeps a short gold block
of its own recording and fills the rest with blocks from other speakers'
recordings (``lsr.longaudio.haystack.build_cross_haystacks``), so the window
embeddings are shared with the native build. Pools: within-recording always;
the archive only where the task says it is well-posed, and only on whole
recordings. ``haystacks`` (seconds; null = the
whole recording) restricts each question to a crop of its own recording of that
length holding the gold span (``lsr.longaudio.haystack``). Native and
concatenated builds are compared at equal length, and a question whose
recording is too short for a length is left out there and counted. Builds whose
questions carry an ``origin`` (spliced) are also scored per origin. Per build,
it reports the diagnostics that bear on the question "is this benchmark
measuring long-audio retrieval or concatenation artifacts": gold-edge acoustic
cues, gold-span length and position, and the lexical overlap between questions
and their gold text.

Embedder vectors are computed once per build and window configuration, before
scoring, one model in memory at a time. They are cached under
``<build>/cache/emb_<arm>_<spec hash>_<windows>/<recording>.npy`` (questions:
``qemb_<arm>_<spec hash>.npz``), so an interrupted run resumes.

Every run goes to ``runs/<run_id>/`` with ``per_query.json`` (rank, top-k
windows and crop of every question: what ``scripts/run_rag.py`` reads); the
summary table to ``runs/<stamp>_longaudio_summary.{json,tsv}``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import yaml

from lsr import obs
from lsr.audio import read_wav
from lsr.eval import bootstrap_ci, compute_metrics, ranks_from_scores
from lsr.longaudio import FixedWindowSegmenter
from lsr.longaudio.diagnostics import boundary_cues, window_cue_strength
from lsr.longaudio.haystack import (
    build_cross_haystacks,
    build_haystacks,
    rank_in_haystacks,
    speaker_of,
)
from lsr.retrievers.base import score_dense
from lsr.retrievers.bm25 import bm25_scores, tokenize
from lsr.store import current_manifest, write_embeddings, write_run
from lsr.tasks import check_task
from lsr.tasks.longform import LongAudioTask, read_jsonl

REPO = Path(__file__).resolve().parents[1]
GPU_ARMS = {"dense_clean", "bm25_asr", "dense_asr"}
TOP_K = 5


def load_config(path: Path) -> dict:
    env = {"LSR_DATA": "data/datasets", **os.environ}

    def expand(v):
        if isinstance(v, str):
            return string.Template(v).substitute(env)
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        if isinstance(v, list):
            return [expand(x) for x in v]
        return v

    return expand(yaml.safe_load(path.read_text()))


def metrics_for(ranks: np.ndarray, seed: int) -> dict:
    m = compute_metrics(ranks, ks=(1, 3, 5))
    m["Hits@1_ci95"] = bootstrap_ci(ranks, "Hits@1", seed=seed)
    m["MRR_ci95"] = bootstrap_ci(ranks, "MRR", seed=seed)
    return m


def score_all(task, scores, qids, dids, hay, seed) -> tuple[dict, dict]:
    """Metrics per pool (within the haystack; archive on whole recordings), per-origin
    splits, and the per-query record of the haystack pool."""
    qrels = task.qrels()
    kept, ranks, topk = rank_in_haystacks(scores, qids, dids, qrels, hay, k=TOP_K)
    out = {"within": metrics_for(ranks, seed)}
    if hay.length is None and task.archive_valid:
        out["archive"] = metrics_for(ranks_from_scores(scores, qrels, qids, dids), seed)
    origins = {task.question_rows[q].get("origin") for q in kept}
    if origins != {None}:
        for o in sorted(x for x in origins if x):
            idx = [i for i, q in enumerate(kept) if task.question_rows[q].get("origin") == o]
            out[f"within_{o}"] = metrics_for(ranks[idx], seed)
    per_query = {"query_ids": kept, "rank": ranks.tolist(), "topk": topk,
                 "crop": [list(hay.crop[q]) for q in kept], "haystack": hay.label,
                 "filler": hay.filler}
    if hay.pieces:
        per_query["pieces"] = [[list(p) for p in hay.pieces[q]] for q in kept]
    return out, per_query


def make_haystacks(task, bcfg: dict, dids: list[str], lengths: list, seed: int, hop: float):
    """Native crops, or with ``filler: other`` the assembled control (other speakers' blocks)."""
    if bcfg.get("filler", "own") == "own":
        return [build_haystacks(task, dids, L, seed, hop) for L in lengths]
    if bcfg["filler"] != "other":
        raise SystemExit(f"filler must be 'own' or 'other', not {bcfg['filler']!r}")
    same = speaker_of if bcfg.get("filler_exclude", "speaker") == "speaker" else (lambda r: r)
    out = []
    for length in lengths:
        cross = build_cross_haystacks(task, dids, length, seed, hop,
                                      block_windows=bcfg.get("block_windows", 5),
                                      same_source=same)
        lost = len(build_haystacks(task, dids, length, seed, hop).cols) - len(cross.cols)
        if lost:  # not enough other-speaker audio to fill: the pairing with native breaks
            print(f"WARNING: {lost} questions have a native {cross.label} haystack but no "
                  "assembled one (too little audio from other speakers to fill it)")
        out.append(cross)
    return out


def diagnostics(task: LongAudioTask, max_recordings: int) -> dict:
    """Gold-edge acoustic cues, gold length/position, question-gold lexical overlap."""
    rows = list(task.question_rows.values())
    lengths = [q["gold_end_s"] - q["gold_start_s"] for q in rows]
    rel_pos = [q["gold_start_s"] / task.recordings[q["recording_id"]]["duration_s"] for q in rows]
    durations = [r["duration_s"] for r in task.recordings.values()]
    out = {
        "recordings": len(durations), "questions": len(rows),
        "recording_min_median": float(np.median(durations) / 60),
        "gold_s_median": float(np.median(lengths)),
        "gold_rel_position_mean": float(np.mean(rel_pos)),
        "ambiguous_questions": task.n_ambiguous_questions,
    }
    if task.has_transcripts():
        overlap = []
        for q in rows:
            gold = set(tokenize(task.transcript_in_span(q["recording_id"], q["gold_start_s"],
                                                        q["gold_end_s"])))
            qt = set(tokenize(q["text"]))
            if qt:
                overlap.append(len(qt & gold) / len(qt))
        out["question_gold_token_overlap"] = float(np.mean(overlap))
    cues = []
    for rid in list(task.recordings)[:max_recordings]:
        edges = sorted({t for q in rows if q["recording_id"] == rid
                        for t in (q["gold_start_s"], q["gold_end_s"])})
        if edges:
            x, rate = read_wav(task.build_dir / task.recordings[rid]["audio"])
            cues.append(boundary_cues(x, rate, edges))
    if cues:
        w = np.array([c["n_edges"] for c in cues], dtype=float)
        for k in ("edge_at_pause", "random_at_pause", "pause_percentile", "jump_percentile"):
            v = np.array([c[k] for c in cues], dtype=float)
            ok = ~np.isnan(v)
            out[f"edge_{k}"] = float(np.average(v[ok], weights=w[ok])) if ok.any() else None
    return out


# ------------------------------------------------------------------ embedder arms


def _safe(rid: str) -> str:
    return rid.replace("/", "_")


def _window_dir(build_dir: Path, arm: str, h: str, seg) -> Path:
    return build_dir / "cache" / f"emb_{arm}_{h}_{seg.name}"


def _query_cache(build_dir: Path, arm: str, h: str) -> Path:
    return build_dir / "cache" / f"qemb_{arm}_{h}.npz"


def _read_query_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path)
    return dict(zip(z["ids"].tolist(), z["emb"]))


def embed_builds(cfg: dict, arm: str, device: str) -> None:
    """Fill the window and question caches of one embedder for every build, then free it."""
    from lsr.backends.embedders import SR, load_16k, load_embedder, spec_hash

    spec, emb = cfg["embedders"][arm], None
    h = spec_hash(spec)
    for build_name, bcfg in cfg["builds"].items():
        build_dir = Path(bcfg["dir"])
        if bcfg.get("score", True) is False or not (build_dir / "recordings.jsonl").exists():
            continue
        recordings = read_jsonl(build_dir / "recordings.jsonl")
        for wcfg in cfg["windows"]:
            seg = FixedWindowSegmenter(**wcfg)
            wdir = _window_dir(build_dir, arm, h, seg)
            todo = [r for r in recordings
                    if not (wdir / f"{_safe(r['recording_id'])}.npy").exists()]
            if not todo:  # cached: still say what is there
                every = np.concatenate([np.load(wdir / f"{_safe(r['recording_id'])}.npy")
                                        for r in recordings])
                obs.current().step("embed", arm, f"{build_name}: {len(every)} windows of "
                                   f"{seg.window_s:g} s (cached)", every,
                                   op="audio tower -> pooled -> L2", cached=True)
                continue
            emb = emb or load_embedder(arm, spec, device)
            wdir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            n_windows = 0
            for n, r in enumerate(todo, 1):
                path = str(build_dir / r["audio"])
                segs = seg.segment(path, r["recording_id"], duration_s=r["duration_s"])
                x = load_16k(path)
                waves = [x[int(round(s.start_s * SR)):int(round(s.end_s * SR))] for s in segs]
                np.save(wdir / f"{_safe(r['recording_id'])}.npy",
                        emb.embed_audio(waves).astype(np.float32))
                n_windows += len(waves)
                if n % 10 == 0 or n == len(todo):
                    print(f"  {arm} | {build_name} | {seg.name}: {n}/{len(todo)} recordings "
                          f"({time.perf_counter() - t0:.0f}s)", flush=True)
            every = np.concatenate([np.load(wdir / f"{_safe(r['recording_id'])}.npy")
                                    for r in recordings])
            obs.current().step(
                "embed", arm, f"{build_name}: {n_windows} new windows ({len(every)} in all) of "
                f"{seg.window_s:g} s @ 16 kHz", every, op="audio tower -> pooled -> L2",
                seconds=time.perf_counter() - t0, device=device)
        emb = ensure_question_cache(arm, spec, build_name, build_dir, emb, device)
    _free(emb)


def _free(model) -> None:
    if model is None:
        return
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def ensure_question_cache(arm: str, spec: dict, build_name: str, build_dir: Path, emb,
                          device: str):
    """Embed the build's questions not yet cached (query side); returns the loaded model."""
    from lsr.backends.embedders import load_embedder, spec_hash

    qpath = _query_cache(build_dir, arm, spec_hash(spec))
    have = _read_query_cache(qpath)
    questions = [q for q in read_jsonl(build_dir / "questions.jsonl")
                 if q["query_id"] not in have]
    if not questions and have:
        obs.current().step("embed", arm, f"{build_name}: {len(have)} questions (text, "
                           "cached)", np.stack(list(have.values())), op="text tower -> L2",
                           cached=True)
    if questions:
        emb = emb or load_embedder(arm, spec, device)
        t0 = time.perf_counter()
        vecs = emb.embed_text([q["text"] for q in questions])
        obs.current().step("embed", arm, f"{build_name}: {len(vecs)} questions (text)", vecs,
                           op="text tower -> L2", seconds=time.perf_counter() - t0)
        have.update(zip([q["query_id"] for q in questions], vecs))
        qpath.parent.mkdir(parents=True, exist_ok=True)
        ids = list(have)
        np.savez(qpath, ids=np.array(ids), emb=np.stack([have[i] for i in ids]))
    return emb


# ------------------------------------------------- embedder text side (modality control)

TEXT_KINDS = ("clean", "asr")


def text_arm(arm: str, embedders: dict) -> tuple[str, str] | None:
    """``lco_text_asr`` -> ("lco", "asr"): an embedder's text side on window transcripts."""
    for kind in TEXT_KINDS:
        base = arm.removesuffix(f"_text_{kind}")
        if base != arm and base in embedders:
            return base, kind
    return None


def _text_cache(build_dir: Path, name: str, h: str, seg, kind: str) -> Path:
    return build_dir / "cache" / f"temb_{name}_{h}_{seg.name}_{kind}.npz"


def window_texts(task, docs, kind: str, chunks) -> list[str]:
    """Each window's gold transcript (``clean``) or Whisper transcript (``asr``)."""
    if kind == "clean":
        return [task.transcript_in_span(task.document_group[d.id], d.start_s, d.end_s)
                for d in docs]
    from lsr.backends.asr import text_in_span

    return [text_in_span(chunks[task.document_group[d.id]], d.start_s, d.end_s) for d in docs]


def embed_documents_as_text(emb, texts: list[str]) -> np.ndarray:
    """Document-side text vectors: no query instruction, where the embedder has one."""
    import inspect

    if "as_query" in inspect.signature(emb.embed_text).parameters:
        return emb.embed_text(texts, as_query=False)
    return emb.embed_text(texts)


def embed_window_texts(cfg: dict, name: str, kinds: set[str], device: str, asr) -> None:
    """Fill one embedder's transcript-side window caches (and question cache), then free it."""
    from lsr.backends.embedders import load_embedder, spec_hash

    spec, emb = cfg["embedders"][name], None
    h = spec_hash(spec)
    for build_name, bcfg in cfg["builds"].items():
        build_dir = Path(bcfg["dir"])
        if bcfg.get("score", True) is False or not (build_dir / "recordings.jsonl").exists():
            continue
        for wcfg in cfg["windows"]:
            seg = FixedWindowSegmenter(**wcfg)
            task = LongAudioTask(build_dir, seg, min_overlap_s=cfg["min_overlap_s"])
            docs = list(task.documents())
            dids = [d.id for d in docs]
            for kind in sorted(kinds):
                path = _text_cache(build_dir, name, h, seg, kind)
                if path.exists() and np.load(path)["ids"].tolist() == dids:
                    obs.current().step("embed", f"{name}_text_{kind}", f"{build_name}: "
                                       f"{len(dids)} window transcripts (cached)",
                                       np.load(path)["emb"], op="text tower, document side -> L2",
                                       cached=True)
                    continue
                if kind == "clean" and not task.has_transcripts():
                    continue
                chunks = None
                if kind == "asr":
                    from lsr.backends.asr import transcribe_build

                    chunks = transcribe_build(asr, build_dir, task.recordings)
                texts = window_texts(task, docs, kind, chunks)
                emb = emb or load_embedder(name, spec, device)
                t0 = time.perf_counter()
                vecs = embed_documents_as_text(emb, texts).astype(np.float32)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, ids=np.array(dids), emb=vecs)
                obs.current().step("embed", f"{name}_text_{kind}", f"{build_name}: {len(texts)} "
                                   f"window transcripts ({kind})", vecs,
                                   op="text tower, document side -> L2",
                                   seconds=time.perf_counter() - t0, device=device)
        emb = ensure_question_cache(name, spec, build_name, build_dir, emb, device)
    _free(emb)


def text_side_vectors(cfg, name: str, kind: str, task, seg, qids, dids
                      ) -> tuple[np.ndarray, np.ndarray]:
    from lsr.backends.embedders import spec_hash

    h = spec_hash(cfg["embedders"][name])
    z = np.load(_text_cache(task.build_dir, name, h, seg, kind))
    if z["ids"].tolist() != dids:
        raise ValueError(f"{name}_text_{kind}: cached windows differ from the task's; delete "
                         f"{_text_cache(task.build_dir, name, h, seg, kind)} and rerun")
    have = _read_query_cache(_query_cache(task.build_dir, name, h))
    return np.stack([have[q] for q in qids]).astype(np.float32), z["emb"].astype(np.float32)


def resolve_auto_formats(embedders: dict) -> None:
    """``format: auto`` -> the format scripts/check_embedders.py chose on LibriSpeech."""
    auto = [n for n, s in embedders.items() if s.get("format") == "auto"]
    if not auto:
        return
    found = sorted((REPO / "runs").glob("*_embedder_check.json"))
    if not found:
        raise SystemExit(f"{auto}: format 'auto' needs scripts/check_embedders.py to run first")
    best = json.loads(found[-1].read_text()).get("best_format", {})
    for name in auto:
        if name not in best:
            raise SystemExit(f"{found[-1].name} has no format for {name}; rerun the check")
        embedders[name]["format"] = best[name]
        print(f"[embed] {name}: format {best[name]!r} (from {found[-1].name})")


def embedder_vectors(cfg, arm, task, seg, qids, n_docs) -> tuple[np.ndarray, np.ndarray]:
    from lsr.backends.embedders import spec_hash

    h = spec_hash(cfg["embedders"][arm])
    wdir = _window_dir(task.build_dir, arm, h, seg)
    d_emb = np.concatenate([np.load(wdir / f"{_safe(rid)}.npy") for rid in task.recordings])
    if len(d_emb) != n_docs:
        raise ValueError(f"{arm}: cached {len(d_emb)} windows, task has {n_docs}; "
                         f"delete {wdir} and rerun")
    have = _read_query_cache(_query_cache(task.build_dir, arm, h))
    return np.stack([have[q] for q in qids]).astype(np.float32), d_emb


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    cfg = load_config(parser.parse_args().config)
    embedders = cfg.setdefault("embedders", {}) or {}
    # before hashing, so the config hash names the format used; only embedders that run
    resolve_auto_formats({n: s for n, s in embedders.items() if n in cfg["arms"]})
    cfg["_hash"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    seed, arms = cfg["seed"], cfg["arms"]
    haystacks = cfg.get("haystacks", [None])
    text_arms = {a: text_arm(a, embedders) for a in arms if text_arm(a, embedders)}
    unknown = [a for a in arms if a not in embedders and a not in text_arms and a not in
               {"random", "cue_only", "bm25_clean", "dense_clean", "bm25_asr", "dense_asr"}]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}: not built in and not under `embedders`")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    trace = obs.start("run_longaudio")

    enc = asr = None
    device = "cpu"
    if (GPU_ARMS | set(embedders)) & set(arms) or text_arms:
        import torch

        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    for arm in [a for a in arms if a in embedders]:
        t0 = time.perf_counter()
        print(f"[embed] {arm} on {device}", flush=True)
        embed_builds(cfg, arm, device)
        print(f"[embed] {arm} done in {time.perf_counter() - t0:.0f}s", flush=True)
    text_device = device if device == "cuda" else "cpu"  # as before: no MPS for these
    if any(a.endswith("_asr") for a in arms):
        from lsr.backends.asr import WhisperASR

        asr = WhisperASR(cfg["asr"], device=text_device, batch_size=cfg.get("asr_batch_size", 8))
    by_embedder: dict[str, set[str]] = {}
    for name, kind in text_arms.values():
        by_embedder.setdefault(name, set()).add(kind)
    for name, kinds in by_embedder.items():
        t0 = time.perf_counter()
        print(f"[embed] {name}, text side on {'+'.join(sorted(kinds))} transcripts", flush=True)
        embed_window_texts(cfg, name, kinds, device, asr)
        print(f"[embed] {name} text side done in {time.perf_counter() - t0:.0f}s", flush=True)
    if {"dense_clean", "dense_asr"} & set(arms):
        from lsr.backends.text import SentenceEncoder

        enc = SentenceEncoder(cfg["text_encoder"], device=text_device,
                              query_prefix=cfg.get("query_prefix", ""))
    shared: dict[tuple, object] = {}  # per build directory: diagnostics, cue strengths

    summary = []
    for build_name, bcfg in cfg["builds"].items():
        build_dir = Path(bcfg["dir"])
        if bcfg.get("score", True) is False:  # a source kept only to derive another build
            continue
        if not (build_dir / "recordings.jsonl").exists():
            print(f"WARNING: skipping {build_name}: no build at {build_dir}")
            continue
        gold_units = tuple(bcfg["gold_units"]) if bcfg.get("gold_units") else None
        chunks = None
        for wcfg in cfg["windows"]:
            seg = FixedWindowSegmenter(**wcfg)
            task = LongAudioTask(build_dir, seg, min_overlap_s=cfg["min_overlap_s"],
                                 gold_units=gold_units,
                                 gold_span=bcfg.get("gold_span", "gold"))
            try:
                check_task(task)
            except ValueError as e:
                print(f"WARNING: skipping {build_name} | {seg.name}: {e}")
                continue
            queries = list(task.queries())
            qids, qtext = [q.id for q in queries], [q.text for q in queries]
            docs = list(task.documents())
            dids = [d.id for d in docs]
            hays = make_haystacks(task, bcfg, dids, haystacks, seed, seg.hop)
            filler = bcfg.get("filler", "own")
            print(f"[{build_name} | {seg.name}] {len(qids)} questions, {len(dids)} windows, "
                  f"archive {'valid' if task.archive_valid else 'not well-posed'}"
                  f"{', filler from other recordings' if filler == 'other' else ''}; "
                  + ", ".join(f"{h.label}: {len(h.cols)} questions" for h in hays))
            diag = None
            if wcfg is cfg["windows"][0]:
                key = ("diag", str(build_dir.resolve()), seg.name)
                if key not in shared:
                    shared[key] = diagnostics(task, cfg.get("diagnostic_recordings", 50))
                diag = shared[key]
            trace.datum(f"{build_name} | {seg.name}", recordings=len(task.recordings),
                        hours=round(sum(r["duration_s"] for r in task.recordings.values())
                                    / 3600, 1),
                        kind="+".join(sorted({r.get("kind", "?")
                                              for r in task.recordings.values()})),
                        questions=len(qids), windows=len(dids),
                        **{f"{h.label}_questions": len(h.cols) for h in hays})
            if diag:
                print("  diagnostics", {k: round(v, 3) if isinstance(v, float) else v
                                        for k, v in diag.items()})

            def text_of(kind):
                if kind == "clean":
                    return [task.transcript_in_span(task.document_group[d.id], d.start_s,
                                                    d.end_s) for d in docs]
                from lsr.backends.asr import text_in_span

                return [text_in_span(chunks[task.document_group[d.id]], d.start_s, d.end_s)
                        for d in docs]

            for arm in arms:
                if arm.endswith("_clean") and not task.has_transcripts():
                    continue
                if arm.endswith("_asr") and chunks is None:
                    from lsr.backends.asr import transcribe_build

                    t0 = time.perf_counter()
                    chunks = transcribe_build(asr, build_dir, task.recordings)
                    n_seg = sum(len(v) for v in chunks.values())
                    trace.step("asr", asr.name, f"{build_name}: {len(chunks)} recordings",
                               f"{n_seg} timestamped segments", op="Whisper long-form",
                               seconds=time.perf_counter() - t0)
                t0 = time.perf_counter()
                q_emb = d_emb = None
                if arm == "random":  # the first of 20 seeded permutations; the rest below
                    scores = np.random.default_rng(seed).random((len(qids), len(dids)))
                elif arm == "cue_only":
                    key = ("cue", str(build_dir.resolve()), seg.name)
                    if key not in shared:
                        col = np.zeros(len(dids))
                        for rid, rec in task.recordings.items():
                            idx = [j for j, d in enumerate(docs)
                                   if task.document_group[d.id] == rid]
                            x, rate = read_wav(build_dir / rec["audio"])
                            col[idx] = window_cue_strength(
                                x, rate, [(docs[j].start_s, docs[j].end_s) for j in idx])
                        shared[key] = col
                    scores = np.tile(shared[key], (len(qids), 1))
                elif arm in text_arms:
                    q_emb, d_emb = text_side_vectors(cfg, *text_arms[arm], task, seg, qids, dids)
                    scores = score_dense(q_emb, d_emb)
                    q_emb = d_emb = None  # cached under the build; not copied into runs/
                elif arm.startswith("bm25_"):
                    scores = bm25_scores(qtext, text_of(arm[5:]))
                elif arm in embedders:
                    q_emb, d_emb = embedder_vectors(cfg, arm, task, seg, qids, len(dids))
                    scores = score_dense(q_emb, d_emb)
                    q_emb = d_emb = None  # cached under the build; not copied into runs/
                else:  # dense_clean / dense_asr
                    q_emb = enc.embed_texts(qtext, as_query=True)
                    d_emb = enc.embed_texts(text_of(arm[6:]))
                    trace.step("embed", arm, f"{build_name}: {len(dids)} window transcripts "
                               f"({arm[6:]})", d_emb, op=f"{enc.name} -> L2")
                    scores = score_dense(q_emb, d_emb)

                kind = ("cosine" if arm in embedders or arm in text_arms
                        or arm.startswith("dense_") else
                        "BM25" if arm.startswith("bm25_") else arm)
                trace.step("score", arm, f"{build_name}: {len(qids)} questions x {len(dids)} "
                           "windows", f"[{len(qids)}, {len(dids)}] {kind} scores")
                for hay in hays:
                    if not hay.cols:
                        continue
                    result, per_query = score_all(task, scores, qids, dids, hay, seed)
                    if arm == "random":  # chance: mean over 20 permutations, drawn one at a time
                        rng = np.random.default_rng(seed)
                        rng.random((len(qids), len(dids)))  # the first one, scored above
                        runs = [result] + [score_all(task, rng.random((len(qids), len(dids))),
                                                     qids, dids, hay, seed)[0] for _ in range(19)]
                        result = {pool: {k: float(np.mean([r[pool][k] for r in runs]))
                                         for k in runs[0][pool] if not k.endswith("ci95")}
                                  for pool in runs[0]}
                    run_id = f"{stamp}_{build_name}_{seg.name}_{hay.label}_{arm}"
                    run_dir = REPO / "runs" / run_id
                    if q_emb is not None and hay is hays[0]:
                        write_embeddings(run_dir, q_emb, d_emb, qids, dids)
                    manifest = current_manifest(
                        run_id=run_id, task=task.name, retriever=arm, config_hash=cfg["_hash"],
                        seed=seed, n_queries=len(per_query["query_ids"]),
                        n_documents=len(dids), wall_clock_s=round(time.perf_counter() - t0, 2))
                    write_run(run_dir, manifest, {**result, "diagnostics": diag,
                                                  "haystack_s": hay.length})
                    (run_dir / "per_query.json").write_text(json.dumps(
                        {**per_query, "windows": seg.name, "build": build_name, "arm": arm}))
                    n_kept = len(per_query["query_ids"])
                    for pool, m in result.items():
                        summary.append({"build": build_name, "windows": seg.name,
                                        "haystack": hay.label, "arm": arm, "pool": pool,
                                        "Hits@1": m["Hits@1"], "Hits@5": m["Hits@5"],
                                        "MRR": m["MRR"], "n_queries": n_kept,
                                        "n_dropped": len(qids) - n_kept,
                                        "windows_per_haystack": float(np.mean(
                                            [len(c) for c in hay.cols.values()]))})
                    trace.step("rank", arm, f"{build_name}: {n_kept} questions in {hay.label} "
                               f"haystacks (~{np.mean([len(c) for c in hay.cols.values()]):.0f} "
                               "windows each)", f"Hits@1 {result['within']['Hits@1']:.3f}",
                               op="best relevant window, pessimistic ties; top-5 kept")

    out = REPO / "runs" / f"{stamp}_longaudio_summary"
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    cols = ["build", "windows", "haystack", "arm", "pool", "Hits@1", "Hits@5", "MRR",
            "n_queries", "n_dropped", "windows_per_haystack"]
    lines = ["\t".join(cols)] + ["\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                                           for c in cols) for r in summary]
    out.with_suffix(".tsv").write_text("\n".join(lines) + "\n")
    trace.write(REPO / "runs", stem=f"{stamp}_longaudio_pipeline")
    print(f"\nsummary: {out.with_suffix('.tsv')}")


if __name__ == "__main__":
    main()
