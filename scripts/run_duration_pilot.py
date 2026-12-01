"""Pilot: does CLASP retrieval degrade as the spoken document gets longer?

    uv run --extra clasp --extra cascade python scripts/run_duration_pilot.py \
        --config configs/duration_pilot.yaml

The Notion "Validar" card: CLASP with mean pooling on audio of 30 s, 5 min and
30 min, built by simple concatenation of passages, plus a look at the latent
space. Two builds:

- Spoken-SQuAD (``configs/duration_pilot*.yaml``): the passages are sentence
  clips (one TTS clip per sentence of the SQuAD text), joined in article order
  into documents of each target duration (``lsr.longaudio.grouping``);
  ``paragraph`` uses the original paragraphs, CLASP's training unit, as an
  anchor to its known numbers.
- SPIRAL (``configs/spiral_pilot*.yaml``): the passages are whole ~90 s
  recordings, shuffled and joined (``lsr.tasks.spiral``); ``unit`` is one
  recording on its own.

A text query retrieves the document holding its gold span (the sentence that
contains the answer; for SPIRAL, the source recording), from every document of
that duration across all recordings. ``queries`` names the fields of
``questions.jsonl`` used as query text: ``text`` (the question) and, where the
build has it, ``key_sentence`` (the transcript sentence the question is about,
i.e. the audio-to-its-own-transcript matching CLASP was trained on). Arms:

    clasp_mean       CLASP audio, one arm per entry of ``checkpoints``: HuBERT
                     + spectrogram image averaged over 20 s chunks, fused once
                     (CLASP's own long-audio rule); query = LaBSE(question)
    labse_text_mean  the same pooling rule on the gold text: mean of LaBSE
                     sentence embeddings (a unit's ``sentences`` where the
                     transcript has them, else the unit's text). Separates "longer documents are
                     harder" from "the audio encoder degrades with length"
    bm25_text        BM25 on the document's gold text
    clasp_max        the same CLASP chunks, not averaged: each 20 s chunk fused
                     on its own, and a document scores the cosine of its best
                     chunk (max-sim, as CLASP's ``max_sim_similarity_matrix``).
                     The partial last chunk is replaced by the full 20 s window
                     ending where the document ends: CLASP's padded short
                     chunks embed closer to every query and win out of
                     proportion. One arm per checkpoint
    clasp_max_padded the same max-sim over CLASP's own chunking, padded last
                     chunk included; the gap to clasp_max measures that artifact
    labse_text_max   the text control for max-sim: a document scores its best
                     sentence (LaBSE). Finer-grained than a 20 s chunk, and a
                     key-sentence query finds its own sentence verbatim

Two confounds are controlled by construction:

- **same queries everywhere:** only questions whose gold sentence lies inside
  one document at *every* duration are scored;
- **pool size:** at 30 s there are ~10x more candidates than at 5 min, so
  besides the full pool every condition is also scored against a fixed pool of
  ``pool_size`` (gold + random negatives, exact expectation;
  ``lsr.eval.sampled_pool_values``).

Latent-space statistics (``lsr.eval.geometry``) are reported per condition;
the document-level ones are undefined for the max-sim arms, which keep many
vectors per document. Every run directory also gets ``per_query.json``: each
query's full-pool rank, top-ranked document and rank among the documents of
its gold recording (paired comparisons between arms, subgroup breakdowns, the
within-recording pool).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from lsr import obs
from lsr.audio import read_wav
from lsr.eval import (
    bootstrap_ci,
    compute_metrics,
    mean_ci,
    ranks_from_scores,
    sampled_pool_values,
)
from lsr.eval.geometry import embedding_stats, score_stats
from lsr.longaudio.grouping import Group, group_containing, group_units
from lsr.retrievers import score_maxsim
from lsr.retrievers.bm25 import bm25_scores
from lsr.store import current_manifest, write_embeddings, write_run
from lsr.tasks.longform import read_jsonl

REPO = Path(__file__).resolve().parents[1]
KS = (1, 5, 10)


def load_build(build_dir: Path):
    recordings = {r["recording_id"]: r for r in read_jsonl(build_dir / "recordings.jsonl")}
    questions = read_jsonl(build_dir / "questions.jsonl")
    units = {rid: read_jsonl(build_dir / r["transcript"]) for rid, r in recordings.items()}
    return recordings, questions, units


def make_groups(cond, recordings, units) -> dict[str, list[Group]]:
    out = {}
    for rid, rec in recordings.items():
        if cond == "unit":
            out[rid] = [Group(rid, k, u["start_s"], u["end_s"], (k,))
                        for k, u in enumerate(units[rid])]
        elif cond == "paragraph":
            out[rid] = [Group(rid, k, p["start_s"], p["end_s"],
                              tuple(i for i, u in enumerate(units[rid])
                                    if p["start_s"] - 0.05 <= u["start_s"] < p["end_s"] - 0.05))
                        for k, p in enumerate(rec["pieces"])]
        else:
            out[rid] = group_units(rid, units[rid], float(cond))
    return out


def chunk_features(enc, build_dir, recordings, groups_by_cond, cache: Path, end: bool = False):
    """Per-chunk CLASP features, cached on disk per condition.

    Returns ``({cond: [ChunkFeatures per group]}, {cond: {group index: ChunkFeatures}})``.
    The second is filled only with ``end``: for every group whose last chunk is
    partial, the full window ending where the group ends
    (``ClaspEncoder.end_chunk_features``), in its own cache file, so caches made
    before it existed stay valid.
    """
    from lsr.backends.clasp import ChunkFeatures

    def load(f):
        # Read each array once: indexing an NpzFile re-reads the whole array, and a
        # slice keeps its copy alive (per group, that was the full cache per document).
        with np.load(f) as z:
            return {k: z[k] for k in z.files}

    out, ends, todo, todo_end = {}, {}, [], []
    for cond in groups_by_cond:
        f = cache / f"clasp_chunks_{cond}.npz"
        if f.exists():
            z = load(f)
            out[cond] = [ChunkFeatures(z["hubert"][a:b], z["image"][a:b])
                         for a, b in zip(z["offsets"][:-1], z["offsets"][1:])]
        else:
            todo.append(cond)
        f = cache / f"clasp_endchunks_{cond}.npz"
        if end and f.exists():
            z = load(f)
            ends[cond] = {int(j): ChunkFeatures(z["hubert"][k:k + 1], z["image"][k:k + 1])
                          for k, j in enumerate(z["group"])}
        elif end:
            todo_end.append(cond)
    if not todo and not todo_end:
        return out, ends
    feats = {c: [] for c in todo}
    new_ends = {c: {} for c in todo_end}
    index = {c: 0 for c in set(todo) | set(todo_end)}   # running group index per condition
    t0 = time.perf_counter()
    for n, (rid, rec) in enumerate(recordings.items(), 1):
        x, rate = read_wav(build_dir / rec["audio"])
        for c in index:
            for g in groups_by_cond[c][rid]:
                piece = x[int(g.start_s * rate):int(g.end_s * rate)]
                if c in feats:
                    feats[c].append(enc.chunk_features(piece, rate))
                if c in new_ends and (e := enc.end_chunk_features(piece, rate)) is not None:
                    new_ends[c][index[c]] = e
                index[c] += 1
        print(f"  features: recording {n}/{len(recordings)} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    for c in todo:
        off = np.cumsum([0] + [len(f.hubert) for f in feats[c]])
        np.savez(cache / f"clasp_chunks_{c}.npz", offsets=off,
                 hubert=np.concatenate([f.hubert for f in feats[c]]),
                 image=np.concatenate([f.image for f in feats[c]]))
        out[c] = feats[c]
    for c in todo_end:
        js = sorted(new_ends[c])
        np.savez(cache / f"clasp_endchunks_{c}.npz", group=np.array(js, dtype=np.int64),
                 hubert=np.concatenate([np.zeros((0, 1024), np.float32)]
                                       + [new_ends[c][j].hubert for j in js]),
                 image=np.concatenate([np.zeros((0, 1000), np.float32)]
                                      + [new_ends[c][j].image for j in js]))
        ends[c] = new_ends[c]
    return out, ends


def end_aligned(feats, ends):
    """CLASP's chunks with each partial last chunk swapped for its end-aligned window."""
    from lsr.backends.clasp import ChunkFeatures

    out = []
    for j, f in enumerate(feats):
        if j in ends:
            assert len(f.hubert) >= 2, "an end window replaces the partial chunk of a longer group"
            f = ChunkFeatures(np.concatenate([f.hubert[:-1], ends[j].hubert]),
                              np.concatenate([f.image[:-1], ends[j].image]))
        out.append(f)
    return out


def score_condition(scores, gold, qids, dids, pool_size, seed) -> tuple[dict, np.ndarray]:
    qrels = {q: {dids[g]} for q, g in zip(qids, gold)}
    ranks = ranks_from_scores(scores, qrels, qids, dids)
    full = compute_metrics(ranks, ks=KS)
    full["Hits@1_ci95"] = bootstrap_ci(ranks, "Hits@1", seed=seed)
    full["MRR_ci95"] = bootstrap_ci(ranks, "MRR", seed=seed)
    vals = sampled_pool_values(ranks, len(dids), pool_size, ks=KS)
    fixed = {k: float(v.mean()) for k, v in vals.items()}
    fixed["Hits@1_ci95"] = mean_ci(vals["Hits@1"], seed=seed)
    fixed["MRR_ci95"] = mean_ci(vals["MRR"], seed=seed)
    fixed["chance_Hits@1"] = 1 / pool_size
    return {"full_pool": full, "fixed_pool": fixed, "n_documents": len(dids),
            "pool_size": pool_size}, ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    seed, arms = cfg["seed"], cfg["arms"]
    build_dir = Path(cfg["build"])
    conds = [str(c) for c in cfg["durations"]]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    trace = obs.start("duration_pilot")

    recordings, questions, units = load_build(build_dir)
    groups = {c: make_groups(c, recordings, units) for c in conds}
    flat = {c: [g for rid in recordings for g in groups[c][rid]] for c in conds}

    # Gold group per condition; keep only questions resolvable in every condition.
    gold, dropped = {}, 0
    for q in questions:
        hit = {c: group_containing(groups[c][q["recording_id"]], q["gold_start_s"], q["gold_end_s"])
               for c in conds}
        if all(hit.values()):
            gold[q["query_id"]] = {c: hit[c].id for c in conds}
        else:
            dropped += 1
    qrows = [q for q in questions if q["query_id"] in gold]
    qids = [q["query_id"] for q in qrows]
    qfields = cfg.get("queries") or ["text"]
    qtexts = {f: [q[f] for q in qrows] for f in qfields}
    source = next(iter(recordings.values())).get("source", "longform")
    pool_size = cfg.get("pool_size") or min(len(flat[c]) for c in conds)
    print(f"{len(recordings)} recordings, {len(qids)} questions "
          f"({dropped} dropped: gold straddles a document boundary somewhere), "
          f"fixed pool {pool_size}")
    trace.datum(build_dir.name, recordings=len(recordings), questions=len(qids),
                dropped=dropped, source=source, query_fields=qfields, fixed_pool=pool_size,
                hours=round(sum(r["duration_s"] for r in recordings.values()) / 3600, 1))
    for c in conds:
        d = [g.duration_s for g in flat[c]]
        trace.datum(f"documents@{c}", documents=len(d), median_s=round(float(np.median(d)), 1),
                    min_s=round(min(d), 1), max_s=round(max(d), 1))

    import torch  # noqa: F401  (backends below need it; fail early if missing)

    from lsr.backends.clasp import ClaspEncoder, l2n, load_fusion

    # One clasp_mean / clasp_max arm per checkpoint; the frozen encoders are shared, so
    # the chunk features are extracted once and only the fusion head changes.
    ckpts = {k: Path(v).expanduser() for k, v in cfg["checkpoints"].items()}
    for name, path in ckpts.items():
        if not path.exists():
            raise FileNotFoundError(f"checkpoint {name!r}: {path}")
    ckpt_sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in ckpts.items()}
    enc = ClaspEncoder(str(next(iter(ckpts.values()))), device=cfg.get("device"),
                       chunk_s=cfg.get("chunk_s", 20.0))
    fusions = {k: load_fusion(p, enc.device) for k, p in ckpts.items()}
    arms = [a for arm in arms
            for a in ([f"{arm}:{k}" for k in ckpts]
                      if arm in ("clasp_mean", "clasp_max", "clasp_max_padded") else [arm])]
    q_embs = {f: enc.embed_texts(t) for f, t in qtexts.items()}
    for f, e in q_embs.items():
        trace.step("embed", "queries", f"{len(qids)} {f} texts", e, op="LaBSE -> L2")
    feats, ends = chunk_features(enc, build_dir, recordings, groups,
                                 build_dir / cfg.get("cache", "cache"),
                                 end=any(a.startswith("clasp_max:") for a in arms)) \
        if any(a.startswith("clasp_") for a in arms) else ({}, {})
    for c in feats:
        k = sum(len(f.hubert) for f in feats[c])
        trace.step("features", "CLASP chunks", f"{c}: {len(feats[c])} documents cut into "
                   f"{k} chunks of <= 20 s @ 16 kHz",
                   f"HuBERT frame mean [{k}, 1024] + EfficientNet-B7 logits [{k}, 1000]",
                   op="frozen HuBERT-large, frozen EfficientNet-B7 on the log-STFT image",
                   end_windows=len(ends.get(c, {})))
    # Per unit, its sentence embeddings: [n_sentences, 768] (one row if it has no split).
    unit_emb = {}
    if any(a.startswith("labse_text_") for a in arms):
        for rid in recordings:
            sents = [u.get("sentences") or [u["text"]] for u in units[rid]]
            emb = enc.embed_texts([s for ss in sents for s in ss])
            off = np.cumsum([0] + [len(ss) for ss in sents])
            unit_emb[rid] = [emb[a:b] for a, b in zip(off[:-1], off[1:])]
        allsent = np.concatenate([e for r in unit_emb.values() for e in r])
        trace.step("embed", "transcript sentences", f"{len(allsent)} gold sentences", allsent,
                   op="LaBSE -> L2")

    summary = []
    for c in conds:
        docs = flat[c]
        dids = [g.id for g in docs]
        col = {d: j for j, d in enumerate(dids)}
        gidx = np.array([col[gold[q][c]] for q in qids])
        text = [" ".join(units[g.recording_id][i]["text"] for i in g.units) for g in docs]
        rec = np.array([g.recording_id for g in docs])
        same_rec = rec[None, :] == rec[gidx][:, None]           # [Q, D]: in the gold's recording
        for arm in arms:
            # one vector per document (raw), many (vecs: rows + offsets), or none (BM25)
            raw, vecs, d_emb, doc_geom = None, None, None, {}
            if arm.startswith("clasp_mean:"):
                raw = np.stack(enc.pool(feats[c], "mean", fusions[arm.split(":", 1)[1]]))
            elif arm.startswith("clasp_max:"):
                vecs = enc.pool(end_aligned(feats[c], ends[c]), "multivector",
                                fusions[arm.split(":", 1)[1]])
            elif arm.startswith("clasp_max_padded:"):
                vecs = enc.pool(feats[c], "multivector", fusions[arm.split(":", 1)[1]])
            elif arm == "labse_text_mean":
                raw = np.stack([np.concatenate([unit_emb[g.recording_id][i] for i in g.units])
                                .mean(axis=0) for g in docs])
            elif arm == "labse_text_max":
                vecs = [np.concatenate([unit_emb[g.recording_id][i] for i in g.units])
                        for g in docs]
            elif arm != "bm25_text":
                raise ValueError(f"unknown arm {arm!r}")
            if raw is not None:
                d_emb = l2n(raw)
                doc_geom = embedding_stats(raw, n_sub=pool_size, seed=seed)
            if vecs is not None:
                n_vec = [len(v) for v in vecs]
                vecs = (l2n(np.concatenate(vecs)), np.cumsum([0] + n_vec))
            how = {"clasp_mean": "chunk features averaged per document, fused once -> L2",
                   "clasp_max": "each chunk fused (last = end-aligned 20 s window) -> L2",
                   "clasp_max_padded": "each chunk fused (padded last chunk) -> L2",
                   "labse_text_mean": "mean of the document's sentence vectors -> L2",
                   "labse_text_max": "the document's sentence vectors, kept apart -> L2",
                   "bm25_text": "BM25 index over the document's gold text"}[arm.split(":")[0]]
            trace.step("represent", arm, f"{c}: {len(docs)} documents",
                       d_emb if d_emb is not None else vecs[0] if vecs is not None
                       else f"{len(docs)} texts", op=how,
                       **({"vectors_per_doc": float(np.median(n_vec))} if vecs is not None else {}))
            for qf in qfields:
                t0 = time.perf_counter()
                geom = dict(doc_geom)
                if d_emb is not None:
                    scores = q_embs[qf] @ d_emb.T
                elif vecs is not None:
                    scores = score_maxsim(q_embs[qf], *vecs)
                else:
                    scores = bm25_scores(qtexts[qf], text)
                if arm != "bm25_text":
                    geom.update(score_stats(scores, gidx))
                result, ranks = score_condition(scores, gidx, qids, dids, pool_size, seed)
                result["geometry"] = geom
                result["doc_duration_s_median"] = float(np.median([g.duration_s for g in docs]))
                if vecs is not None:
                    result["vectors_per_doc_median"] = float(np.median(n_vec))
                result["dropped_questions"] = dropped
                result["query_field"] = qf

                run_id = (f"{stamp}_duration_{c}_{arm.replace(':', '-')}"
                          + ("" if qf == "text" else f"_q-{qf}"))
                run_dir = REPO / "runs" / run_id
                if d_emb is not None:
                    write_embeddings(run_dir, q_embs[qf], d_emb, qids, dids)
                manifest = current_manifest(
                    run_id=run_id, task=f"{source}_duration_{c}_{build_dir.name}"
                    + ("" if qf == "text" else f"_q-{qf}"), retriever=arm,
                    config_hash=cfg_hash, seed=seed, n_queries=len(qids), n_documents=len(dids),
                    wall_clock_s=round(time.perf_counter() - t0, 2),
                    **({"notes": f"checkpoint {ckpts[arm.split(':', 1)[1]]}",
                        "checkpoint_sha256": ckpt_sha[arm.split(":", 1)[1]]}
                       if arm.startswith("clasp_") else {}))
                write_run(run_dir, manifest, result)
                # Pessimistic ties within the gold's recording too, as in ranks_from_scores.
                g_score = scores[np.arange(len(qids)), gidx][:, None]
                (run_dir / "per_query.json").write_text(json.dumps({
                    "query_ids": qids, "rank": ranks.tolist(),
                    "top1": [dids[j] for j in scores.argmax(axis=1)],
                    "rank_in_recording": (same_rec & (scores >= g_score)).sum(axis=1).tolist()}))
                row = {"duration": c, "arm": arm, "query": qf, "n_docs": len(dids),
                       "n_queries": len(qids),
                       "vectors_per_doc": result.get("vectors_per_doc_median", float("nan")),
                       "full_Hits@1": result["full_pool"]["Hits@1"],
                       "full_Hits@10": result["full_pool"]["Hits@10"],
                       "full_MRR": result["full_pool"]["MRR"],
                       "fixed_Hits@1": result["fixed_pool"]["Hits@1"],
                       "fixed_Hits@1_lo": result["fixed_pool"]["Hits@1_ci95"][0],
                       "fixed_Hits@1_hi": result["fixed_pool"]["Hits@1_ci95"][1],
                       "fixed_MRR": result["fixed_pool"]["MRR"],
                       **{k: geom.get(k, float("nan")) for k in
                          ("raw_norm", "pairwise_cos", "effective_rank", "effective_rank_sub",
                           "top1_var", "top1_var_sub", "gold_cos",
                           "best_negative_cos", "margin")}}
                summary.append(row)
                trace.step("score", arm, f"{c}: {len(qids)} {qf} queries x {len(dids)} documents",
                           f"[{len(qids)}, {len(dids)}] "
                           + ("cosine" if d_emb is not None else "max-sim" if vecs is not None
                              else "BM25"), op="rank gold, pessimistic ties",
                           fixed_hits1=round(row["fixed_Hits@1"], 4))
                print(f"[{c:>9} | {arm:22s} | {qf:12s}] full H@1 {row['full_Hits@1']:.3f}  "
                      f"fixed({pool_size}) H@1 {row['fixed_Hits@1']:.3f} "
                      f"[{row['fixed_Hits@1_lo']:.3f}, {row['fixed_Hits@1_hi']:.3f}]  "
                      f"margin {row['margin']:+.3f}  pairwise_cos {row['pairwise_cos']:.3f}  "
                      f"eff_rank@{pool_size} {row['effective_rank_sub']:.1f}")

    # Each query's gold document per condition, so runs can be re-scored on other
    # pools (e.g. within one recording) from the saved embeddings alone.
    (REPO / "runs" / f"{stamp}_duration_pilot_gold.json").write_text(json.dumps(
        {"query_ids": qids, "gold": {c: [gold[q][c] for q in qids] for c in conds}}))
    out = REPO / "runs" / f"{stamp}_duration_pilot_summary"
    out.with_suffix(".json").write_text(json.dumps(
        {"config": cfg, "pool_size": pool_size, "dropped_questions": dropped, "rows": summary},
        indent=2))
    cols = list(summary[0])
    lines = ["\t".join(cols)] + ["\t".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k])
                                           for k in cols) for r in summary]
    out.with_suffix(".tsv").write_text("\n".join(lines) + "\n")
    trace.write(REPO / "runs", stem=f"{stamp}_duration_pilot_pipeline")
    print(f"\nsummary: {out.with_suffix('.tsv')}")


if __name__ == "__main__":
    main()
