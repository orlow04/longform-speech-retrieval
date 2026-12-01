"""End to end: retrieved audio -> a speech LLM's answer -> a judge's verdict.

    uv run --extra rag python scripts/run_rag.py --config configs/stage2_4090.yaml
        [--retrieval <stamp of a run_longaudio run>] [--resume runs/<stamp>_rag]
        [--stage generate|judge|all] [--questions N]

Reads the per-query top-k windows that ``scripts/run_longaudio.py`` wrote
(``runs/<stamp>_<build>_<windows>_<haystack>_<arm>/per_query.json``). For a
seeded sample of questions per build, the same questions in every condition, it
asks one generator to answer under each condition:

    closed_book      the question alone: what the generator knows without the audio
    oracle_audio     the window that best covers the gold span (the generation ceiling)
    oracle_text      that window's gold transcript
    full_audio       the whole haystack, no retrieval (only up to the generator's limit)
    rag_audio:<arm>  a retriever's top-k windows, merged, in time order, as audio
    rag_text:<arm>   the same windows as ASR text: the cascade

A judge LLM grades every answer against the reference: the dataset's answers
where it has them (Spoken-SQuAD's annotator answers, SPIRAL's correct choice),
else the transcript of the gold span (CORAAL-QA has spans, not answers).
"unknown" answers are graded wrong without the judge. Where answers exist,
SQuAD EM / F1 are reported too, with the judge's agreement with F1 >= 0.5.

Stages are cached in the output directory (``answers.jsonl``,
``grades.jsonl``, appended per item), so ``--resume`` continues an interrupted
run. The generator and the judge are never in memory together.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from run_longaudio import load_config

from lsr import obs
from lsr.eval import mean_ci
from lsr.longaudio import FixedWindowSegmenter
from lsr.longaudio.base import overlap_s
from lsr.longaudio.haystack import query_rng
from lsr.rag.scoring import exact_match, f1, is_abstention, merge_spans
from lsr.store import current_manifest
from lsr.tasks.longform import LongAudioTask, read_jsonl

REPO = Path(__file__).resolve().parents[1]
SR = 16_000


@dataclass
class Item:
    key: str
    build: str
    query_id: str
    condition: str
    arm: str = "-"
    haystack: str = "-"
    spans: list = field(default_factory=list)   # [(start_s, end_s)] of audio to deliver
    text: str | None = None                     # transcript context
    hit: bool | None = None                     # a delivered window is relevant


def find_retrieval(stamp: str | None) -> str:
    if stamp:
        return stamp
    found = sorted((REPO / "runs").glob("*_longaudio_summary.json"))
    if not found:
        raise SystemExit("no runs/*_longaudio_summary.json: run scripts/run_longaudio.py first")
    return found[-1].name.split("_longaudio_summary")[0]


def haystack_label(length) -> str:
    return "full" if length is None else f"L{length:g}"


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def build_items(cfg: dict, stamp: str, n_questions: int) -> tuple[list[Item], dict]:
    """Every (question, condition) to generate, and per-build context for running them."""
    rcfg, seed = cfg["rag"], cfg["seed"]
    seg = FixedWindowSegmenter(**rcfg.get("windows", cfg["windows"][0]))
    labels = [haystack_label(L) for L in rcfg.get("haystacks", cfg.get("haystacks", [None]))]
    rag_arms, text_arms = rcfg.get("rag_arms", []), rcfg.get("text_arms", [])
    conditions, k = rcfg["conditions"], rcfg.get("k", 3)
    max_audio = rcfg.get("max_audio_s", 2400.0)
    items, ctx = [], {}
    for build, bcfg in cfg["builds"].items():
        build_dir = Path(bcfg["dir"])
        if (bcfg.get("rag", True) is False or bcfg.get("score", True) is False
                or not (build_dir / "recordings.jsonl").exists()):
            continue
        task = LongAudioTask(build_dir, seg, min_overlap_s=cfg["min_overlap_s"],
                             gold_units=tuple(bcfg["gold_units"]) if bcfg.get("gold_units")
                             else None, gold_span=bcfg.get("gold_span", "gold"))
        per_query, arms = {}, sorted(set(rag_arms) | set(text_arms))
        for label in labels:
            for arm in arms:
                p = REPO / "runs" / f"{stamp}_{build}_{seg.name}_{label}_{arm}" / "per_query.json"
                if not p.exists():
                    raise SystemExit(f"missing {p}: is {arm} in the run_longaudio arms?")
                d = json.loads(p.read_text())
                per_query[label, arm] = {q: i for i, q in enumerate(d["query_ids"])}, d
        if not per_query:
            continue
        eligible = set(task.question_rows)
        for index, _ in per_query.values():
            eligible &= set(index)
        sample = sorted(eligible)
        if len(sample) > n_questions:
            pick = query_rng(seed, f"rag|{build}").choice(len(sample), n_questions, replace=False)
            sample = [sample[i] for i in sorted(pick)]
        segs = {s.id: s for ss in task.segments.values() for s in ss}
        qrels = task.qrels()
        chunks = None
        if text_arms:
            from lsr.backends.asr import asr_cache_path, read_asr_cache

            chunks = read_asr_cache(asr_cache_path(build_dir, cfg["asr"]))
        ctx[build] = {"task": task, "dir": build_dir}
        obs.current().datum(build, eligible=len(eligible), sampled=len(sample),
                            haystacks="+".join(labels), k=k)

        for q in sample:
            rid = task.query_group[q]
            g0, g1 = task.gold_span[q]

            def item(condition, arm="-", label="-", **kw):
                return Item(f"{build}|{q}|{condition}|{arm}|{label}", build, q, condition, arm,
                            label, **kw)

            if "closed_book" in conditions:
                items.append(item("closed_book"))
            oracle = max(task.segments[rid], key=lambda s: (overlap_s(s.start_s, s.end_s, g0, g1),
                                                            -s.start_s))
            if "oracle_audio" in conditions:
                items.append(item("oracle_audio", spans=[(oracle.start_s, oracle.end_s)],
                                  hit=True))
            if "oracle_text" in conditions and task.has_transcripts():
                items.append(item("oracle_text", hit=True,
                                  text=task.transcript_in_span(rid, oracle.start_s, oracle.end_s)))
            for label in labels:
                for arm in arms:
                    index, d = per_query[label, arm]
                    i = index[q]
                    top = d["topk"][i][:k]
                    spans = merge_spans([(segs[w].start_s, segs[w].end_s) for w in top])
                    hit = any(w in qrels[q] for w in top)
                    if "rag_audio" in conditions and arm in rag_arms:
                        items.append(item("rag_audio", arm, label, spans=spans, hit=hit))
                    if "rag_text" in conditions and arm in text_arms:
                        from lsr.backends.asr import text_in_span

                        text = "\n[...]\n".join(text_in_span(chunks[rid], s, e) for s, e in spans)
                        items.append(item("rag_text", arm, label, text=text, hit=hit))
                if "full_audio" in conditions:  # the crop is the same for every arm
                    index, d = per_query[label, arms[0]]
                    c0, c1 = d["crop"][index[q]]
                    if c1 - c0 <= max_audio:
                        items.append(item("full_audio", "-", label, spans=[(c0, c1)]))
    return items, ctx


def generate(items: list[Item], ctx: dict, cfg: dict, out_dir: Path, device: str) -> None:
    from lsr.backends.embedders import load_16k
    from lsr.rag.generate import load_generator

    path = out_dir / "answers.jsonl"
    done = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [it for it in items if it.key not in done]
    print(f"[generate] {len(todo)} of {len(items)} items to do")
    by_cond: dict[str, list[float]] = {}
    for it in items:
        by_cond.setdefault(it.condition, []).append(sum(e - s for s, e in it.spans))
    for cond, secs in sorted(by_cond.items()):
        obs.current().step("context", cond, f"{len(secs)} items",
                           f"audio delivered: mean {np.mean(secs):.0f} s, max {max(secs):.0f} s",
                           op="slice crop / windows from the recording, 16 kHz"
                           if max(secs) else "no audio (text or nothing)")
    if not todo:
        return
    gen = load_generator(cfg["rag"]["generator"], device)
    t_start = time.perf_counter()
    for n, it in enumerate(todo, 1):
        task = ctx[it.build]["task"]
        rec = task.recordings[task.query_group[it.query_id]]
        audio = [load_16k(str(ctx[it.build]["dir"] / rec["audio"]), s, e) for s, e in it.spans]
        t0 = time.perf_counter()
        answer = gen.answer(task.question_rows[it.query_id]["text"], audio or None, it.text)
        row = {**asdict(it), "answer": answer, "generator": gen.name,
               "audio_s": round(sum(len(a) for a in audio) / SR, 2),
               "t_s": round(time.perf_counter() - t0, 3)}
        row.pop("text")
        append_jsonl(path, row)
        if n % 50 == 0 or n == len(todo):
            rate = (time.perf_counter() - t_start) / n
            print(f"  {n}/{len(todo)} ({rate:.2f} s/item, ~{rate * (len(todo) - n) / 60:.0f} "
                  "min left)", flush=True)
    obs.current().step("generate", gen.name, f"{len(todo)} prompts",
                       f"{len(todo)} answers", op="greedy decoding, short answer",
                       seconds=time.perf_counter() - t_start)
    del gen
    free_gpu()


def references(task, qid: str) -> tuple[list[str] | None, str | None]:
    row = task.question_rows[qid]
    if row.get("answers"):
        return list(row["answers"]), None
    if task.has_transcripts():
        return None, task.transcript_in_span(row["recording_id"], row["gold_start_s"],
                                             row["gold_end_s"])
    return None, None


def judge(ctx: dict, cfg: dict, out_dir: Path, device: str) -> None:
    from lsr.rag.judge import judge_prompt, load_judge

    answers = read_jsonl(out_dir / "answers.jsonl")
    path = out_dir / "grades.jsonl"
    done = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
    todo, prompts = [], []
    for a in answers:
        if a["key"] in done:
            continue
        task = ctx[a["build"]]["task"]
        refs, evidence = references(task, a["query_id"])
        if refs is None and evidence is None:
            continue
        if is_abstention(a["answer"]):
            append_jsonl(path, {"key": a["key"], "p_yes": 0.0, "correct": False, "by": "rule"})
            continue
        todo.append(a["key"])
        prompts.append(judge_prompt(task.question_rows[a["query_id"]]["text"], a["answer"],
                                    refs, evidence))
    print(f"[judge] {len(todo)} answers to grade")
    if not todo:
        return
    j = load_judge(cfg["rag"]["judge"], device)
    t0 = time.perf_counter()
    step = 256
    for a in range(0, len(todo), step):
        p = j.p_yes(prompts[a:a + step])
        for key, v in zip(todo[a:a + step], p):
            append_jsonl(path, {"key": key, "p_yes": round(float(v), 4), "correct": bool(v >= 0.5),
                                "by": j.name})
        print(f"  {min(a + step, len(todo))}/{len(todo)}", flush=True)
    obs.current().step("judge", j.name, f"{len(todo)} answers vs references",
                       f"{len(todo)} verdicts", op="P(yes) of the first reply token >= 0.5",
                       seconds=time.perf_counter() - t0)
    del j
    free_gpu()


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def summarise(ctx: dict, out_dir: Path) -> list[dict]:
    answers = {r["key"]: r for r in read_jsonl(out_dir / "answers.jsonl")}
    grades = {r["key"]: r for r in read_jsonl(out_dir / "grades.jsonl")} \
        if (out_dir / "grades.jsonl").exists() else {}
    groups: dict[tuple, list[dict]] = {}
    for key, a in answers.items():
        groups.setdefault((a["build"], a["haystack"], a["condition"], a["arm"]), []).append(a)
    rows, agree = [], {}
    for (build, label, condition, arm), rs in sorted(groups.items()):
        task = ctx[build]["task"]
        graded = [r for r in rs if r["key"] in grades]
        acc = np.array([grades[r["key"]]["correct"] for r in graded], dtype=float)
        row = {"build": build, "haystack": label, "condition": condition, "arm": arm,
               "n": len(rs), "n_graded": len(graded),
               "accuracy": float(acc.mean()) if len(acc) else None,
               "accuracy_ci95": mean_ci(acc) if len(acc) > 1 else None,
               "audio_s_mean": float(np.mean([r["audio_s"] for r in rs]))}
        refs = [references(task, r["query_id"])[0] for r in graded]
        if graded and all(refs):
            ems = np.array([exact_match(r["answer"], x) for r, x in zip(graded, refs)])
            f1s = np.array([f1(r["answer"], x) for r, x in zip(graded, refs)])
            row.update(EM=float(ems.mean()), F1=float(f1s.mean()))
            agree.setdefault(build, []).append((acc, f1s >= 0.5))
        hits = [r for r in graded if r.get("hit") is not None and condition.startswith("rag")]
        if hits:
            h = np.array([r["hit"] for r in hits], dtype=bool)
            c = np.array([grades[r["key"]]["correct"] for r in hits], dtype=bool)
            row.update(hit_rate=float(h.mean()),
                       accuracy_given_hit=float(c[h].mean()) if h.any() else None,
                       accuracy_given_miss=float(c[~h].mean()) if (~h).any() else None)
        rows.append(row)
    judge_check = {}
    for build, parts in agree.items():
        a = np.concatenate([p[0] for p in parts]).astype(bool)
        b = np.concatenate([p[1] for p in parts])
        judge_check[build] = {"n": int(len(a)), "agreement_with_F1>=0.5": float(np.mean(a == b)),
                              "kappa": kappa(a, b)}
    (out_dir / "summary.json").write_text(json.dumps({"rows": rows, "judge_vs_f1": judge_check},
                                                     indent=2))
    cols = ["build", "haystack", "condition", "arm", "n", "n_graded", "accuracy", "EM", "F1",
            "hit_rate", "accuracy_given_hit", "accuracy_given_miss", "audio_s_mean"]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else ("" if v is None else str(v))  # noqa: E731
    lines = ["\t".join(cols)] + ["\t".join(fmt(r.get(c)) for c in cols) for r in rows]
    (out_dir / "summary.tsv").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"  {r['build']:18s} {r['haystack']:6s} {r['condition']:12s} {r['arm']:12s} "
              f"acc {fmt(r['accuracy']):6s} n {r['n_graded']}"
              + (f"  hit {r['hit_rate']:.3f}" if r.get("hit_rate") is not None else ""))
    if judge_check:  # meaningful where references are short answers (Spoken-SQuAD)
        print("  judge vs F1>=0.5 (read it for short-answer builds):", judge_check)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--retrieval", help="stamp of the run_longaudio run (default: newest)")
    parser.add_argument("--resume", type=Path, help="an existing runs/<stamp>_rag directory")
    parser.add_argument("--stage", choices=["generate", "judge", "all"], default="all")
    parser.add_argument("--questions", type=int, help="override rag.questions_per_build")
    parser.add_argument("--device", help="cuda / mps / cpu (default: the best available)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.resume:
        out_dir = args.resume
        saved = json.loads((out_dir / "rag_config.json").read_text())
        stamp, cfg = saved["retrieval"], saved["config"]
    else:
        stamp = find_retrieval(args.retrieval)
        out_dir = REPO / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_rag"
        out_dir.mkdir(parents=True)
        manifest = current_manifest(run_id=out_dir.name, task="rag", retriever="-",
                                    config_hash="", seed=cfg["seed"], n_queries=0,
                                    n_documents=0)
        (out_dir / "rag_config.json").write_text(json.dumps(
            {"retrieval": stamp, "config": cfg, "provenance": asdict(manifest)}, indent=2))
    n = args.questions or cfg["rag"].get("questions_per_build", 300)
    trace = obs.start("run_rag")
    print(f"retrieval run {stamp} -> {out_dir}")
    items, ctx = build_items(cfg, stamp, n)

    from lsr.backends.embedders import default_device

    device = args.device or default_device()
    if args.stage in ("generate", "all"):
        generate(items, ctx, cfg, out_dir, device)
    if args.stage in ("judge", "all"):
        judge(ctx, cfg, out_dir, device)
        summarise(ctx, out_dir)
    trace.write(out_dir, stem=f"pipeline_{time.strftime('%Y%m%d-%H%M%S')}")
    print(f"\nsummary: {out_dir / 'summary.tsv'}")


if __name__ == "__main__":
    main()
