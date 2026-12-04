import json
from pathlib import Path

import numpy as np
import pytest

from lsr.audio import write_wav
from lsr.backends.asr import Chunk
from lsr.backends.embedders import (
    LCO_FORMAT,
    OVIS_FORMATS,
    QwenOmniEmbedder,
    batches_by_budget,
    last_token_index,
    spec_hash,
)
from lsr.longaudio import FixedWindowSegmenter
from lsr.longaudio.align import align_sentence, align_sentences
from lsr.longaudio.haystack import (
    Haystacks,
    build_haystacks,
    choose_crop,
    query_rng,
    rank_in_haystacks,
)
from lsr.rag import exact_match, f1, is_abstention, merge_spans, normalize_answer
from lsr.rag.generate import build_prompt
from lsr.rag.judge import judge_prompt
from lsr.tasks import variants
from lsr.tasks.longform import LongAudioTask, annotate_questions, read_jsonl, write_jsonl
from lsr.tasks.spiral import _choices


def _build(tmp: Path, duration: float, questions: list[dict]) -> Path:
    """A one-recording long-audio build; the audio is a stub (durations come from the json)."""
    write_wav(tmp / "a.wav", np.zeros(100, dtype=np.float32), 1000)
    write_jsonl(tmp / "recordings.jsonl", [{"recording_id": "r", "audio": "a.wav",
                                            "duration_s": duration, "kind": "native"}])
    write_jsonl(tmp / "questions.jsonl", questions)
    return tmp


# --- haystacks ---------------------------------------------------------------------


def test_crop_is_on_the_grid_and_holds_gold_and_a_relevant_window():
    rng = np.random.default_rng(0)
    for _ in range(200):
        g0 = rng.uniform(0, 3500)
        gold = (g0, g0 + 8)
        relevant = [(s, s + 30) for s in np.arange(0, 3600, 15)
                    if min(s + 30, gold[1]) - max(s, gold[0]) >= 2]
        crop = choose_crop(gold, relevant, 3600, 300, 15, rng)
        assert crop is not None
        c0, c1 = crop
        assert c1 - c0 == 300 and c0 % 15 == 0 and 0 <= c0 and c1 <= 3600
        assert c0 <= gold[0] and gold[1] <= c1
        assert any(c0 <= s and e <= c1 for s, e in relevant)


def test_no_crop_when_the_recording_is_too_short():
    assert choose_crop((10, 18), [(0, 30)], 200, 300, 15, np.random.default_rng(0)) is None


def test_crop_draw_depends_only_on_seed_and_key():
    a = query_rng(0, "q1|300").integers(1 << 30)
    assert a == query_rng(0, "q1|300").integers(1 << 30)
    assert a != query_rng(1, "q1|300").integers(1 << 30)


def test_haystack_ranks_only_windows_inside_the_crop(tmp_path):
    _build(tmp_path, 900, [{"query_id": "q", "recording_id": "r", "text": "x",
                            "gold_start_s": 400, "gold_end_s": 410}])
    task = LongAudioTask(tmp_path, FixedWindowSegmenter(30, 15), min_overlap_s=2)
    dids = [d.id for d in task.documents()]
    hay = build_haystacks(task, dids, 300, seed=0, hop=15)
    c0, c1 = hay.crop["q"]
    starts = {d.id: d.start_s for d in task.documents()}
    assert all(c0 <= starts[dids[j]] and starts[dids[j]] + 30 <= c1 for j in hay.cols["q"])
    # every window outside the crop scores higher than the gold: rank must ignore them
    scores = np.ones((1, len(dids)))
    rel = task.qrels()["q"]
    for j, d in enumerate(dids):
        if d in rel:
            scores[0, j] = 0.5
        elif j in set(hay.cols["q"].tolist()):
            scores[0, j] = 0.0
    kept, ranks, topk = rank_in_haystacks(scores, ["q"], dids, task.qrels(), hay, k=3)
    assert kept == ["q"] and ranks.tolist() == [1] and topk[0][0] in rel
    full = build_haystacks(task, dids, None, seed=0, hop=15)
    assert rank_in_haystacks(scores, ["q"], dids, task.qrels(), full)[1][0] > 1


def test_haystack_ties_are_pessimistic_and_topk_is_ordered():
    hay = Haystacks(None, {"q": (0, 1)}, {"q": np.array([0, 1, 2, 3])})
    scores = np.array([[0.2, 0.9, 0.9, 0.1]])
    kept, ranks, topk = rank_in_haystacks(scores, ["q"], ["a", "b", "c", "d"], {"q": {"b"}}, hay)
    assert ranks.tolist() == [2] and topk[0] == ["b", "c", "a", "d"]


# --- answers -----------------------------------------------------------------------


def test_squad_answer_scoring():
    assert normalize_answer("The  Denver Broncos!") == "denver broncos"
    assert exact_match("Denver Broncos", ["the Denver Broncos", "Broncos"]) == 1.0
    assert f1("the Broncos of Denver", ["Denver Broncos"]) == pytest.approx(0.8)
    assert f1("Carolina", ["Denver Broncos"]) == 0.0


def test_abstentions():
    for a in ["unknown", "Unknown.", "", "I don't know", "The audio does not say."]:
        assert is_abstention(a), a
    for a in ["Denver", "Arlington, Virginia"]:
        assert not is_abstention(a)


def test_merge_spans():
    assert merge_spans([(30, 60), (0, 30), (45, 75), (100, 130)]) == [(0, 75), (100, 130)]


def test_prompts_carry_their_context():
    assert "unknown" in build_prompt("Who?") and "Question: Who?" in build_prompt("Who?")
    assert "2 audio excerpts" in build_prompt("Who?", n_audio=2)
    assert '"""\nsome text\n"""' in build_prompt("Who?", text="some text")
    p = judge_prompt("Who?", "Ann", references=["Ann", "Anne"])
    assert "Ann | Anne" in p and "Candidate answer: Ann" in p
    assert "Transcript of the part" in judge_prompt("Who?", "Ann", evidence="it was Ann")
    with pytest.raises(ValueError):
        judge_prompt("Who?", "Ann")


def test_spiral_choices_lose_their_letters():
    out = _choices({"choices": ["A. one", "B. two"], "correct_answer": "B. two"})
    assert out == {"choices": ["one", "two"], "answer": "two"}


def test_annotate_questions_adds_only_missing_fields(tmp_path):
    write_jsonl(tmp_path / "questions.jsonl", [{"query_id": "a", "answers": ["x"]},
                                               {"query_id": "b"}])
    n = annotate_questions(tmp_path, {"a": {"answers": ["y"]}, "b": {"answers": ["z"]}})
    rows = read_jsonl(tmp_path / "questions.jsonl")
    assert n == 1 and rows[0]["answers"] == ["x"] and rows[1]["answers"] == ["z"]


# --- alignment ---------------------------------------------------------------------


CHUNKS = [Chunk(0, 4, "Welcome to the lecture."), Chunk(4, 9, "Today we talk about"),
          Chunk(9, 13, "reverse brainstorming in threat analysis."), Chunk(13, 20, "Next topic."),
          Chunk(95, 99, "reverse brainstorming in threat analysis.")]


def test_align_finds_the_run_of_chunks_inside_the_span():
    s, e, score = align_sentence("Today we talk about reverse brainstorming in threat analysis.",
                                 CHUNKS, 0, 90)
    assert (s, e) == (4, 13) and score == pytest.approx(1.0)
    s, e, _ = align_sentence("reverse brainstorming in threat analysis", CHUNKS, 0, 90)
    assert (s, e) == (9, 13)                     # the shorter run wins a tie
    assert align_sentence("anything", CHUNKS, 200, 300) is None


def test_asr_aligned_build_narrows_gold_and_keeps_paths(tmp_path):
    src = _build(tmp_path / "src", 100, [
        {"query_id": "q", "recording_id": "r", "text": "x", "gold_unit": "recording",
         "key_sentence": "reverse brainstorming in threat analysis",
         "gold_start_s": 0, "gold_end_s": 90},
        {"query_id": "p", "recording_id": "r", "text": "y", "gold_unit": "recording",
         "key_sentence": "nothing like it at all", "gold_start_s": 0, "gold_end_s": 90}])
    counts = variants.asr_aligned(src, tmp_path / "out", {"r": CHUNKS}, min_f1=0.6)
    q, p = read_jsonl(tmp_path / "out" / "questions.jsonl")
    assert counts["aligned"] == 1
    assert (q["gold_start_s"], q["gold_end_s"], q["gold_unit"]) == (9, 13, "sentence")
    assert q["recording_span"] == [0, 90] and p["gold_unit"] == "recording"
    rec = read_jsonl(tmp_path / "out" / "recordings.jsonl")[0]
    assert (tmp_path / "out" / rec["audio"]).resolve() == (src / "a.wav").resolve()


# --- embedder plumbing (no models) -------------------------------------------------


def test_batches_by_budget_sorts_and_caps():
    batches = batches_by_budget([5, 1, 9, 3, 30], budget=10, max_items=2)
    assert [i for b in batches for i in b] == [1, 3, 0, 2, 4]
    assert all(len(b) <= 2 for b in batches) and [4] in batches


def test_last_token_index_handles_both_paddings():
    assert last_token_index(np.array([[0, 1, 1], [1, 1, 1]])).tolist() == [2, 2]
    assert last_token_index(np.array([[1, 1, 0], [1, 1, 1]])).tolist() == [1, 2]


class _FakeProcessor:
    """Renders messages the way Qwen's template does, minus the special tokens."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        out = []
        if messages[0]["role"] != "system":
            out.append("SYS:You are a helpful assistant.")
        for m in messages:
            c = m["content"]
            if not isinstance(c, str):
                c = "".join("<AUDIO>" if x["type"] == "audio" else x["text"] for x in c)
            out.append(f"{m['role'].upper()}:{c}")
        return "|".join(out) + ("|ASSISTANT:" if add_generation_prompt else "")


def _omni(fmt):
    emb = object.__new__(QwenOmniEmbedder)
    emb.fmt, emb.processor = fmt, _FakeProcessor()
    return emb


def test_lco_prompts_match_its_released_template():
    emb, sys_ = _omni(LCO_FORMAT), "SYS:You are a helpful assistant.|"
    assert emb.text_prompt("why?") == (
        sys_ + "USER:why?\nSummarize the above text in one word:|ASSISTANT:")
    assert emb.audio_prompt() == (
        sys_ + "USER:<AUDIO>\nSummarize the above audio in one word:|ASSISTANT:")


def test_ovis_formats_place_the_instruction():
    instr = OVIS_FORMATS["instruct"].query_instruction
    assert _omni(OVIS_FORMATS["instruct"]).text_prompt("why?").endswith(
        f"USER:{instr}\nwhy?|ASSISTANT:")
    sys_prompt = _omni(OVIS_FORMATS["instruct_system"]).text_prompt("why?")
    assert sys_prompt.startswith(f"SYSTEM:{instr}|USER:why?")
    assert _omni(OVIS_FORMATS["instruct"]).text_prompt("why?", as_query=False).endswith(
        "USER:why?|ASSISTANT:")
    assert _omni(OVIS_FORMATS["plain_eos"]).audio_prompt().endswith("<|endoftext|>")


def test_spec_hash_tracks_what_changes_vectors():
    a = {"kind": "qwen_omni", "preset": "ovis", "format": "instruct"}
    assert spec_hash(a) == spec_hash({**a, "device": "cuda", "batch_s": 60})
    assert spec_hash(a) != spec_hash({**a, "format": "plain"})


def test_configs_name_only_known_arms():
    import yaml

    builtin = {"random", "cue_only", "bm25_clean", "dense_clean", "bm25_asr", "dense_asr"}
    for name in ("stage2.yaml", "stage2_4090.yaml", "stage2b_4090.yaml"):
        cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / name).read_text())
        text_side = {f"{e}_text_{k}" for e in cfg["embedders"] for k in ("clean", "asr")}
        assert set(cfg["arms"]) <= builtin | set(cfg["embedders"]) | text_side, name
        rag = cfg["rag"]
        assert set(rag["rag_arms"]) | set(rag["text_arms"]) <= set(cfg["arms"]), name
        json.dumps(cfg)  # plain data only


def test_align_sentences_is_monotonic_and_marks_misses():
    spans = align_sentences(["Welcome to the lecture.", "zzz qqq", "Today we talk about",
                             "reverse brainstorming in threat analysis."], CHUNKS, 0, 90)
    assert [(a, b) for a, b, _ in spans] == [(0, 4), (4, 4), (4, 9), (9, 13)]
    assert spans[1][2] < 0.3 and spans[3][2] == pytest.approx(1.0)


# --- observability -----------------------------------------------------------------


def test_trace_records_frozen_models_and_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    from lsr import obs

    trace = obs.start("test", quiet=True)
    lin = torch.nn.Linear(4, 3)
    assert obs.count_params(lin) == (15, 15)
    trace.model("toy", obs.freeze(lin), model_id="toy/linear", arch="Linear 4 -> 3")
    assert trace.models[0]["params"] == 15 and trace.models[0]["trainable"] == 0
    x = np.eye(3, dtype=np.float32)
    row = trace.step("embed", "toy", "3 inputs", x, op="identity")
    assert row["output"]["shape"] == [3, 3] and row["output"]["norm_mean"] == pytest.approx(1)
    assert row["output"]["mean_pairwise_cos"] == pytest.approx(0)
    trace.datum("toy data", items=3)
    md = trace.write(tmp_path)
    data = json.loads((tmp_path / "pipeline.json").read_text())
    assert data["all_frozen"] and "| toy | toy/linear |" in md.read_text()
    assert obs.current() is trace


# --- stage 2b: assembled control, modality control, judge v2 ---------------------------


def _multi_build(tmp: Path, recordings: dict[str, float], questions: list[dict]) -> Path:
    write_wav(tmp / "a.wav", np.zeros(100, dtype=np.float32), 1000)
    write_jsonl(tmp / "recordings.jsonl", [{"recording_id": r, "audio": "a.wav",
                                            "duration_s": d, "kind": "native"}
                                           for r, d in recordings.items()])
    write_jsonl(tmp / "questions.jsonl", questions)
    return tmp


def test_cross_haystack_keeps_native_counts_and_fills_from_other_speakers(tmp_path):
    from lsr.longaudio.haystack import build_cross_haystacks, speaker_of

    recs = {"X_se0_ag1_f_01_1": 900, "X_se0_ag1_f_01_2": 900,  # one speaker, two parts
            "X_se0_ag1_m_02_1": 900, "X_se0_ag1_m_03_1": 600, "X_se0_ag1_f_04_1": 120}
    _multi_build(tmp_path, recs, [
        {"query_id": "q", "recording_id": "X_se0_ag1_f_01_1", "text": "x",
         "gold_start_s": 400, "gold_end_s": 410},
        {"query_id": "short", "recording_id": "X_se0_ag1_f_04_1", "text": "y",
         "gold_start_s": 40, "gold_end_s": 50}])
    task = LongAudioTask(tmp_path, FixedWindowSegmenter(30, 15), min_overlap_s=2)
    docs = list(task.documents())
    dids = [d.id for d in docs]
    native = build_haystacks(task, dids, 300, seed=0, hop=15)
    cross = build_cross_haystacks(task, dids, 300, seed=0, hop=15)
    assert set(cross.cols) == set(native.cols) == {"q"}  # 'short' has no 300 s crop
    assert len(cross.cols["q"]) == len(native.cols["q"]) == 19 and cross.filler == "other"
    cols = cross.cols["q"].tolist()
    assert len(set(cols)) == len(cols)
    own = [j for j in cols if task.document_group[dids[j]] == "X_se0_ag1_f_01_1"]
    b0, b1 = cross.crop["q"]
    assert len(own) >= 5 and all(b0 <= docs[j].start_s and docs[j].end_s <= b1 for j in own)
    assert task.qrels()["q"] & {dids[j] for j in own}
    others = {task.document_group[dids[j]] for j in cols} - {"X_se0_ag1_f_01_1"}
    assert others and all(speaker_of(r) != "X_se0_ag1_f_01" for r in others)
    # the pieces are the haystack in playback order, window for window
    unrolled = [j for r, s, e in cross.pieces["q"] for j, d in enumerate(docs)
                if task.document_group[d.id] == r and s <= d.start_s and d.end_s <= e]
    assert unrolled == cols
    again = build_cross_haystacks(task, dids, 300, seed=0, hop=15)
    assert again.pieces == cross.pieces
    scores = np.zeros((1, len(dids)))
    scores[0, own[0]] = 1.0
    kept, ranks, _ = rank_in_haystacks(scores, ["q"], dids, task.qrels(), cross)
    assert kept == ["q"] and ranks[0] >= 1


def test_merge_pieces_follows_the_joined_order():
    from lsr.rag.scoring import merge_pieces

    pieces = [("b", 100, 190), ("a", 30, 120), ("c", 0, 90)]
    got = merge_pieces([("c", 0, 30), ("a", 45, 75), ("a", 30, 60)], pieces)
    assert got == [("a", 30, 75), ("c", 0, 30)]
    with pytest.raises(ValueError):
        merge_pieces([("a", 0, 30)], pieces)


def test_text_side_arms_parse_against_the_embedders():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from run_longaudio import text_arm

    emb = {"lco": {}, "sense": {}}
    assert text_arm("lco_text_asr", emb) == ("lco", "asr")
    assert text_arm("sense_text_clean", emb) == ("sense", "clean")
    assert text_arm("ovis_text_asr", emb) is None and text_arm("dense_asr", emb) is None


def test_judge_v2_does_not_vote_with_answer_words():
    from lsr.rag.judge import VERDICTS

    v1 = judge_prompt("Did she?", "No", evidence="She never did.")
    v2 = judge_prompt("Did she?", "No", evidence="She never did.", version="v2")
    assert v1.endswith("yes or no.") and v2.endswith("correct or incorrect.")
    assert 'Candidate answer: "No"' in v2 and "same side" in v2
    pos, neg = VERDICTS["v2"]
    assert not {w.strip().lower() for w in pos + neg} & {"yes", "no"}
    with pytest.raises(ValueError):
        judge_prompt("q", "a", ["r"], version="v3")
