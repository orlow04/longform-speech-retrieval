# Stage 2: SENSE, LCO and Ovis end to end, on native vs. assembled long audio

Box run 2026-12-01 (RTX 4090, 5.4 h). Every model is a released checkpoint, run frozen: nothing was trained.

## Questions

1. Do the three published long-audio retrievers (SENSE, LCO-Embedding-Omni-3B, Ovis-Omni-Embedding-3B) find the right part of a long recording, and does that carry through to the answer?
2. Can datasets built by joining short clips stand in for natively long recordings?

## Answers

- **LCO is the best retriever.** It is the only one of the three that beats a Whisper-transcript baseline on real recordings.
- **Joined datasets are not a valid stand-in.** The decision rule we fixed before the run fires for both. On real interviews the three encoders differ by up to 16 points; on joined datasets they are within 2.
- **Still open:** CORAAL is both native *and* spontaneous conversation. The next run separates the two.

## Setup

- **Task, identical for every dataset:** find the 30 s window that answers a question inside a 5 or 30 min stretch of the question's own recording, then answer from what was found.
- **Data:**
  - CORAAL-QA: real sociolinguistic interviews. 143 recordings, 93 h, 1,946 questions. **Native.**
  - Spoken-SQuAD: TTS sentences joined in article order. 48 recordings, 35 h, 5,002 questions. **Assembled.**
  - SPIRAL: TTS lectures, conversations and meetings, joined in shuffled order. 25 sessions, 25 h, 1,012 questions. **Assembled.**
- **Retrievers:** SENSE, LCO and Ovis on the audio. BM25 and BGE on the gold transcript and on a Whisper transcript. Random.
- **Generator:** Voxtral-Mini-3B. It gets no audio, the gold window, the top 3 retrieved windows, or the whole stretch. 300 questions per dataset, the same questions in every condition.
- **Grader:** Qwen2.5-7B-Instruct, comparing against the reference answer (for CORAAL, the transcript of the labelled span).

## Retrieval

*[Figure 1: drag in docs/figures/stage2_retrieval.png]*

Hits@1 (%), 5 min → 30 min stretch:

| Retriever | CORAAL (native) | Spoken-SQuAD | SPIRAL |
|---|---|---|---|
| LCO (audio) | 84.4 → 77.2 | 85.2 → 75.4 | 95.1 → 94.2 |
| Ovis (audio) | 76.5 → 62.4 | 86.2 → 76.5 | 93.3 → 92.4 |
| SENSE (audio) | 74.4 → 60.9 | 85.5 → 74.9 | 94.5 → 92.1 |
| BGE on Whisper transcript | 79.0 → 69.3 | 84.7 → 76.2 | 90.2 → 88.3 |
| BGE on gold transcript | 80.6 → 72.1 | 86.6 → 79.0 | 90.3 → 88.6 |
| BM25 on gold transcript | 77.3 → 67.8 | 84.7 → 76.5 | 91.6 → 90.3 |
| Random | 12.2 → 2.0 | 13.5 → 2.2 | 12.1 → 2.0 |

- **Real interviews separate the encoders.** At 30 min, LCO leads SENSE by 16.3 points and Ovis by 14.7. On Spoken-SQuAD the three are within 1.6 points and would look interchangeable.
- **On CORAAL, SENSE and Ovis lose to the transcript baseline** (Whisper, then BGE on the text): −8.4 and −6.8 points. LCO beats it by +7.9, and even beats BGE on the human transcript, by +5.1.
- Each CORAAL difference above has a paired 95% interval that excludes zero.

## End to end

*[Figure 2: drag in docs/figures/stage2_end_to_end.png]*

Answer accuracy (%), 5 min / 30 min stretch, 300 questions per dataset (±5 points):

| Condition | CORAAL (native) | Spoken-SQuAD | SPIRAL |
|---|---|---|---|
| Closed book (no audio) | 9.0 | 24.3 | 4.0 |
| Oracle: gold 30 s window | 77.3 | 86.3 | 78.7 |
| RAG · LCO | 75.3 / 72.7 | 86.3 / 81.7 | 80.3 / 79.7 |
| RAG · Ovis | 72.0 / 63.7 | 86.0 / 81.7 | 79.0 / 79.0 |
| RAG · SENSE | 71.7 / 65.7 | 86.7 / 83.0 | 80.7 / 80.7 |
| RAG · BGE on Whisper transcript | 72.7 / 69.7 | 85.7 / 81.7 | 78.3 / 77.3 |
| RAG · BM25 on gold transcript | 68.3 / 63.7 | 85.3 / 79.0 | 80.0 / 77.7 |
| Whole stretch in the prompt | 77.3 / 78.0 | 87.7 / 81.3 | 81.7 / 83.7 |

- **The retrieval gap carries into the answers.** On CORAAL at 30 min, RAG with LCO beats SENSE by 7.0 points and Ovis by 9.0. On the joined datasets, all retrievers land within 1–4 points.
- **When retrieval finds the right window, the answer is as good as with the gold window.** The differences between retrievers are retrieval differences.
- **Up to 30 min, giving Voxtral the whole stretch is as good as RAG or better** (CORAAL: +5.3 points over RAG with LCO). At these lengths, retrieval saves audio (73 s heard instead of 1,800 s), not accuracy. It only becomes necessary past Voxtral's 40-minute limit. So the benchmark needs recordings longer than that, or many recordings.
- **Spoken-SQuAD leaks:** Voxtral answers 24% of its questions with no audio at all (Wikipedia facts).

## Decision rule (fixed before the run)

A native dataset is needed if a joined dataset disagrees with CORAAL on any criterion. ✗ = disagrees, so the rule fires.

| Criterion | Spoken-SQuAD | SPIRAL |
|---|---|---|
| 1. Ranks the six RAG retrievers like CORAAL (Kendall τ ≥ 0.6) | ✗ τ 0.47–0.54: it barely ranks them | ✗ τ 0.20–0.41 |
| 2. Same effect of going from 5 to 30 min | ✓ | ✗ drop 5–14× smaller |
| 3. Same share of errors made with the right window retrieved (30 min) | ✓ 61% vs 63% | ✗ 84% vs 63% |
| 4. No shortcut (closed book ≤ 15%) | ✗ 24% | ✓ 4% |

**The rule fires for both, for different reasons:**
- **Spoken-SQuAD** leaks answers and can't tell the encoders apart.
- **SPIRAL** is too easy. Its filler comes from unrelated recordings, so the right passage stands out, and length barely hurts retrieval.

## Caveats

- **Native or style?** CORAAL differs from both joined datasets in being native *and* in speech style: spontaneous two-person conversation, African American Language and field recordings, against TTS. This run can't separate the two.
- **The grader is unreliable on yes/no questions.** They are 11% of the CORAAL sample: a bare "no" was marked correct 40% of the time, a bare "yes" 64%. Without these questions, every conclusion holds.
- **"LCO beats the transcript baseline" may be model size:** BGE has 109 M parameters, LCO's language model 3 B.
- **Sample size:** with 300 questions per dataset, end-to-end differences under about 5 points are not resolved.

## Next

1. **Native or style:** CORAAL stretches whose filler comes from *other* CORAAL interviews, which keeps the speech style and copies the joined structure. Takes minutes on the box, since the embeddings are cached.
2. **Grader:** fix it for yes/no questions and regrade (about 25 min).
3. **Model-size control:** run LCO's and Ovis's own text side over the window transcripts.
4. **Generation past 40 minutes:** whole recordings longer than Voxtral's limit, with retrieval only.

Full tables, intervals and checks: `docs/STAGE2.md` in the repo.
