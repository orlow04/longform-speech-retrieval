# Stage 2 results: three encoders end to end, native vs. assembled

Box run of 2026-12-01 on the 4090, protocol and decision rule as fixed in
[PLAN.md](PLAN.md), "Stage 2". Retrieval: `runs/20261201-114248_*`. Generation
and grading: `runs/20261201-143025_rag`. Tarballs:
`results/stage2_{retrieval,rag}_20261201-113823.tar.gz`. Retrieval took 168 min,
including Whisper over 153 h of audio. Generation and grading took 153 min.
Every model was loaded frozen (the trace reads 0 trainable parameters in each).

Intervals are paired bootstrap 95% intervals on the same questions.

## Checks

- Embedder check, LibriSpeech dev-clean, 1,000 utterances, transcript →
  utterance, Hits@1: SENSE 1.000, LCO 1.000, Ovis 0.999–1.000 across its five
  input formats (`instruct_eos` chosen), CLASP 0.528.
- Measured sizes: LCO and Ovis thinkers 4.39 B each (unused vision tower
  included), SENSE 580.5 M plus bge-m3 567.8 M, Voxtral 4.68 B, Qwen2.5-7B
  7.62 B, Whisper large-v3-turbo 809 M, BGE-base 109.5 M.
- Builds: CORAAL-QA, 143 recordings, 93.1 h, 1,946 questions. Spoken-SQuAD dev,
  48 recordings, 35.3 h, 5,002 questions with sentence gold. SPIRAL, 25
  sessions, 24.7 h, 1,012 questions, all key sentences timed (median token F1
  1.0).

## Retrieval

![Retrieval at 30 min](figures/stage2_retrieval.png)

Hits@1 inside the question's haystack, at 5 min / 30 min / whole recording.
Haystacks hold 19 / 119 / about 200–240 windows.

| Arm | CORAAL (native) | Spoken-SQuAD (assembled) | SPIRAL (assembled) |
|---|---|---|---|
| random | 0.122 / 0.020 / 0.018 | 0.135 / 0.022 / 0.015 | 0.121 / 0.020 / 0.009 |
| BM25, gold text | 0.773 / 0.678 / 0.654 | 0.847 / 0.765 / 0.738 | 0.916 / 0.903 / 0.893 |
| BGE, gold text | 0.806 / 0.721 / 0.691 | 0.866 / 0.790 / 0.755 | 0.903 / 0.886 / 0.873 |
| BM25, Whisper text | 0.738 / 0.641 / 0.618 | 0.822 / 0.735 / 0.709 | 0.928 / 0.904 / 0.889 |
| BGE, Whisper text | 0.790 / 0.693 / 0.670 | 0.847 / 0.762 / 0.718 | 0.902 / 0.883 / 0.868 |
| SENSE (audio) | 0.744 / 0.609 / 0.582 | 0.855 / 0.749 / 0.718 | 0.945 / 0.921 / 0.905 |
| LCO (audio) | **0.844 / 0.772 / 0.741** | 0.852 / 0.754 / 0.710 | **0.951 / 0.942 / 0.928** |
| Ovis (audio) | 0.765 / 0.624 / 0.595 | 0.862 / 0.765 / 0.735 | 0.933 / 0.924 / 0.909 |

Questions per length: CORAAL 1,926 / 1,651 / 1,946; Spoken-SQuAD 4,972 / 4,115 /
5,002; SPIRAL 1,012 / 994 / 1,012. A question is dropped at a length its
recording does not reach.

1. **The encoders separate on native audio and bunch on assembled audio.** At
   30 min, CORAAL gives LCO − SENSE +0.163 [+0.137, +0.188] and LCO − Ovis
   +0.147 [+0.122, +0.173]. Spoken-SQuAD gives +0.005 [−0.009, +0.019] and
   −0.011 [−0.024, +0.002]. SPIRAL gives +0.021 and +0.018. Spoken-SQuAD would
   call the three encoders equal and slightly prefer Ovis; CORAAL puts LCO 15
   points ahead of both.
2. **Audio versus the Whisper cascade depends on the dataset.** At 30 min,
   against BGE on Whisper text:
   - CORAAL: SENSE −0.084 [−0.112, −0.058], Ovis −0.068 [−0.095, −0.042],
     LCO +0.079 [+0.055, +0.101]. LCO also beats BGE on the *gold* transcript,
     +0.051 [+0.028, +0.073].
   - Spoken-SQuAD: all three within 1.3 points of the cascade.
   - SPIRAL: all three ahead of it, by +0.037 to +0.058.
3. Caveat to (2): BGE-base has 109 M parameters and LCO's LLM has 3 B, so audio
   beating text here may be model size, not modality. The control is each
   embedder's own text side run over the window transcripts.

## End to end

![End to end at 30 min](figures/stage2_end_to_end.png)

Voxtral-Mini-3B answers; Qwen2.5-7B-Instruct judges. 300 questions per build,
the same questions in every condition. Accuracy at 5 min / 30 min; intervals
are about ±4–5 points.

| Condition | CORAAL | Spoken-SQuAD | SPIRAL |
|---|---|---|---|
| closed book (no audio) | 0.090 | **0.243** | 0.040 |
| oracle audio (gold window) | 0.773 | 0.863 | 0.787 |
| oracle text (gold transcript) | 0.810 | 0.853 | 0.783 |
| full audio (whole haystack, no retrieval) | 0.773 / 0.780 | 0.877 / 0.813 | 0.817 / 0.837 |
| RAG audio, random | 0.293 / 0.113 | 0.370 / 0.190 | 0.243 / 0.050 |
| RAG audio, BM25 gold text | 0.683 / 0.637 | 0.853 / 0.790 | 0.800 / 0.777 |
| RAG audio, BGE Whisper text | 0.727 / 0.697 | 0.857 / 0.817 | 0.783 / 0.773 |
| RAG audio, SENSE | 0.717 / 0.657 | 0.867 / 0.830 | 0.807 / 0.807 |
| RAG audio, LCO | 0.753 / 0.727 | 0.863 / 0.817 | 0.803 / 0.797 |
| RAG audio, Ovis | 0.720 / 0.637 | 0.860 / 0.817 | 0.790 / 0.790 |
| RAG text, BGE Whisper text | 0.720 / 0.703 | 0.830 / 0.773 | 0.780 / 0.750 |

1. **The retrieval gaps survive generation.** On CORAAL at 30 min, LCO beats
   SENSE by +0.070 [+0.027, +0.113] and Ovis by +0.090 [+0.047, +0.137]. LCO
   against the cascade, +0.030 [−0.007, +0.070], is not resolved at n = 300.
   On the assembled builds, the five real retrievers fall within 1–4 points.
2. **The arm differences are retrieval differences.** When the gold window is
   in the top 3, accuracy matches the oracle: 0.73–0.78 on CORAAL against
   0.773.
3. **At 30 min or less, putting the whole haystack in the prompt is at least as
   good as RAG.** Full audio minus the best RAG arm at 30 min:
   - CORAAL: +0.053 [+0.017, +0.090].
   - SPIRAL: +0.030 [−0.007, +0.067].
   - Spoken-SQuAD: −0.017 [−0.063, +0.030].

   On CORAAL, full audio equals the oracle. The only long-context loss is
   Spoken-SQuAD at 30 min: −0.050 [−0.097, −0.003] against the oracle.

   With a 40 min generator, RAG at these lengths saves audio (73 s heard instead
   of 1,800 s), not accuracy. Retrieval becomes necessary for accuracy only past
   the generator's window. That means whole recordings (CORAAL median 45 min,
   SPIRAL about 60 min) or archives, which this run did not generate on.
4. **SPIRAL's oracle is not a ceiling.** Full audio beats it at 30 min, +0.050
   [+0.010, +0.090]. The 30 s around the key sentence sometimes lacks what the
   question needs.
5. **Retrieved audio does at least as well as its transcript.** Voxtral given
   the windows' audio, minus Voxtral given their Whisper text: Spoken-SQuAD at
   30 min +0.044 [+0.003, +0.084]; the other cells are not significant.

## Decision rule

Fixed in PLAN.md before the run. A native dataset is needed if, at matched
length, an assembled build disagrees with CORAAL-QA on any criterion.

| Criterion | Spoken-SQuAD vs CORAAL | SPIRAL vs CORAAL |
|---|---|---|
| 1. Ranking of the six `rag_audio` arms (Kendall τ_b < 0.6) | τ 0.47 at 5 min, 0.54 at 30 min: **fires** | τ 0.20, 0.41: **fires** |
| 2. Length effect on Hits@1, 5 → 30 min, same questions | same sign, within 2× (LCO −0.096 vs −0.071; SENSE −0.106 vs −0.131; Ovis −0.098 vs −0.138): no | 5–14× smaller (−0.024, −0.010, −0.010 vs −0.131, −0.071, −0.138), disjoint intervals: **fires** |
| 3. Share of wrong answers whose top 3 held the gold window, at 30 min | 0.61 vs 0.63: no (5 min: 0.85 vs 0.79) | 0.84 vs 0.63, +21 points: **fires** |
| 4. Shortcut: closed book above 15% | 0.243 [0.197, 0.293]: **fires** | 0.040: no |

**The rule fires for both assembled builds, for different reasons.**

- **Criterion 1:** τ is low because the assembled builds hardly rank the arms at
  all. Their spread is 1–4 points, and only SPIRAL's 3.3 at 30 min clears zero.
  CORAAL separates the same arms by 7–9 points, with intervals excluding zero.
  The assembled builds don't rank the arms differently from CORAAL; they barely
  rank them. For a benchmark meant to choose an encoder, either is
  disqualifying.
- **Spoken-SQuAD:** the generator knows a quarter of the answers without audio
  (Wikipedia), and the encoders can't be told apart. Its length effect and
  error profile do match CORAAL. Its distractors are the same article's other
  paragraphs, related in topic like the rest of a conversation.
- **SPIRAL:** nothing leaks, but retrieval is nearly solved (0.93–0.95 at
  5 min), nearly flat with length, and the errors are generation errors. Its
  distractors are unrelated recordings, so the needle stands out.

**Caveat, as fixed in the plan:** CORAAL differs from both builds in speech
style (spontaneous, two speakers, African American Language, field recordings)
as well as in being native. The next run separates the two: CORAAL haystacks
whose distractor windows come from *other* CORAAL interviews, which keeps the
style and assembles the structure.

- If they behave like native CORAAL, style is what matters: a new dataset needs
  spontaneous speech, and assembling it may be acceptable.
- If they behave like the assembled builds, being native is what matters.

The window embeddings are cached on the box, so the retrieval half of this
costs minutes. It runs as stage 2b (PLAN.md, "Stage 2b"), together with the
judge fix and the model-size control: `scripts/run_stage2b_4090.sh`.

## Judge check

- **Agreement with SQuAD F1 ≥ 0.5:** Spoken-SQuAD 0.907 (κ 0.76), SPIRAL 0.868
  (κ 0.70).
- **CORAAL has no F1, so I audited it by hand.** I read every answer, across all
  19 conditions, for the 24 sampled CORAAL questions whose transcripts are on
  the Mac (`scratchpad/coraal_judge_audit.txt` in the session).
  - **Factoid answers:** graded sensibly, with one lenient call: "Go out" for
    "go to the bars".
  - **Surface form:** in one case it changed the verdict: "liberal arts
    program" got p 0.10–0.22, "A liberal arts program" got 0.68.
  - **Yes/no questions are not graded reliably.** 32 of the 300 CORAAL questions
    (11%) are yes/no:
    - a bare "no" was judged correct 40% of the time, a bare "yes" 64%;
    - a "Yes" that contradicts the reference was graded correct, and a correct
      "No" was graded wrong;
    - 10 of CORAAL's 27 closed-book hits are yes/no questions.
- **Without the yes/no questions, every reading above holds.** On CORAAL at
  30 min, LCO − Ovis becomes +0.108 [+0.060, +0.157], closed book 0.063, and
  criterion 3 0.59 against SPIRAL's 0.84.
- **Fix before the next generation run:** don't ask for "yes"/"no" as the
  verdict tokens on yes/no questions (use labels such as A/B), or have the judge
  state the reference answer first. Re-grading takes about 25 min, since the
  answers are cached.

## Run notes

- 17,100 answers and 16,192 judge calls. 908 abstentions ("unknown") were
  graded wrong by rule.
- One CUDA out-of-memory warning during judging, on a 1.7 GB allocation for
  long CORAAL prompts. PyTorch freed its cache and continued, and every answer
  was graded. If it repeats, lower the judge batch for long references.
