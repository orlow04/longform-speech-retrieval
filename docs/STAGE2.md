# Stage 2 results: three encoders end to end, native vs. assembled

Box run of 2026-12-01 on the 4090, protocol and decision rule as fixed in
[PLAN.md](PLAN.md), "Stage 2". Retrieval: `runs/20261201-114248_*`. Generation
and grading: `runs/20261201-143025_rag`. Tarballs:
`results/stage2_{retrieval,rag}_20261201-113823.tar.gz`. Retrieval took 168 min,
including Whisper over 153 h of audio. Generation and grading took 153 min.
Every model was loaded frozen (the trace reads 0 trainable parameters in each).
The three questions this run left open are answered by stage 2b, in the last
section.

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
| LCO (audio) | **0.844 / 0.772 / 0.740** | 0.852 / 0.754 / 0.710 | **0.951 / 0.942 / 0.928** |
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
   beating text here may be model size, not modality. **Stage 2b: it is model
   size.** LCO's own text side, on the gold transcript, does as well as LCO on
   audio, and every embedder's text side beats BGE-base on CORAAL.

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
as well as in being native. Stage 2b separated the two with CORAAL haystacks
whose distractor windows come from *other* CORAAL interviews, which keeps the
style and assembles the structure. **They behave like native CORAAL, so style is
what matters:** a new dataset needs spontaneous speech, and assembling it may be
acceptable. Details in "Stage 2b" below.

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
- **The fix tried in stage 2b (prompt v2, "correct"/"incorrect") made CORAAL
  worse and left yes/no as it was, so v1 stays the reported grader.** Every
  end-to-end number above is v1. The fix that remains is reference answers for
  CORAAL's sampled questions. Details in "Stage 2b" below.

## Run notes

- 17,100 answers and 16,192 judge calls. 908 abstentions ("unknown") were
  graded wrong by rule.
- One CUDA out-of-memory warning during judging, on a 1.7 GB allocation for
  long CORAAL prompts. PyTorch freed its cache and continued, and every answer
  was graded. If it repeats, lower the judge batch for long references.

## Stage 2b: the three open questions (box run 2026-12-03)

Protocol as fixed in [PLAN.md](PLAN.md), "Stage 2b". Retrieval:
`runs/20261203-230023_*`, re-scored from stage 2's cached vectors; native
CORAAL ranks are identical to stage 2's, question by question. Generation and
grading: `runs/20261203-233427_rag`. Stage 2's answers regraded with prompt v2:
`runs/20261201-143025_rag/grades_v2.jsonl`. Tarball:
`results/stage2b_20261203-230021.tar.gz`. 60 min on the 4090; no audio was
embedded again.

### Native or style? Style

Joined CORAAL keeps CORAAL's speech and questions but assembles the structure.
Each haystack is the 90 s block of the question's own interview that holds the
gold, plus 90 s blocks from other speakers' interviews, with as many windows as
the native crop (19 at 5 min, 119 at 30 min).

Hits@1 at 5 min / 30 min / whole recording:

| Arm | CORAAL native | CORAAL joined |
|---|---|---|
| random | 0.122 / 0.020 / 0.018 | 0.110 / 0.018 / 0.015 |
| BM25, gold text | 0.773 / 0.678 / 0.654 | 0.821 / 0.729 / 0.688 |
| BGE, gold text | 0.806 / 0.721 / 0.691 | 0.868 / 0.760 / 0.712 |
| BM25, Whisper text | 0.738 / 0.641 / 0.618 | 0.789 / 0.688 / 0.658 |
| BGE, Whisper text | 0.790 / 0.693 / 0.670 | 0.840 / 0.727 / 0.686 |
| SENSE (audio) | 0.744 / 0.609 / 0.582 | 0.808 / 0.649 / 0.594 |
| LCO (audio) | **0.844 / 0.772 / 0.740** | **0.899 / 0.815 / 0.767** |
| Ovis (audio) | 0.765 / 0.624 / 0.595 | 0.800 / 0.658 / 0.618 |

Questions per length: 1,926 / 1,651 / 1,946 native and 1,926 / 1,651 / 1,943
joined. For 3 questions, the other speakers' audio could not fill a
whole-recording haystack.

1. **Joined CORAAL is a little easier.** Every arm gains 3.4–6.5 points of
   Hits@1 at 5 and 30 min, with paired intervals excluding zero, and 1–3.5
   points on whole recordings. Other people's interviews are easier to tell
   apart from the answer than the same conversation's other minutes.
2. **It separates and ranks the encoders like native CORAAL.**
   - At 30 min, LCO leads SENSE by +0.166 [+0.142, +0.190] and Ovis by +0.156
     [+0.133, +0.180]. Native: +0.163 and +0.147.
   - The six arms' Hits@1 rank as on native CORAAL: Kendall τ_b 0.87 at both
     lengths. Spoken-SQuAD gives 0.14 and 0.28, SPIRAL 0.20 and 0.33.
   - The length effect, 5 → 30 min, is as steep: SENSE −0.157 (native −0.131),
     LCO −0.083 (−0.071), Ovis −0.142 (−0.138). SPIRAL's is 5–14× smaller.
3. **End to end, joined and native agree.** The table is graded with prompt v2
   on both sides, since 2b graded only with v2 (see "Grader v2" below).

   | Condition (accuracy, 5 min / 30 min) | CORAAL native | CORAAL joined |
   |---|---|---|
   | full audio (whole haystack) | 0.697 / 0.717 | 0.727 / 0.693 |
   | RAG audio, LCO | 0.700 / 0.680 | 0.713 / 0.693 |
   | RAG audio, Ovis | 0.653 / 0.570 | 0.690 / 0.627 |
   | RAG audio, SENSE | 0.663 / 0.593 | 0.677 / 0.587 |
   | RAG audio, BGE Whisper text | 0.657 / 0.630 | 0.697 / 0.617 |
   | RAG audio, BM25 gold text | 0.650 / 0.593 | 0.653 / 0.577 |
   | RAG audio, random | 0.277 / 0.097 | 0.243 / 0.053 |
   | RAG text, BGE Whisper text | 0.657 / 0.633 | 0.670 / 0.620 |

   Every real retriever and full audio stay within 4 points of native, except
   Ovis at 30 min, +0.057 [+0.013, +0.100]. LCO's lead holds at 30 min:
   +0.107 [+0.060, +0.157] over SENSE, +0.067 [+0.030, +0.107] over Ovis, and
   +0.077 [+0.037, +0.120] over the cascade. Joined full audio is a little
   longer (5.7 and 36 min), since 90 s blocks don't share windows.

Decision rule, joined CORAAL against CORAAL (prompt v2 on both sides):

| Criterion | Joined CORAAL vs CORAAL |
|---|---|
| 1. Ranking of the six `rag_audio` arms (Kendall τ_b < 0.6) | τ 0.73 at 5 min: no. τ 0.55 at 30 min: **fires, narrowly**. LCO is the best arm at both lengths |
| 2. Length effect on Hits@1, 5 → 30 min | same sign, within 1.2×: no |
| 3. Share of wrong answers whose top 3 held the gold window | 0.86 vs 0.82 at 5 min, 0.66 vs 0.67 at 30 min: no |
| 4. Shortcuts | same questions, so the same closed book; BM25 trails the best audio arm by 8.6 points vs 9.4: no |

By the letter of the rule, criterion 1 fires at 30 min. The cause is one arm:
Ovis moves up 5.7 points, among five arms within 12 points of each other. With
six arms, one swapped pair moves τ by 0.13, and the retrieval ranking
underneath agrees at 0.87. Spoken-SQuAD and SPIRAL fail on several criteria;
joined CORAAL fails narrowly on one.

**Reading.** What separated CORAAL from the assembled builds in stage 2 is the
speech, not the recordings being native. A benchmark assembled from
spontaneous speech ranks the encoders like a native one does; one assembled
from TTS read speech doesn't. Native filler adds 3–6 points of difficulty
without changing the conclusions. For the dataset question: a new dataset needs
spontaneous speech; whether its long recordings are native matters less.

Caveats:

- The joined haystacks keep 90 s of the question's own interview around the
  gold, so the nearest distractors are still from the same conversation.
- One corpus of spontaneous speech: CORAAL's interviews, in African American
  Language, recorded in the field.
- No window straddles two blocks. A real joined file would have a few.

### Model size? Yes: with the model held fixed, audio doesn't beat text

![Audio vs. the same model's text side](figures/stage2b_audio_vs_text.png)

Each embedder's text tower on the windows' transcripts (document side), with
the same question vectors as its audio arm. Hits@1 at 30 min:

| Arm | CORAAL native | CORAAL joined | Spoken-SQuAD | SPIRAL |
|---|---|---|---|---|
| SENSE, audio | 0.609 | 0.649 | 0.749 | 0.921 |
| SENSE's text side (bge-m3), gold transcript | 0.764 | 0.812 | 0.783 | 0.904 |
| SENSE's text side, Whisper transcript | 0.729 | 0.785 | 0.757 | 0.921 |
| LCO, audio | 0.772 | 0.815 | 0.754 | 0.942 |
| LCO's text side, gold transcript | 0.785 | 0.815 | 0.771 | 0.929 |
| LCO's text side, Whisper transcript | 0.750 | 0.793 | 0.741 | 0.937 |
| Ovis, audio | 0.624 | 0.658 | 0.765 | 0.924 |
| Ovis's text side, gold transcript | 0.815 | 0.853 | 0.772 | 0.909 |
| Ovis's text side, Whisper transcript | 0.783 | 0.818 | 0.756 | 0.922 |
| BGE-base, gold transcript | 0.721 | 0.760 | 0.790 | 0.886 |
| BGE-base, Whisper transcript | 0.693 | 0.727 | 0.762 | 0.883 |

1. **On CORAAL, SENSE and Ovis lose to their own text side; LCO doesn't.**
   Audio minus the same model on the gold transcript: SENSE −0.156 [−0.180,
   −0.130], Ovis −0.190 [−0.214, −0.166], LCO −0.013 [−0.030, +0.003]. Against
   the Whisper transcript: SENSE −0.121 [−0.145, −0.094], Ovis −0.159 [−0.183,
   −0.134], LCO +0.022 [+0.004, +0.041]. Joined CORAAL gives the same picture.
2. **On TTS speech, audio matches text for all three:** within 3.4 points on
   Spoken-SQuAD and 1.6 on SPIRAL.
3. **Stage 2's "LCO beats BGE even on the gold transcript" was model size.**
   On CORAAL's gold transcript, every embedder's text side beats BGE-base:
   SENSE's +0.044 [+0.021, +0.065], LCO's +0.064 [+0.042, +0.085], Ovis's
   +0.094 [+0.071, +0.117]. LCO's audio matches its own text side; it doesn't
   beat it.
4. **So the encoder spread on CORAAL is in the audio towers.** On transcripts
   the three are 5 points apart (0.764–0.815); on audio they are 16 points
   apart. Ovis's text side is the best text retriever here, and its audio tower
   is the weak part.

### Grader v2: worse on CORAAL, so v1 stays

1. **Where the references are answers, v1 and v2 agree.** On Spoken-SQuAD and
   SPIRAL, 98% and 97% of answers get the same verdict, with no net change
   (0.746 → 0.744, 0.685 → 0.685). Both versions pass the dataset's own answer
   97–98% of the time and another question's answer 0.3–0.7%.
2. **Where the reference is a transcript (CORAAL), v2 fails correct answers.**
   339 answers go from correct to incorrect and 28 the other way, so accuracy
   falls from 0.632 to 0.578. Even the oracle given the gold transcript falls
   from 0.810 to 0.730. Of the 9 flips whose transcripts are on the Mac (the LES
   interviews), 8 are correct answers that v2 failed:
   - "Marijuana" for "What charge did the speaker spend time in jail for?",
     against "my M-O is smoking marijuana" (P(correct) 0.82 → 0.02);
   - "A liberal arts program", for where the speaker got into poetry;
   - "more intelligent", for a school "set up for kids who were like a little
     more intelligent";
   - "to catch anyone using drugs", against "to catch anybody using drugs".

   The ninth, "Go out" for "go to the bars", could go either way.
3. **The yes/no check barely moves.** Of the 32 yes/no questions, exactly one
   of "Yes" and "No" is accepted for 56% under v1 and 59% under v2. Both are
   accepted for one question under each.
4. **v1 stays the reported grader.** Stage 2's conclusions hold under v2 as
   well. On CORAAL at 30 min, LCO − SENSE is +0.087 [+0.043, +0.130], LCO −
   Ovis +0.110 [+0.067, +0.153], LCO − cascade +0.050 [+0.013, +0.087], and
   full audio − LCO +0.037 [0.000, +0.073]. The decision rule still fires for
   both assembled builds: τ 0.47 / 0.14 for Spoken-SQuAD and 0.28 / 0.41 for
   SPIRAL, and SPIRAL's error share is 0.84 vs 0.67.
5. **The fix that remains is reference answers for CORAAL.** An LLM drafts a
   short answer from the gold transcript for each of the 300 sampled questions,
   and a person checks them. CORAAL is then graded like the other two datasets,
   where the grader agrees with SQuAD F1 (0.87–0.91).

### Run notes

- 59.6 min on the 4090. The text sides took 3, 10 and 9 min (SENSE, LCO,
  Ovis); everything else came from stage 2's caches. 4,800 answers, all graded.
- A v1 grading of the joined run, to match stage 2's tables, would take about
  10 min: `uv run python scripts/run_rag.py --resume runs/20261203-233427_rag
  --stage judge --judge-prompt v1`.
