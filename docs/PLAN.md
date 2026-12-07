# Plan

Set 2026-11-03. Supersedes the ordering in [PLAN_CLSR.md](PLAN_CLSR.md): CLSR
is now a reference system and its benchmarks are reference tasks, not the
goal. DRCD is dropped.

Three pillars, sharing one harness (`lsr.tasks`, `lsr.eval`, `lsr.store`):

1. **MSEB** — an external, standard benchmark for how well speech-text
   retrieval works, so our numbers sit next to published ones.
2. **Long-form audio** — retrieval directly from audio vs. an ASR cascade,
   when the thing being searched is minutes long rather than one utterance.
3. **Degradations** — ParaSpeechRAG's perturbation axes, carried over to both
   of the above.

## 1. MSEB

The Massive Sound Embedding Benchmark (`github.com/google-research/mseb`)
evaluates any `mseb.encoder.MultiModalEncoder` on SVQ (Simple Voice Questions:
short spoken queries, 26 locales). CLASP already has an adapter
(`clasp/src/clasp/mseb_adapter/clasp_encoder.py`) and a write-up
(`clasp/docs/MSEB.md`) that record the environment traps; read both first.

- **Adapter, not fork.** One `lsr` module wraps any `lsr` retriever as a
  `MultiModalEncoder` (Sound -> query embedding, Text -> document embedding,
  both L2-normalised so MSEB's `dot_product` is our cosine). A new backend gets
  MSEB for free.
- **Environment.** MSEB needs Python ≥ 3.12 and `scann` (x86-Linux wheels only);
  the SVQ loader segfaults on Apple Silicon. So it is an `[mseb]` extra in its
  own 3.12 venv, run on `lab150`. Install `mseb` alone first — co-resolving it
  backtracks apache-beam to a version that does not build.
- **Tasks, in order.** `SVQEnUs{Passage,Document}InLangRetrieval` (the
  retrieval number), `SVQEnUsQueryReranking` (runs on macOS, a cheap
  shakedown), then the `stabilities` tasks, which measure embedding stability
  under augmentation and so connect directly to pillar 3.
- **Also import SVQ as an `lsr` task**, so our metric core, bootstrap CIs and
  perturbations apply to it. Check that both paths agree on one backend before
  trusting either. SVQ's recordings carry an environment label (clean,
  background speech, media noise, traffic): real-world degradation to set
  against our synthetic ones.

## 2. Long spoken context: does the field need a native long-audio dataset?

**Set 2026-11-03.** Retrieval targets long spoken context: the question is
text, the document is a long recording, the answer is a span inside it.

**Research question.** Long-audio retrieval benchmarks are mostly *assembled*:
Spoken-SQuAD articles are TTS sentences joined end to end; CLSR's Table 5
splices a SLUE context into a Spoken Wikipedia recording. Do such benchmarks
measure what natively long recordings demand, or do they reward artifacts of
the assembly?

**Hypothesised artifacts,** each with the measurement that tests it:

| Artifact | Why concatenation has it | Measured by |
|---|---|---|
| boundary cues | gold edges coincide with joins: pauses, loudness jumps | gold-edge pause / jump percentiles; `cue_only` baseline |
| topical outlier | a spliced piece is off-topic in its host | `spliced` vs. host questions in the same audio |
| self-containment | SQuAD paragraphs were written to stand alone; native speech refers back | `shuffled` vs. original order |
| lexical overlap | SQuAD questions were written while reading the passage | question–gold token overlap; BM25 vs. dense gap |
| read / TTS style | uniform, fluent, no disfluency | ASR WER and the ASR–clean gap, native vs. concatenated |

If retrieval on assembled data moves with these knobs while native data does
not, or if system rankings differ between them, assembled benchmarks are not
a substitute and a native dataset is needed.

**Datasets** (`lsr.tasks.longform` format; one format, so nothing downstream
can tell them apart except by content):

- **Native — CORAAL-QA**: 143 sociolinguistic interviews (CORAAL, CC BY-NC-SA
  4.0), mostly > 45 min, spontaneous; 1,946 hand-written questions, each
  answered once, with gold spans in seconds (median 8.4 s). Questions are
  interview-generic, so only the within-recording pool is well-posed.
- **Concatenated — Spoken-SQuAD dev articles**: 48 articles, 43 min median.
  Gold at **sentence** level (the sentence holding the SQuAD answer, ~CORAAL's
  span length) and at paragraph level (~62 s, the usual setup).
- **Variants** (`lsr.tasks.variants`): `shuffled` (paragraph order),
  `smoothed` (edge silence trimmed, loudness levelled), `spliced` (Spoken-SQuAD
  paragraphs inside CORAAL interviews, host questions kept as control).
- **Later**: Spoken Wikipedia Corpus — native *read* speech; if its articles
  overlap SQuAD's, the same questions on human-read whole articles isolate
  native-vs-assembled from read-vs-spontaneous. Then the male / female voice
  conversions as a further condition on the concatenated side.

**Arms** (`scripts/run_longaudio.py`), windows 30 s / 15 s hop and 60 s / 20 s
hop: `random`, `cue_only` (content-free), `bm25_clean` / `dense_clean` (gold
transcript), `bm25_asr` / `dense_asr` (Whisper). A direct audio retriever
(CLASP-style, then a CLSR-style bridge) is the next arm.

**First results (2026-11-03, CPU, gold-text arms only; no ASR yet).** CORAAL
LES (15 interviews, 215 questions) vs. Spoken-SQuAD dev articles 0, 10, 11
(3 x ~45 min, 617 questions with sentence-level gold), text from SQuAD v1.1.
30 s windows / 15 s hop, within-recording Hits@1 with 95% bootstrap CI
(`runs/20261103-125524_*`):

| Build | cue_only | BM25 clean | dense clean |
|---|---|---|---|
| CORAAL native | 0.005 | 0.744 [0.68, 0.80] | 0.763 [0.71, 0.82] |
| SQuAD same-article concatenation | 0.003 | 0.663 [0.63, 0.70] | 0.661 [0.62, 0.70] |
| — shuffled | 0.005 | 0.648 | 0.653 |
| — smoothed | 0.003 | 0.661 | 0.666 |
| — paragraph-level gold | 0.019 | 0.720 | 0.725 |
| SQuAD paragraphs spliced into CORAAL: spliced questions | **0.136** [0.09, 0.18] | **0.843** [0.79, 0.89] | **0.843** [0.79, 0.90] |
| — same recordings, host questions | 0.005 | 0.712 [0.65, 0.77] | 0.749 [0.69, 0.81] |

What it says so far:

1. **The construction decides the difficulty.** The same SQuAD questions, with
   the same gold audio, go from 0.66 Hits@1 among their own article's
   paragraphs to 0.84 when spliced into an unrelated interview (both arms,
   intervals disjoint). Same-article distractors are on-topic (54 paragraphs
   on Super Bowl 50); a splice is an outlier. CLSR Table 5's construction is
   the easy one.
2. **Splicing leaks acoustically; same-article concatenation does not, here.**
   The content-free `cue_only` finds spliced paragraphs at 0.136 Hits@1, ~5x
   chance and 27x the host questions in the same audio. In same-article
   concatenation every *sentence* is a joint (99% of gold edges at a pause vs.
   25% of random points), so joints do not single out the gold sentence:
   `cue_only` is at chance. The leak depends on construction, not merely on
   concatenation.
3. **Order and smoothing do not move text retrieval** (shuffled, smoothed within
   CI of the original), as expected for window-independent text arms. These
   variants become informative with the audio arm (smoothing) and with
   context-using models (shuffling).
4. **Native is not "harder" on clean text.** CORAAL's gold text is as findable as
   SQuAD's. The native/concatenated difference expected to matter most —
   spontaneous speech under ASR — needs the ASR arms, on the GPU.

Caveats: one CORAAL component and three SQuAD articles; host and spliced
questions differ in style as well as in placement (the same-questions
comparison in point 1 is the controlled one).

### Pilot: does CLASP degrade with document duration? (Notion card "Validar")

Done on 2026-11-14. Every metric of the pilot, in one place: [PILOT.md](PILOT.md).

`scripts/run_duration_pilot.py`, `configs/duration_pilot.yaml`. Spoken-SQuAD
sentence clips joined in article order into documents of ~30 s, ~1 min, ~5 min
(`lsr.longaudio.grouping`, sentences never split), plus the original paragraphs
(CLASP's training unit); ~30 min and SPIRAL were added later (end of this
section). A text question retrieves the document holding its
answer sentence from all documents of that duration. CLASP is reproduced in
`lsr.backends.clasp` (parity with CLASP's code: cosine 1.000000 on HuBERT,
image and fused outputs; `scripts/check_clasp_parity.py`). Controls: the same
629 questions in every condition; a fixed pool of 27 (exact expectation over
random negatives, `lsr.eval.sampled_pool_values`) besides the full pool; a
text arm with the *same* mean-pooling rule (LaBSE per sentence, averaged).

**First run (2026-11-09, 3 articles, Mac/MPS, ~20 min of feature extraction).**
Fixed-pool Hits@1 (chance 0.037), 95% CI; `runs/20261109-152120_*`:

| Duration | CLASP mean | LaBSE text mean | BM25 text | CLASP pairwise cos | CLASP eff. rank @27 |
|---|---|---|---|---|---|
| paragraph (~53 s) | 0.183 [0.16, 0.21] | 0.683 | 0.858 | 0.892 | 21.9 |
| 30 s | 0.202 [0.18, 0.23] | 0.679 | 0.841 | 0.876 | 22.9 |
| 1 min | 0.154 [0.13, 0.18] | 0.614 | 0.830 | 0.909 | 22.0 |
| 5 min | 0.110 [0.09, 0.14] | 0.417 | 0.731 | 0.963 | 19.1 |

Readings, provisional (27 five-minute documents in total):

1. **R@k falls with duration for every arm** (H2.1 not falsified): CLASP
   0.20 → 0.11 from 30 s to 5 min (−45%), LaBSE-mean −39%, BM25 −13%.
2. **Most of the fall is the pooling rule, not the audio encoder.** Mean-pooled
   gold text loses nearly as much as mean-pooled audio; BM25 (no averaging)
   loses a third as much. Averaging a document into one vector is what fails.
3. **CLASP is weak on this task even at its training unit** (0.18 at
   paragraph, 5x chance): it was trained to match audio to its own transcript,
   not to a question. Query-gold cosine is ~0.04 against ~0.45 for LaBSE text.
4. **Latent space: CLASP audio embeddings are already near-collapsed** (mean
   pairwise cosine 0.89 at paragraph level) and tighten further with duration
   (0.96 at 5 min; first principal direction 27% → 45% of variance; effective
   rank at equal n 22 → 19). The text arm shows the same direction, from a
   far more spread-out start (0.38 → 0.62).

**Full run (2026-11-09, all 48 dev articles, 4090, official checkpoint
sha256 9ad6954a…, parity OK on cuda, 112 min).** 5,342 questions, none dropped;
documents per condition 2,064 / 4,047 / 2,091 / 423. Fixed pool = 423 (every
5-min document; chance 0.0024). A random pool of 423 holds ~9 same-article
distractors in every condition, so the fixed pool compares like with like.
`runs/20261109-204337_*`, `results/pilot_4090_20261109-204322.tar.gz`:

| Duration | CLASP mean | LaBSE text mean | BM25 text | CLASP pairwise cos | CLASP eff. rank @423 | CLASP top-1 var |
|---|---|---|---|---|---|---|
| paragraph | 0.084 [0.078, 0.091] | 0.641 [0.63, 0.65] | 0.859 | 0.892 | 139 | 0.17 |
| 30 s | 0.086 [0.080, 0.092] | 0.662 [0.65, 0.67] | 0.840 | 0.863 | 147 | 0.14 |
| 1 min | 0.076 [0.070, 0.082] | 0.581 [0.57, 0.59] | 0.830 | 0.900 | 138 | 0.17 |
| 5 min | 0.081 [0.073, 0.088] | 0.386 [0.37, 0.40] | 0.752 | 0.954 | 112 | 0.20 |

Top-1 split into "right article" vs "right document given right article"
(full pool, from the saved embeddings):

| Duration | CLASP: top-1 in gold article | CLASP: correct given article | LaBSE-mean: in article | LaBSE-mean: correct given article | docs / article |
|---|---|---|---|---|---|
| paragraph | 0.21 | 0.15 | 0.81 | 0.56 | 43 |
| 30 s | 0.19 | 0.10 | 0.82 | 0.50 | 84 |
| 1 min | 0.22 | 0.13 | 0.79 | 0.48 | 44 |
| 5 min | 0.28 | 0.29 | 0.76 | 0.51 | 9 |

What changes with 48 articles:

1. **The text arms confirm the 3-article result.** Mean-pooled LaBSE falls
   0.66 → 0.39 from 30 s to 5 min (−42%), BM25 0.84 → 0.75 (−10%). Averaging
   is still what fails. Mean-pooled LaBSE barely loses the article (0.82 →
   0.76) but cannot pick the document inside it: 0.51 correct among 9
   candidates at 5 min (chance 0.11) against 0.50 among 84 at 30 s (chance
   0.012).
2. **CLASP is flat with duration** (0.08–0.09, CIs overlapping), not falling
   as on 3 articles. This is a floor effect, not robustness. CLASP finds the
   right article for only ~1 question in 5 (chance 0.02); its query-gold
   cosine (0.05–0.07) is below the best negative (0.07–0.15) on average. With
   47 off-topic articles in the pool, cross-topic failure dominates, and it
   does not get worse with length. Longer audio even helps CLASP find the
   article (0.19 → 0.28) while hurting localisation within it. The two effects
   cancel. The 3-article run, whose pool was mostly same-topic, saw the
   localisation loss alone.
3. **The latent space tightens with duration on the full data too:** CLASP
   pairwise cosine 0.86 → 0.95, effective rank at 423 147 → 112, first
   principal direction 14% → 20% of variance. 30 s is the least collapsed
   condition for both arms, as on 3 articles. LaBSE-mean moves the same way
   (0.27 → 0.50).
4. **Paragraph ≈ 30 s for every arm.** Matching CLASP's training unit buys
   nothing over a duration-matched grouping.

Implication: the released CLASP is too weak at text-question → audio for
duration effects to show through it. Duration effects need either an audio
encoder that clears the topic floor, or the within-article pool (CLSR-style,
as in §2) where CLASP's topical weakness is held fixed.

**30 min and SPIRAL (2026-11-14, 4090, official checkpoint, parity OK on
both datasets; `results/pilot_4090_20261114-100915.tar.gz`).** The two things
the card names that the runs above lacked.

Design:

- *Spoken-SQuAD at ~30 min* (`durations: [paragraph, 30, 60, 300, 1800]`).
  Articles have a median of 43 min of audio, so a 30 min document is half an
  article or all of it: 73 documents (909–2,695 s, median 1,798 s) for 48
  articles. The task becomes "find the article". The fixed pool is 73 for
  every condition (chance 0.014). The table at pool 423 above stays the
  reference for the four shorter conditions.
- *SPIRAL* (`configs/spiral_pilot.yaml`, `lsr.tasks.spiral`,
  `scripts/download_spiral.py`; Lin et al., SpeechPrune, ICME 2025). 1,012
  synthetic recordings (GPT-4o scripts, StyleTTS2 voices; 350 lectures, 338
  conversations, 324 meetings; 61–134 s, median 87 s, 24.7 h in all, 24 kHz),
  each with one question about one "key sentence" inside it. The passage is
  the whole recording. Recordings are shuffled (seed 0) and joined into 25
  sessions of ~1 h, then cut at recording boundaries: 1,012 documents of one
  recording, 304 of ~5 min (3.3 recordings each), 49 of ~30 min (20.7 each).
  Fixed pool 49 (chance 0.020). Unlike a Spoken-SQuAD document, a SPIRAL
  document is topically mixed: neighbouring recordings are unrelated.
- *Two queries on SPIRAL*: the question, and the key sentence itself (a
  transcript sentence of the gold recording, i.e. the audio-to-transcript
  matching CLASP was trained on, and the query CLASP's own SPIRAL evaluation
  uses).
- The annotations give the key sentence's index, not its time, so gold is the
  whole source recording.

Spoken-SQuAD, fixed-pool (73) Hits@1, 5,342 questions, `runs/20261114-100929_*`:

| Duration | CLASP mean | LaBSE text mean | BM25 text | CLASP pairwise cos | CLASP eff. rank @73 | CLASP: top-1 in gold article | LaBSE-mean: top-1 in gold article |
|---|---|---|---|---|---|---|---|
| paragraph | 0.226 [0.216, 0.235] | 0.819 | 0.937 | 0.892 | 53.6 | 0.21 | 0.81 |
| 30 s | 0.223 [0.214, 0.232] | 0.832 | 0.923 | 0.863 | 55.5 | 0.19 | 0.82 |
| 1 min | 0.211 [0.202, 0.219] | 0.782 | 0.923 | 0.900 | 53.4 | 0.22 | 0.79 |
| 5 min | 0.231 [0.223, 0.241] | 0.666 | 0.903 | 0.954 | 47.8 | 0.28 | 0.76 |
| 30 min | 0.229 [0.218, 0.241] | 0.596 | 0.859 | 0.968 | 41.8 | 0.31 | 0.72 |

SPIRAL, fixed-pool (49) Hits@1, 1,012 questions, `runs/20261114-101039_*`:

| Duration | CLASP, question | CLASP, key sentence | LaBSE mean, question | LaBSE mean, key sentence | BM25, question | BM25, key sentence |
|---|---|---|---|---|---|---|
| one recording (87 s) | 0.098 [0.085, 0.113] | 0.111 [0.097, 0.126] | 0.686 | 0.858 | 0.956 | 1.000 |
| 5 min | 0.057 [0.047, 0.069] | 0.057 [0.046, 0.069] | 0.290 | 0.398 | 0.917 | 0.998 |
| 30 min | 0.030 [0.020, 0.041] | 0.038 [0.027, 0.049] | 0.093 | 0.115 | 0.719 | 0.965 |

SPIRAL latent space (document embeddings at unit norm; the factor is relative
to one recording; the last column is what averaging n independent vectors
would give):

| Duration | CLASP pairwise cos | CLASP distance to centroid | CLASP eff. rank @49 | LaBSE pairwise cos | LaBSE distance to centroid | LaBSE eff. rank @49 | 1/√n |
|---|---|---|---|---|---|---|---|
| one recording | 0.939 | 0.242 | 38.5 | 0.630 | 0.601 | 42.6 | 1 |
| 5 min | 0.983 | 0.127 (×0.53) | 38.6 | 0.861 | 0.367 (×0.61) | 43.1 | 0.55 |
| 30 min | 0.998 | 0.048 (×0.20) | 38.6 | 0.976 | 0.153 (×0.25) | 43.6 | 0.22 |

Readings:

1. **H2.1 stands.** On SPIRAL, Hits@1 falls with duration for every arm,
   CLASP included: 0.098 → 0.057 → 0.030 for the question, and at 30 min the
   interval reaches chance (0.020). Mean-pooled LaBSE loses 86% (0.69 →
   0.09). BM25 loses 25% on the question and 3% on the key sentence.
2. **It is the pooling rule again, and topical mixing makes it far worse.**
   The same rule on gold text falls as far as on audio. A 30 min document
   that is one article keeps 0.60 for mean-pooled text (Spoken-SQuAD, pool
   73); one made of 21 unrelated recordings keeps 0.09 (SPIRAL, pool 49). An
   article still averages to its topic. Unrelated passages average to the
   corpus centroid.
3. **Latent space: the documents contract toward the centroid at about 1/√n;
   they do not lose dimensions.** On SPIRAL the distance to the centroid
   shrinks by ×0.53 and ×0.20 for CLASP (×0.61 and ×0.25 for LaBSE), against
   0.55 and 0.22 for independent vectors, while the effective rank at equal n
   does not move (38.5 → 38.6). At 30 min the 49 CLASP documents have a mean
   pairwise cosine of 0.998. On Spoken-SQuAD the contraction is much slower
   (CLASP ×0.58 at 5 min and ×0.48 at 30 min relative to 30 s, against 0.32
   and 0.13 for independent vectors): chunks of one article share a
   component that does not average out. There the effective rank falls
   instead (55.5 → 41.8 of 73), as documents of an article cluster.
4. **CLASP's floor is not about question style.** With the key sentence as
   the query CLASP gets 0.111 at one recording against 0.098 for the question
   (LaBSE-mean: 0.858 against 0.686). Its query-gold cosine for the key
   sentence is −0.01, below the best negative (0.04). By recording type at
   one recording (question): lectures 0.18, conversations 0.06, meetings 0.05
   (LaBSE-mean 0.83 / 0.66 / 0.56), so single-voice audio suits CLASP better.
   Caveat: one recording is already a mean over ~5 chunks and ~18
   sentences, of which the key sentence is one.
5. **Spoken-SQuAD at 30 min: CLASP is flat again** (0.21–0.23 over five
   durations at pool 73), the same floor as before. Its top-1 lands in the
   gold article more often as documents grow (0.19 → 0.31), while mean-pooled
   LaBSE loses the article (0.82 → 0.72). Within the gold article only
   (pool = its documents, so not comparable across durations): CLASP 0.12 /
   0.07 / 0.10 / 0.26 / 0.74 against chance 0.02 / 0.01 / 0.02 / 0.12 /
   0.70; LaBSE-mean 0.53 / 0.47 / 0.46 / 0.50 / 0.83.

Outcome of the pilot: with simple concatenation and mean pooling, retrieval
falls with duration, so the paper's direction holds. The evidence is the
SPIRAL curves and the text arms. The released CLASP is too weak at
text → audio retrieval to carry the argument in audio alone (never above 0.23
at pool 73 or 0.11 at pool 49), so the audio curve has little headroom. Two
things for the benchmark design follow: topical coherence of the long
document is an axis of its own (same-article vs mixed), and the audio side
needs an encoder that clears the floor.

Each run also writes `runs/<stamp>_duration_pilot_gold.json` (the gold
document of every query in every condition), which is what the article split
and the within-article numbers above were computed from.

**Max-sim arm (2026-11-30; run on the 4090 the same day, results in
[PILOT.md](PILOT.md), "Max-sim versus mean pooling").** In short: end-aligned
max-sim beats CLASP mean pooling up to 1 min (+7 points, pool 73) and loses
beyond (−4.6 at 30 min); the padded last chunk costs 3.5–11 points everywhere
and flips the paragraph-level comparison against max-sim, which bears on
ParaSpeechRAG's chunked result; on text, max-sim beats mean at every duration
(+50 points on SPIRAL at 30 min), and in the full pool its duration effect
vanishes (0.591 / 0.592 / 0.598), so what remains is pool content, not
representation. Three arms
added to `scripts/run_duration_pilot.py`, alongside the mean arms, on the same
cached features:

- `clasp_max`: each 20 s chunk fused on its own; a document scores the cosine
  of its best chunk (the definition in CLASP's `max_sim_similarity_matrix`).
  The partial last chunk is replaced by the full 20 s window ending where the
  document ends (`ClaspEncoder.end_chunk_features`; cached separately as
  `clasp_endchunks_<cond>.npz`, one window per document).
- `clasp_max_padded`: the same max-sim over CLASP's own chunking, padded short
  last chunk included. The gap to `clasp_max` measures the artifact below.
- `labse_text_max`: a document scores its best sentence (LaBSE), the dense
  text control for max-sim. A key-sentence query finds its own sentence
  verbatim, so that row is trivially near 1.0.

Every run directory now also gets `per_query.json` (full-pool rank, top-ranked
document, rank within the gold's recording), for paired comparisons between
arms and subgroup tables.

Why end-aligned: partial last chunks embed closer to every query. On the
3-article build (30 s condition), chunks shorter than 15 s have a mean cosine
of +0.026 to +0.036 to the questions, against +0.009 for chunks of 15–20 s
(almost all of them full 20 s chunks).
Under max-sim they win out of proportion: chunks shorter than 5 s are 6.4% of
all chunks but the top-ranked chunk for 40.5% of questions (1 min condition:
10.1% and 48.3%; SPIRAL smoke set: 6.0% and 42.5%). Dropping short tails would
throw away audio and still leave the 5–15 s bias. ParaSpeechRAG's
CLASP-chunked numbers (0.547 published, 0.480 reproduced, against 0.954 for
mean pooling) used the padded chunking; this bias may explain part of that
gap, untested.

Smoke check (Mac, 3-article build, fixed pool 5, chance 0.20, 629 questions;
too small a pool to read, the box run decides), fixed-pool Hits@1:

| Duration | CLASP mean | CLASP max | CLASP max, padded | LaBSE text mean | LaBSE text max |
|---|---|---|---|---|---|
| paragraph | 0.501 | 0.567 | 0.473 | 0.894 | 0.907 |
| 30 s | 0.523 | 0.543 | 0.517 | 0.890 | 0.897 |
| 1 min | 0.459 | 0.531 | 0.444 | 0.865 | 0.897 |
| 5 min | 0.451 | 0.452 | 0.466 | 0.777 | 0.854 |
| 30 min | 0.350 | 0.339 | 0.420 | 0.755 | 0.817 |

Next: stage 2, below.

### Stage 2: three encoders end to end, native vs. assembled (set 2026-11-30)

**Two questions, one set of runs.**

- *Screening.* Do SENSE, LCO-Embedding-Omni-3B and Ovis-Omni-Embedding-3B
  (the Notion plan's stage 2 baselines) clear CLASP's floor on text question →
  long audio, and how much of that survives into the answer, not just the
  ranking?
- *Dataset.* Would a new dataset of natively long recordings tell us something
  that concatenated short-clip datasets do not? Operationally: at equal length,
  do native and assembled recordings agree on the ranking of systems, the
  effect of length, where end-to-end errors come from (retrieval or
  generation), and which shortcuts are open? If they agree, assembly is a
  cheap, valid proxy. If they do not, the benchmark needs native data, and
  CORAAL-QA's limits (interview-generic questions, one dialect, spans but no
  answer texts) argue for building it.

**Protocol: "find it in this recording, then answer", identical for every
dataset.**

- Each question is searched in a *haystack*: a crop of its own recording of
  length L (5 and 30 min, plus the whole recording), holding the whole gold
  span at a seeded, uniformly drawn position, with crop edges on the window grid
  (`lsr.longaudio.haystack`). L is the controlled variable. Native and assembled
  recordings are compared at equal L, and questions whose recording is shorter
  than L are dropped at that L and counted.
- Windows of 30 s every 15 s are both the retrieval unit and the generator's
  context unit. Gold is sentence-scale everywhere: Spoken-SQuAD's answer
  sentence, CORAAL-QA's labelled span (~8 s), and SPIRAL's key sentence, timed
  by aligning Whisper's segments to its text (`asr_aligned` build;
  `lsr.longaudio.align`). SPIRAL's own annotations give only the sentence index,
  so the gold would otherwise be the whole ~87 s recording.
- Retrieval arms (`scripts/run_longaudio.py`): random, cue_only, BM25 / BGE
  on gold text and on Whisper text (the cascade), and the embedders on the
  window audio (`lsr.backends.embedders`).
- End to end (`scripts/run_rag.py`): one generator, Voxtral-Mini-3B (Apache-2.0;
  takes up to 40 min of audio in one prompt), answers a seeded sample of 300
  questions per dataset, the same questions under every condition:
  `closed_book` (no audio: what the model already knows), `oracle_audio` /
  `oracle_text` (the gold window: the generation ceiling), `full_audio` (the
  whole haystack, no retrieval), `rag_audio:<arm>` (top-3 windows, merged, in
  time order), `rag_text:dense_asr` (the cascade). A judge LLM
  (Qwen2.5-7B-Instruct, P(yes) from the logits) grades every answer against the
  dataset's answers (Spoken-SQuAD annotators, SPIRAL's correct choice), or
  against the gold span's transcript where there are none (CORAAL-QA). SQuAD EM
  / F1 are kept as a check on the judge.

**Decision rule, fixed before the runs.** A native dataset is needed if, at
matched L, any assembled build disagrees with CORAAL-QA on any of:

1. the ranking of retrievers by end-to-end accuracy (Kendall τ < 0.6 over the
   six `rag_audio` arms, or a different best arm with disjoint intervals);
2. the effect of length on the audio arms: the change in Hits@1 from 5 to
   30 min differs in sign, or by more than 2x with disjoint intervals;
3. where errors come from: the share of wrong answers whose top-3 held the gold
   window differs by more than 15 points;
4. shortcuts: closed-book accuracy above 15% on an assembled build (SQuAD's
   Wikipedia facts may already be in the generator), or a much larger
   BM25-over-audio gap, i.e. the questions copy the passage's words.

Caveat: CORAAL-QA differs from both assembled sets in more than nativeness
(spontaneous, conversational, African American Language, while the others are
TTS). The variants (shuffled, smoothed, spliced) and a later build assembled
*from* CORAAL clips separate assembly from speech style. If the rule fires on
style alone, that is a reason for a new native dataset with read and
spontaneous parts, not against one.

**What each encoder takes, from the released configs** (details in
`lsr.backends.embedders`): SENSE is w2v-BERT 2.0 with attention pooling,
trained to land on BAAI/bge-m3's embedding of the transcript (so text queries
use bge-m3). It was trained on Common Voice clips and pools without a padding
mask. LCO and Ovis are both Qwen2.5-Omni-3B thinkers, last-token pooled; their
processor pads or truncates audio to 300 s, so 5 min is the most either embeds
in one pass, and longer input raises instead of being cut. LCO's prompt is
published ("Summarize the above audio in one word:"). Ovis's is not, so its
format is chosen on LibriSpeech dev-clean (`scripts/check_embedders.py`),
which no test set uses.

**Checked on the Mac before the box run (2026-11-30).**

- SENSE, real weights: LibriSpeech dev-clean transcript → utterance, 200
  utterances, Hits@1 1.000 (gold cosine 0.91, best negative 0.60).
- LCO / Ovis code path, on a tiny random Qwen2.5-Omni thinker with LCO's real
  processor: prompts identical to LCO's released template, and batched vectors
  equal to one-at-a-time ones (left padding, mixed audio lengths). An
  Ovis-layout checkpoint (full model, `thinker.` keys, `model/` subfolder) loads
  to bit-identical vectors, and over-length audio is refused.
- Voxtral code path, on a tiny random model with the real processor: inline
  audio, several clips per prompt, transcript context. Each clip is padded to a
  30 s multiple (20 s + 45 s → 1,125 audio tokens, 12.5 per second).
  transformers 5.19 needs `mistral-common` ≥ 1.11.5 for Voxtral's tokenizer;
  older versions silently load one with no chat template. mistral-common caps
  numpy < 2.4, so installing the `rag` extra moves the environment from numpy
  2.5.4 to 2.3.5. Tests pass on it.
- Judge code path: tiny random model, real Qwen2.5 tokenizer.
- **ASR fix.** The transformers `pipeline(chunk_length_s=30)` that
  `WhisperASR` used returned broken timestamps on the SPIRAL sessions: segments
  of 300–400 s and stitched repetition loops, i.e. text landing in the wrong
  windows. The ASR arms had not been run yet, so no reported number is
  affected. `WhisperASR` now uses Whisper's own long-form decoding (sequential
  30 s windows, temperature fallback), batched across recordings. On the same
  sessions: segments with a median of 5.6 s and a maximum of 10.9 s, none going
  backwards, and 40 of 40 SPIRAL key sentences aligned (median token F1 0.95,
  median span 11 s).
- **SPIRAL transcript fix.** SPIRAL's transcript units were whole ~87 s source
  recordings, so a 30 s window got a recording's entire text or none, and gold
  text arms and `oracle_text` were wrong on SPIRAL. The `asr_aligned` build now
  times every sentence from the Whisper segments, monotonically: 409 of 409
  timed on the smoke build, median token F1 1.0. BM25 on clean text there went
  from 0.68 to 0.975–1.000.
- Qwen-Omni audio features are padded per batch (longest clip + 1 s), not to
  300 s. On the tiny model the vectors are identical, with ~5x less log-mel
  work.
- The refactored runner reproduces the first results above on whole recordings
  (CORAAL BM25 clean 0.744, Spoken-SQuAD 0.663).
- **SENSE on real audio, Mac builds** (3 Spoken-SQuAD articles, 2 SPIRAL
  sessions; within-haystack Hits@1 at 5 min / 30 min / whole recording;
  `runs/20261130-182632_*`, `runs/20261130-184158_*`). These builds are too
  small to read; the box run decides.

  | Build | SENSE (audio) | BM25 (gold text) | random |
  |---|---|---|---|
  | Spoken-SQuAD, 3 articles (617 q.) | 0.807 / 0.667 / 0.624 | 0.812 / 0.708 / 0.663 | 0.136 / 0.021 / 0.014 |
  | SPIRAL, 2 sessions (40 q.; 22 at 30 min) | 1.000 / 1.000 / 1.000 | 0.975 / 1.000 / 0.975 | 0.107 / 0.023 / 0.021 |

  SENSE on audio is within a few points of BM25 on the gold transcript, where
  CLASP sat at the floor. SPIRAL's questions each target one "needle" sentence,
  and at these sizes they are easy for lexical and semantic retrieval alike.
  That fits the pilot (BM25 0.956 at one recording) and bears on the dataset
  question: a needle-style assembled set may not separate systems at all.

**Run:** `bash scripts/run_stage2_4090.sh` (in tmux). Rough budget: CORAAL
download (~12 GB), Whisper over ~170 h of audio, the three embedders over ~40k
windows each, then ~17k generations and their grades. Most of a night, cached
throughout. CLASP is left out of the arms (~6 h of features for an encoder
already at the floor). Adding it to `arms` later costs only its own
extraction.

**Result (box run 2026-12-01; details in [STAGE2.md](STAGE2.md)): the rule
fires for both assembled builds.**

- **Native audio separates the encoders; assembled audio doesn't.** On CORAAL
  at 30 min, LCO leads SENSE by 16 and Ovis by 15 points of Hits@1, and beats
  the Whisper cascade. SENSE and Ovis fall below the cascade. On Spoken-SQuAD,
  all three encoders are within 1–2 points of each other and of the cascade.
- **The gaps survive generation.** LCO's end-to-end lead is +7 and +9 points on
  CORAAL, while the assembled builds keep their retrievers within 1–4 points.
- **Spoken-SQuAD leaks:** 24% of questions are answered closed book.
- **SPIRAL is too easy:** its length effect is 5–14× smaller than CORAAL's, and
  84% of its errors are generation errors, against 63% on CORAAL.
- **At 30 min or less, long context beats retrieval for accuracy.** Voxtral
  given the whole haystack matches or beats RAG, so retrieval is needed only
  past the generator's 40 min.
- **Style or nativeness? Style** (stage 2b, below). CORAAL haystacks with
  distractors from other CORAAL interviews behave like native CORAAL.
- **The judge fails on yes/no questions** (11% of CORAAL); without them, every
  conclusion holds. The v2 prompt tried in stage 2b didn't fix it.

### Stage 2b: the three controls stage 2 left open (set 2026-12-03)

One box run, `bash scripts/run_stage2b_4090.sh` (`configs/stage2b_4090.yaml`).
It reuses every stage-2 cache (window and question embeddings, ASR). No audio is
embedded again.

1. **Native or style?** Build `coraal_cross` keeps CORAAL's speech but gives it
   the structure of a joined dataset. Each question's haystack is a 90 s block of
   its own recording (5 windows, holding the gold), plus 90 s blocks from *other*
   speakers' interviews, in random order. It has the same questions and the same
   number of candidate windows as the native crop (19 at 5 min, 119 at 30 min).
   Every encoder embeds windows one at a time, so retrieval reuses the native
   vectors exactly. A real joined file would also have the few windows that
   straddle two blocks; these haystacks don't. Generation uses the same 300
   questions as stage 2's CORAAL sample. `full_audio` hears the blocks joined into
   one clip (19 or 119 windows, i.e. 6 or 36 min).
   - **Reading.** If `coraal_cross` behaves like native CORAAL (encoders spread,
     steep length effect), speech style is what separates the encoders, and a
     joined dataset of spontaneous speech could serve. If it behaves like SPIRAL
     (encoders bunched, flat length effect), what matters is that the filler
     comes from the same conversation, so the benchmark needs native recordings.
2. **Model size?** Arms `<embedder>_text_clean` and `_text_asr` run each
   embedder's own text side over the window transcripts (gold, or Whisper), with
   the same question vectors as its audio arm. Audio vs. transcript is then
   compared with the model held fixed: LCO on audio vs. LCO on text, and SENSE vs.
   bge-m3, its teacher.
3. **Judge v2.** The verdict becomes "correct"/"incorrect", which are single
   tokens in Qwen2.5. The candidate is quoted, and on a yes/no question it must
   take the reference's side. Stage 2's answers are regraded into
   `grades_v2.jsonl`, next to the originals. Label-free checks, run for v1 and
   v2:
   - each yes/no question graded with both "Yes" and "No" (at most one can be
     right);
   - the dataset's own answer as the candidate (should pass);
   - another question's answer as the candidate (should fail).

**Result (box run 2026-12-03; [STAGE2.md](STAGE2.md), "Stage 2b").**

- **Style, not nativeness.** Joined CORAAL ranks the retrievers as native
  CORAAL does (τ_b 0.87), with the same encoder spread (LCO 16 points ahead)
  and the same steep length effect. It is 3–6 points easier. End to end, the
  decision rule's criterion 1 fires narrowly at 30 min (τ 0.55, from Ovis
  alone); the other criteria don't. A new dataset needs spontaneous speech;
  native recordings matter less.
- **Model size, not modality.** With the model held fixed, audio doesn't beat
  text: LCO on audio matches LCO on the gold transcript. SENSE and Ovis lose
  16–19 points to their own text side on CORAAL, and almost nothing on TTS
  speech. Stage 2's "LCO beats BGE on gold text" came from LCO's larger model.
- **Judge v2 is worse.** It agrees with v1 where references are answers, but
  against CORAAL's transcripts it fails correct short answers: accuracy drops
  5 points, and 8 of the 9 flips checkable on the Mac were v2's mistakes. The
  yes/no check barely moves. v1 stays. The fix that remains is reference
  answers for CORAAL's 300 sampled questions.

Deferred: generation on whole recordings past Voxtral's 40 min with retrieval
only. It would mostly repeat the retrieval hit rates. The informative version
compares RAG with a long-context strategy that fits the window (truncation, or
chunked reading), which belongs to the Notion card on long-audio speech LLMs.

## 3. Degradations

Port ParaSpeechRAG's axes into `lsr.perturb`, keeping its pinned parameters
(`ParaSpeechRAG/configs/perturb/*.yaml`) and fixing the known defects listed in
LANDSCAPE.md: noise (white, ESC-50 ambient) with a named SNR definition, speaking
rate, codec, reverberation with a knob that is what it says, and speaker /
emotion via Seed-VC run offline on the box.

- **Query side** on MSEB/SVQ: comparable to ParaSpeechRAG, and checkable
  against SVQ's real noise environments.
- **Document side** on long spoken context: new. Here the audio is the document, so the
  question becomes whether a degraded archive is still searchable, and whether
  the cascade's text bottleneck protects it as it protected short queries.

## Order

1. Build CORAAL-QA (all five components) and Spoken-SQuAD dev with its
   variants: `scripts/build_longaudio.py --config configs/longaudio.yaml`.
2. Run every arm on every build: `scripts/run_longaudio.py`. The CPU arms run
   anywhere; the ASR arms want the GPU.
3. Direct audio arm (CLASP-style pooled encoder over windows).
4. Spoken Wikipedia as native read speech.
5. MSEB adapter and the SVQ task.
6. Perturbations, document side on the long recordings first, then query side
   on SVQ.
