# Duration pilot: results

Stage 1 of the plan (Notion card "Validar o problema"). Status: **done**
(runs 2026-11-14; max-sim arms 2026-11-30, section "Max-sim versus mean
pooling"). This file holds every metric of the pilot in one
place. The design discussion and what follows from it are in
[PLAN.md](PLAN.md), section "Pilot".

## The question and the answer

The card: CLASP with mean pooling on documents of 30 s, 5 min and 30 min built
by simple concatenation of passages. If retrieval does not fall with duration,
H2.1 fails and the paper changes direction. Also look at the latent space. Use
SPIRAL or grouped Spoken-SQuAD.

| Card item | Done | Result |
|---|---|---|
| CLASP + mean pooling at 30 s, 5 min, 30 min, simple concatenation | yes, on both datasets | see below |
| Does R@k fall with duration? | yes | **H2.1 stands.** On SPIRAL every arm falls with duration, CLASP included; with the question as query CLASP reaches chance at 30 min (0.030, interval 0.020–0.041). On Spoken-SQuAD the mean-pooled text arm falls and CLASP stays flat at a low floor. |
| Latent-space behaviour | yes | Mean-pooled documents contract toward the corpus centroid, at about 1/√n when the joined passages are unrelated. They do not lose dimensions. |
| SPIRAL or grouped Spoken-SQuAD | both | The fall is far steeper on SPIRAL, whose long documents mix unrelated topics. |

Fixed-pool Hits@1 at a glance (every duration scored against a pool of the
same size, so rows are comparable).

Spoken-SQuAD, pool 73, chance 0.014:

| Duration | CLASP mean | LaBSE text mean | BM25 text |
|---|---|---|---|
| paragraph | 0.226 | 0.819 | 0.937 |
| 30 s | 0.223 | 0.832 | 0.923 |
| 1 min | 0.211 | 0.782 | 0.923 |
| 5 min | 0.231 | 0.666 | 0.903 |
| 30 min | 0.229 | 0.596 | 0.859 |

SPIRAL, pool 49, chance 0.020:

| Duration | CLASP mean, question | CLASP mean, key sentence | LaBSE text mean, question | LaBSE text mean, key sentence | BM25 text, question | BM25 text, key sentence |
|---|---|---|---|---|---|---|
| one recording | 0.098 | 0.111 | 0.686 | 0.858 | 0.956 | 1.000 |
| 5 min | 0.057 | 0.057 | 0.290 | 0.398 | 0.917 | 0.998 |
| 30 min | 0.030 | 0.038 | 0.093 | 0.115 | 0.719 | 0.965 |

## What was run

**Documents.** Short passages joined end to end into documents of a target
duration (`lsr.longaudio.grouping`; a passage is never split, a tail shorter
than half the target joins the previous document).

- *Spoken-SQuAD* (dev set, 48 articles, TTS speech): sentence clips joined in
  article order, within an article. "paragraph" is the original SQuAD
  paragraph, CLASP's training unit. Gold = the document holding the answer
  sentence. An article has a median of 43 min of audio, so a 30 min document
  is half an article or a whole one.
- *SPIRAL* (Lin et al., SpeechPrune, ICME 2025; 1,012 synthetic recordings:
  350 lectures, 338 conversations, 324 meetings; 61–134 s, 24.7 h): whole
  recordings shuffled (seed 0), joined into 25 sessions of ~1 h and cut at
  recording boundaries. Gold = the document holding the question's source
  recording. A document mixes unrelated topics. Recordings per document:
  one recording: 1.0; 5 min: 3.3; 30 min: 20.7.

| Dataset | Duration | Documents | Median document | Questions | Fixed pool | Chance Hits@1 (fixed pool) |
|---|---|---|---|---|---|---|
| Spoken-SQuAD | paragraph | 2,064 | 56 s | 5,342 | 73 | 0.0137 |
| Spoken-SQuAD | 30 s | 4,047 | 30 s | 5,342 | 73 | 0.0137 |
| Spoken-SQuAD | 1 min | 2,091 | 60 s | 5,342 | 73 | 0.0137 |
| Spoken-SQuAD | 5 min | 423 | 300 s | 5,342 | 73 | 0.0137 |
| Spoken-SQuAD | 30 min | 73 | 1798 s | 5,342 | 73 | 0.0137 |
| SPIRAL | one recording | 1,012 | 87 s | 1,012 | 49 | 0.0204 |
| SPIRAL | 5 min | 304 | 283 s | 1,012 | 49 | 0.0204 |
| SPIRAL | 30 min | 49 | 1818 s | 1,012 | 49 | 0.0204 |

**Arms.**

- *CLASP mean*: the released CLASP checkpoint
  (`CLASP_Concat_Final_Fusion_Encoder.pt`, sha256 `9ad6954a…d9bf47`). HuBERT
  and spectrogram-image features per 20 s chunk, averaged over the document's
  chunks, fused once (CLASP's own rule for long audio). Query = LaBSE of the
  query text. `lsr.backends.clasp` matches CLASP's code (cosine 1.000000 on
  HuBERT, image and fused outputs, on both datasets' audio).
- *LaBSE text mean*: the same pooling rule on the gold transcript. Mean of the
  LaBSE embeddings of the document's sentences. It separates "averaging a long
  document fails" from "the audio encoder fails".
- *BM25 text*: BM25 on the gold transcript. No averaging.

**Queries.** Spoken-SQuAD: the written question. SPIRAL: the written question,
and separately the key sentence (the transcript sentence of the gold recording
that answers the question, which is the audio-to-transcript matching CLASP was
trained on).

**Metrics.**

- *Hits@k*: share of queries whose gold document is in the top k. *MRR*: mean
  reciprocal rank. Ranks are 1-based and ties count against the gold.
- *Full pool*: all documents of that duration. The pool shrinks as documents
  grow, so full-pool numbers are not comparable across durations.
- *Fixed pool*: the gold plus random negatives up to the same pool size in
  every duration (the document count of the longest one). The value is the
  exact expectation over the draw (`lsr.eval.sampled_pool_values`), so there
  is no sampling noise. This is the comparable number.
- Intervals are 95% bootstrap over queries.
- Latent-space metrics are defined in their section.

**Provenance.**

| Runs | What | Code | Results archive |
|---|---|---|---|
| `runs/20261114-100929_*` | Spoken-SQuAD, 48 articles, five durations, pool 73 | `fb3f062`, config `7f8077728f83` | `results/pilot_4090_20261114-100915.tar.gz` |
| `runs/20261114-101039_*` | SPIRAL, three durations, two queries, pool 49 | `fb3f062`, config `fc6d1d86fb7e` | same archive |
| `runs/20261109-204337_*` | Spoken-SQuAD, 48 articles, four durations, pool 423 | `e5642a4`, config `cb45a9fe9aef` | `results/pilot_4090_20261109-204322.tar.gz` |
| `runs/20261109-152120_*` | Spoken-SQuAD, 3 articles, four durations, pool 27 (Mac) | first run | – |

All 4090 runs: host 4090nrc01, RTX 4090, clean git tree. Each run folder has
`metrics.json`, `provenance.json` and, for the two embedding arms,
`embeddings.npz` and `ids.json`. `runs/<stamp>_duration_pilot_gold.json` holds
the gold document of every query in every duration.

## Spoken-SQuAD (48 articles, 5,342 questions)

### Fixed pool of 73 (comparable across durations)

| Arm | Duration | Hits@1 [95% CI] | Hits@5 | Hits@10 | MRR [95% CI] |
|---|---|---|---|---|---|
| CLASP mean | paragraph | 0.226 [0.216, 0.235] | 0.543 | 0.706 | 0.376 [0.366, 0.385] |
| CLASP mean | 30 s | 0.223 [0.214, 0.232] | 0.529 | 0.691 | 0.369 [0.360, 0.378] |
| CLASP mean | 1 min | 0.211 [0.202, 0.219] | 0.498 | 0.665 | 0.352 [0.343, 0.362] |
| CLASP mean | 5 min | 0.231 [0.223, 0.241] | 0.557 | 0.718 | 0.384 [0.375, 0.394] |
| CLASP mean | 30 min | 0.229 [0.218, 0.241] | 0.553 | 0.705 | 0.384 [0.374, 0.394] |
| LaBSE text mean | paragraph | 0.819 [0.811, 0.827] | 0.956 | 0.975 | 0.880 [0.874, 0.886] |
| LaBSE text mean | 30 s | 0.832 [0.824, 0.840] | 0.957 | 0.977 | 0.888 [0.882, 0.894] |
| LaBSE text mean | 1 min | 0.782 [0.773, 0.791] | 0.944 | 0.969 | 0.854 [0.847, 0.861] |
| LaBSE text mean | 5 min | 0.666 [0.656, 0.675] | 0.908 | 0.945 | 0.774 [0.766, 0.781] |
| LaBSE text mean | 30 min | 0.596 [0.582, 0.608] | 0.857 | 0.905 | 0.714 [0.704, 0.724] |
| BM25 text | paragraph | 0.937 [0.932, 0.943] | 0.984 | 0.987 | 0.958 [0.954, 0.962] |
| BM25 text | 30 s | 0.923 [0.918, 0.929] | 0.975 | 0.978 | 0.946 [0.941, 0.951] |
| BM25 text | 1 min | 0.923 [0.918, 0.928] | 0.980 | 0.984 | 0.948 [0.944, 0.953] |
| BM25 text | 5 min | 0.903 [0.898, 0.909] | 0.986 | 0.991 | 0.941 [0.937, 0.945] |
| BM25 text | 30 min | 0.859 [0.849, 0.868] | 0.978 | 0.989 | 0.914 [0.907, 0.919] |

### Full pool (every document of that duration)

At 30 min the full pool is the fixed pool.

| Arm | Duration | Documents | Hits@1 [95% CI] | Hits@5 | Hits@10 | MRR | Mean rank | Median rank |
|---|---|---|---|---|---|---|---|---|
| CLASP mean | paragraph | 2,064 | 0.030 [0.026, 0.035] | 0.097 | 0.142 | 0.072 | 254.5 | 108 |
| CLASP mean | 30 s | 4,047 | 0.019 [0.015, 0.022] | 0.063 | 0.103 | 0.049 | 529.2 | 222 |
| CLASP mean | 1 min | 2,091 | 0.028 [0.024, 0.032] | 0.083 | 0.134 | 0.065 | 286.9 | 136 |
| CLASP mean | 5 min | 423 | 0.081 [0.073, 0.088] | 0.237 | 0.350 | 0.170 | 50.7 | 21 |
| CLASP mean | 30 min | 73 | 0.229 [0.218, 0.241] | 0.553 | 0.705 | 0.384 | 10.0 | 4 |
| LaBSE text mean | paragraph | 2,064 | 0.453 [0.440, 0.466] | 0.705 | 0.785 | 0.568 | 26.8 | 2 |
| LaBSE text mean | 30 s | 4,047 | 0.404 [0.390, 0.418] | 0.641 | 0.737 | 0.515 | 49.1 | 2 |
| LaBSE text mean | 1 min | 2,091 | 0.379 [0.366, 0.392] | 0.646 | 0.741 | 0.501 | 34.4 | 3 |
| LaBSE text mean | 5 min | 423 | 0.386 [0.372, 0.399] | 0.734 | 0.832 | 0.537 | 12.6 | 2 |
| LaBSE text mean | 30 min | 73 | 0.596 [0.582, 0.608] | 0.857 | 0.905 | 0.714 | 4.3 | 1 |
| BM25 text | paragraph | 2,064 | 0.743 [0.732, 0.755] | 0.898 | 0.930 | 0.813 | 27.4 | 1 |
| BM25 text | 30 s | 4,047 | 0.665 [0.652, 0.678] | 0.840 | 0.883 | 0.744 | 90.7 | 1 |
| BM25 text | 1 min | 2,091 | 0.697 [0.685, 0.709] | 0.875 | 0.911 | 0.777 | 34.4 | 1 |
| BM25 text | 5 min | 423 | 0.752 [0.741, 0.765] | 0.944 | 0.971 | 0.836 | 4.8 | 1 |
| BM25 text | 30 min | 73 | 0.859 [0.849, 0.868] | 0.978 | 0.989 | 0.914 | 1.6 | 1 |

### Fixed pool of 423, four shorter durations

From the 9 Nov run, before the 30 min condition existed. The pool is every
5 min document. The features are the same as in the tables above (the full-pool
numbers of the two runs agree exactly).

| Arm | Duration | Hits@1 [95% CI] | Hits@5 | Hits@10 | MRR [95% CI] |
|---|---|---|---|---|---|
| CLASP mean | paragraph | 0.084 [0.078, 0.091] | 0.232 | 0.341 | 0.169 [0.161, 0.176] |
| CLASP mean | 30 s | 0.086 [0.080, 0.092] | 0.230 | 0.331 | 0.168 [0.161, 0.175] |
| CLASP mean | 1 min | 0.076 [0.070, 0.082] | 0.221 | 0.317 | 0.157 [0.150, 0.164] |
| CLASP mean | 5 min | 0.081 [0.073, 0.088] | 0.237 | 0.350 | 0.170 [0.162, 0.177] |
| LaBSE text mean | paragraph | 0.641 [0.629, 0.652] | 0.861 | 0.915 | 0.739 [0.729, 0.748] |
| LaBSE text mean | 30 s | 0.662 [0.651, 0.673] | 0.874 | 0.918 | 0.756 [0.747, 0.765] |
| LaBSE text mean | 1 min | 0.581 [0.570, 0.592] | 0.828 | 0.892 | 0.691 [0.682, 0.701] |
| LaBSE text mean | 5 min | 0.386 [0.372, 0.399] | 0.734 | 0.832 | 0.537 [0.525, 0.547] |
| BM25 text | paragraph | 0.859 [0.851, 0.867] | 0.957 | 0.974 | 0.902 [0.896, 0.909] |
| BM25 text | 30 s | 0.840 [0.832, 0.849] | 0.944 | 0.962 | 0.886 [0.880, 0.893] |
| BM25 text | 1 min | 0.830 [0.822, 0.838] | 0.946 | 0.966 | 0.881 [0.875, 0.888] |
| BM25 text | 5 min | 0.752 [0.741, 0.765] | 0.944 | 0.971 | 0.836 [0.828, 0.845] |

### Right article versus right document inside it

Full pool. "Top-1 in gold article": the top-ranked document comes from the
question's article. "Within-article": only the gold article's documents are
candidates. That pool shrinks from 84 documents to 1.5, so the column is not
comparable across durations (compare it with its chance level).

| Arm | Duration | Documents per article | Top-1 in gold article | Correct, given top-1 in gold article | Within-article Hits@1 | Within-article chance |
|---|---|---|---|---|---|---|
| CLASP mean | paragraph | 43.0 | 0.210 | 0.145 | 0.121 | 0.023 |
| CLASP mean | 30 s | 84.3 | 0.192 | 0.096 | 0.071 | 0.012 |
| CLASP mean | 1 min | 43.6 | 0.220 | 0.126 | 0.101 | 0.024 |
| CLASP mean | 5 min | 8.8 | 0.281 | 0.287 | 0.256 | 0.118 |
| CLASP mean | 30 min | 1.5 | 0.308 | 0.744 | 0.742 | 0.703 |
| LaBSE text mean | paragraph | 43.0 | 0.812 | 0.558 | 0.530 | 0.023 |
| LaBSE text mean | 30 s | 84.3 | 0.815 | 0.496 | 0.468 | 0.012 |
| LaBSE text mean | 1 min | 43.6 | 0.793 | 0.478 | 0.458 | 0.024 |
| LaBSE text mean | 5 min | 8.8 | 0.760 | 0.508 | 0.500 | 0.118 |
| LaBSE text mean | 30 min | 1.5 | 0.721 | 0.826 | 0.832 | 0.703 |

## SPIRAL (1,012 questions)

### Fixed pool of 49 (comparable across durations)

| Arm | Query | Duration | Hits@1 [95% CI] | Hits@5 | Hits@10 | MRR [95% CI] |
|---|---|---|---|---|---|---|
| CLASP mean | question | one recording | 0.098 [0.085, 0.113] | 0.320 | 0.494 | 0.223 [0.207, 0.238] |
| CLASP mean | question | 5 min | 0.057 [0.047, 0.069] | 0.232 | 0.384 | 0.163 [0.150, 0.176] |
| CLASP mean | question | 30 min | 0.030 [0.020, 0.041] | 0.137 | 0.285 | 0.116 [0.105, 0.127] |
| CLASP mean | key sentence | one recording | 0.111 [0.097, 0.126] | 0.347 | 0.524 | 0.240 [0.223, 0.257] |
| CLASP mean | key sentence | 5 min | 0.057 [0.046, 0.069] | 0.224 | 0.385 | 0.163 [0.149, 0.177] |
| CLASP mean | key sentence | 30 min | 0.038 [0.027, 0.049] | 0.162 | 0.298 | 0.124 [0.113, 0.137] |
| LaBSE text mean | question | one recording | 0.686 [0.664, 0.708] | 0.893 | 0.941 | 0.778 [0.760, 0.795] |
| LaBSE text mean | question | 5 min | 0.290 [0.268, 0.313] | 0.617 | 0.767 | 0.440 [0.419, 0.462] |
| LaBSE text mean | question | 30 min | 0.093 [0.077, 0.112] | 0.284 | 0.457 | 0.205 [0.189, 0.222] |
| LaBSE text mean | key sentence | one recording | 0.858 [0.842, 0.875] | 0.972 | 0.989 | 0.908 [0.897, 0.921] |
| LaBSE text mean | key sentence | 5 min | 0.398 [0.374, 0.423] | 0.743 | 0.860 | 0.551 [0.528, 0.572] |
| LaBSE text mean | key sentence | 30 min | 0.115 [0.096, 0.137] | 0.327 | 0.486 | 0.234 [0.216, 0.253] |
| BM25 text | question | one recording | 0.956 [0.946, 0.966] | 0.983 | 0.988 | 0.968 [0.960, 0.977] |
| BM25 text | question | 5 min | 0.917 [0.903, 0.931] | 0.969 | 0.981 | 0.942 [0.930, 0.953] |
| BM25 text | question | 30 min | 0.719 [0.690, 0.747] | 0.911 | 0.946 | 0.805 [0.784, 0.825] |
| BM25 text | key sentence | one recording | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 [1.000, 1.000] |
| BM25 text | key sentence | 5 min | 0.998 [0.997, 0.999] | 1.000 | 1.000 | 0.999 [0.998, 1.000] |
| BM25 text | key sentence | 30 min | 0.965 [0.954, 0.976] | 0.999 | 0.999 | 0.980 [0.974, 0.987] |

### Full pool (every document of that duration)

| Arm | Query | Duration | Documents | Hits@1 [95% CI] | Hits@5 | Hits@10 | MRR | Mean rank | Median rank |
|---|---|---|---|---|---|---|---|---|---|
| CLASP mean | question | one recording | 1,012 | 0.010 [0.004, 0.017] | 0.034 | 0.062 | 0.032 | 275.3 | 201 |
| CLASP mean | question | 5 min | 304 | 0.012 [0.006, 0.020] | 0.048 | 0.092 | 0.046 | 106.3 | 90 |
| CLASP mean | question | 30 min | 49 | 0.030 [0.020, 0.041] | 0.137 | 0.285 | 0.116 | 21.3 | 19 |
| CLASP mean | key sentence | one recording | 1,012 | 0.015 [0.008, 0.023] | 0.047 | 0.073 | 0.040 | 258.7 | 188 |
| CLASP mean | key sentence | 5 min | 304 | 0.015 [0.008, 0.023] | 0.044 | 0.093 | 0.047 | 104.0 | 89 |
| CLASP mean | key sentence | 30 min | 49 | 0.038 [0.027, 0.049] | 0.162 | 0.298 | 0.124 | 21.2 | 20 |
| LaBSE text mean | question | one recording | 1,012 | 0.327 [0.300, 0.356] | 0.567 | 0.678 | 0.442 | 39.6 | 4 |
| LaBSE text mean | question | 5 min | 304 | 0.118 [0.099, 0.138] | 0.293 | 0.403 | 0.214 | 41.9 | 17 |
| LaBSE text mean | question | 30 min | 49 | 0.093 [0.077, 0.112] | 0.284 | 0.457 | 0.205 | 15.5 | 12 |
| LaBSE text mean | key sentence | one recording | 1,012 | 0.576 [0.545, 0.605] | 0.791 | 0.859 | 0.676 | 10.6 | 1 |
| LaBSE text mean | key sentence | 5 min | 304 | 0.176 [0.154, 0.201] | 0.417 | 0.537 | 0.295 | 27.1 | 9 |
| LaBSE text mean | key sentence | 30 min | 49 | 0.115 [0.096, 0.137] | 0.327 | 0.486 | 0.234 | 14.2 | 11 |
| BM25 text | question | one recording | 1,012 | 0.863 [0.844, 0.885] | 0.947 | 0.960 | 0.900 | 7.6 | 1 |
| BM25 text | question | 5 min | 304 | 0.826 [0.803, 0.849] | 0.939 | 0.954 | 0.876 | 4.6 | 1 |
| BM25 text | question | 30 min | 49 | 0.719 [0.690, 0.747] | 0.911 | 0.946 | 0.805 | 2.8 | 1 |
| BM25 text | key sentence | one recording | 1,012 | 0.999 [0.997, 1.000] | 1.000 | 1.000 | 1.000 | 1.0 | 1 |
| BM25 text | key sentence | 5 min | 304 | 0.991 [0.985, 0.996] | 1.000 | 1.000 | 0.995 | 1.0 | 1 |
| BM25 text | key sentence | 30 min | 49 | 0.965 [0.954, 0.976] | 0.999 | 0.999 | 0.980 | 1.1 | 1 |

### By recording type, fixed-pool (49) Hits@1

| Arm | Query | Duration | All (1,012) | Lectures (350) | Conversations (338) | Meetings (324) |
|---|---|---|---|---|---|---|
| CLASP mean | question | one recording | 0.098 | 0.181 | 0.059 | 0.050 |
| CLASP mean | question | 5 min | 0.057 | 0.084 | 0.051 | 0.036 |
| CLASP mean | question | 30 min | 0.030 | 0.031 | 0.033 | 0.025 |
| CLASP mean | key sentence | one recording | 0.111 | 0.191 | 0.070 | 0.068 |
| CLASP mean | key sentence | 5 min | 0.057 | 0.082 | 0.054 | 0.035 |
| CLASP mean | key sentence | 30 min | 0.038 | 0.026 | 0.033 | 0.056 |
| LaBSE text mean | question | one recording | 0.686 | 0.828 | 0.664 | 0.556 |
| LaBSE text mean | question | 5 min | 0.290 | 0.335 | 0.321 | 0.209 |
| LaBSE text mean | question | 30 min | 0.093 | 0.091 | 0.101 | 0.086 |
| LaBSE text mean | key sentence | one recording | 0.858 | 0.949 | 0.840 | 0.780 |
| LaBSE text mean | key sentence | 5 min | 0.398 | 0.409 | 0.458 | 0.324 |
| LaBSE text mean | key sentence | 30 min | 0.115 | 0.106 | 0.133 | 0.105 |

## Max-sim versus mean pooling (2026-11-30)

Same documents, questions and pools as above. A document now scores the
cosine of its *best* piece instead of the cosine of its mean (CLASP's
`max_sim_similarity_matrix`, i.e. ColBERT MaxSim with one query vector):

- `clasp_max`: one fused CLASP vector per 20 s chunk. A partial last chunk is
  replaced by the full 20 s window that ends where the document ends.
- `clasp_max_padded`: CLASP's own chunking, with the short last chunk padded,
  kept to measure that artifact.
- `labse_text_max`: one LaBSE vector per transcript sentence, the text control.

Run on the 4090 with the official checkpoint; parity with CLASP's code OK on
both datasets; 34 min (Spoken-SQuAD) + 6 min (SPIRAL).
`results/pilot_4090_20261130-165916.tar.gz`, `runs/20261130-165934_*`
(Spoken-SQuAD) and `runs/20261130-173345_*` (SPIRAL).

### Spoken-SQuAD, fixed pool of 73 (chance 0.014)

Hits@1, 95% CI for CLASP max. Pieces per document (median): CLASP chunks
3 / 2 / 4 / 16 / 90, LaBSE sentences 4 / 2 / 5 / 24 / 132.

| Duration | CLASP mean | CLASP max | CLASP max, padded | LaBSE text mean | LaBSE text max | BM25 text |
|---|---|---|---|---|---|---|
| paragraph | 0.226 | **0.297** [0.287, 0.308] | 0.184 | 0.819 | 0.856 | 0.937 |
| 30 s | 0.223 | **0.297** [0.287, 0.307] | 0.209 | 0.832 | 0.857 | 0.923 |
| 1 min | 0.211 | **0.278** [0.268, 0.288] | 0.168 | 0.782 | 0.844 | 0.923 |
| 5 min | 0.231 | 0.214 [0.206, 0.223] | 0.143 | 0.666 | 0.796 | 0.903 |
| 30 min | 0.229 | 0.183 [0.173, 0.194] | 0.148 | 0.596 | 0.744 | 0.859 |

Paired differences on the same 5,342 questions (per-question fixed-pool
Hits@1; bootstrap 95% CI):

| Duration | CLASP max − mean | CLASP max − padded | LaBSE max − mean |
|---|---|---|---|
| paragraph | +0.071 [+0.063, +0.080] | +0.113 [+0.106, +0.121] | +0.036 [+0.030, +0.042] |
| 30 s | +0.074 [+0.066, +0.081] | +0.088 [+0.079, +0.096] | +0.026 [+0.021, +0.030] |
| 1 min | +0.067 [+0.059, +0.075] | +0.110 [+0.103, +0.118] | +0.062 [+0.055, +0.068] |
| 5 min | −0.017 [−0.025, −0.009] | +0.072 [+0.066, +0.078] | +0.130 [+0.120, +0.140] |
| 30 min | −0.046 [−0.058, −0.033] | +0.035 [+0.028, +0.042] | +0.148 [+0.134, +0.162] |

### SPIRAL, fixed pool of 49 (chance 0.020)

Hits@1 as question / key sentence. Pieces per document: CLASP chunks
5 / 15 / 91, LaBSE sentences 18.5 / 58 / 353.

| Duration | CLASP mean | CLASP max | CLASP max, padded | LaBSE text mean | LaBSE text max | BM25 text |
|---|---|---|---|---|---|---|
| one recording | 0.098 / 0.111 | 0.133 / 0.192 | 0.078 / 0.085 | 0.686 / 0.858 | 0.815 / 0.999 | 0.956 / 1.000 |
| 5 min | 0.057 / 0.057 | 0.068 / 0.123 | 0.046 / 0.072 | 0.290 / 0.398 | 0.733 / 0.998 | 0.917 / 0.998 |
| 30 min | 0.030 / 0.037 | 0.041 / 0.063 | 0.032 / 0.050 | 0.093 / 0.115 | 0.598 / 0.996 | 0.719 / 0.965 |

Paired, question as query: CLASP max − mean +0.035 [+0.020, +0.050] /
+0.011 [−0.004, +0.027] / +0.011 [−0.005, +0.027]; LaBSE max − mean +0.129 /
+0.443 / +0.505 (all intervals above zero). Key sentence as query: CLASP max −
mean +0.081 / +0.066 / +0.026, all above zero. The LaBSE max row for the key
sentence is trivially near 1.0: the query is one of the document's sentences.

Full pool (every recording's sentences compete, however they are grouped),
LaBSE text max, question: 0.591 / 0.592 / 0.598.

### What the max-sim run says

1. **The padded last chunk is a real artifact, everywhere.** End-aligned
   max-sim beats padded max-sim at every duration on both datasets: by 3.5 to
   11.3 points on Spoken-SQuAD, and up to 10.7 on SPIRAL. With padded chunks,
   max-sim *loses* to mean pooling at the paragraph (0.184 vs 0.226). With
   end-aligned chunks it *wins* (0.297 vs 0.226). ParaSpeechRAG concluded that
   chunking with max-sim hurts CLASP (0.547 vs 0.954 on its passage
   self-retrieval task) using padded chunks. On this task the sign flips once
   the artifact is removed. Check it on ParaSpeechRAG's own task before saying
   so there.
2. **For CLASP, max-sim helps when a document has few chunks and hurts when it
   has many**: +7 points up to 1 min (2–4 chunks), −1.7 at 5 min (16 chunks),
   −4.6 at 30 min (90 chunks). CLASP's chunk-level signal is weak. The gold
   chunk's cosine (0.08–0.11) sits below the best wrong document's best chunk
   (0.14), so a maximum over many chunks mostly rewards noise. The more chunks
   a wrong document has, the more chances one of them beats the gold. Mean
   pooling averages that noise away, and that is why it is flat.
3. **For text, max-sim beats mean everywhere, more so as documents grow**:
   +3.6 → +14.8 points on Spoken-SQuAD, +12.9 → +50.5 on SPIRAL. On SPIRAL's
   topically mixed 30 min documents it turns a collapse (mean 0.093) into a
   moderate loss (max 0.598). With the encoder held fixed, changing only the
   pooling rule recovers most of the duration loss. That is the pilot's
   reading 2 (it is the pooling rule), now shown directly.
4. **Under max-sim, what remains of the duration effect is pool size, not
   representation.** In the full pool, LaBSE max on SPIRAL is flat with
   duration (0.591 / 0.592 / 0.598). The same sentences compete however they
   are grouped. The fixed pool of 49 documents holds ~900 competing sentences
   at one recording but ~18,000 at 30 min, and that alone produces the decline
   from 0.815 to 0.598 (at 30 min the fixed pool *is* the full pool, so
   0.598 = 0.598). A fixed number of documents is the right control for
   one-vector-per-document retrieval and the wrong one for multi-vector
   retrieval, which should be compared at equal content. Stage 2's haystacks
   do that: equal minutes of audio, equal windows.
5. **Implication.** Scoring a long recording by its best segment is the right
   default, but only for an encoder whose segment-level signal clears the
   noise. CLASP's does not. A stronger encoder (stage 2; SENSE's first numbers
   are close to BM25 on gold text) is what makes segment-level scoring pay off
   at length.

## Latent space

Computed on the document embeddings of each duration.

- *Pairwise cosine*: mean cosine between distinct documents. 1.0 is collapse.
- *Distance to centroid*: mean distance of the unit-norm documents to their
  mean.
- *Effective rank*: exp(entropy) of the singular-value spectrum of the
  centred, unit-norm embeddings (Roy & Vetterli 2007). It is bounded by the
  document count, so the comparable column is the one on random subsets of
  the pool size (73 for Spoken-SQuAD, 49 for SPIRAL; mean of 50 draws).
- *Top-1 variance*: share of variance on the first principal direction.
- *Raw norm*: norm of the pooled embedding before normalisation.

| Dataset | Arm | Duration | Documents | Pairwise cosine | Distance to centroid | Effective rank (all) | Effective rank (pool-size subsets) | Top-1 variance (all) | Top-1 variance (subsets) | Raw norm |
|---|---|---|---|---|---|---|---|---|---|---|
| Spoken-SQuAD | CLASP mean | paragraph | 2,064 | 0.892 | 0.321 | 167.2 | 53.6 | 0.169 | 0.176 | 127.48 |
| Spoken-SQuAD | CLASP mean | 30 s | 4,047 | 0.863 | 0.362 | 181.4 | 55.5 | 0.135 | 0.157 | 126.70 |
| Spoken-SQuAD | CLASP mean | 1 min | 2,091 | 0.900 | 0.311 | 163.9 | 53.4 | 0.173 | 0.186 | 127.39 |
| Spoken-SQuAD | CLASP mean | 5 min | 423 | 0.954 | 0.210 | 112.1 | 47.8 | 0.199 | 0.211 | 129.36 |
| Spoken-SQuAD | CLASP mean | 30 min | 73 | 0.968 | 0.173 | 41.8 | 41.8 | 0.268 | 0.268 | 129.95 |
| Spoken-SQuAD | LaBSE text mean | paragraph | 2,064 | 0.317 | 0.824 | 365.8 | 65.2 | 0.045 | 0.067 | 0.74 |
| Spoken-SQuAD | LaBSE text mean | 30 s | 4,047 | 0.266 | 0.856 | 400.2 | 66.1 | 0.036 | 0.057 | 0.82 |
| Spoken-SQuAD | LaBSE text mean | 1 min | 2,091 | 0.338 | 0.812 | 366.2 | 65.0 | 0.046 | 0.067 | 0.72 |
| Spoken-SQuAD | LaBSE text mean | 5 min | 423 | 0.498 | 0.705 | 207.2 | 60.8 | 0.077 | 0.096 | 0.58 |
| Spoken-SQuAD | LaBSE text mean | 30 min | 73 | 0.599 | 0.626 | 56.1 | 56.1 | 0.108 | 0.108 | 0.53 |
| SPIRAL | CLASP mean | one recording | 1,012 | 0.939 | 0.242 | 155.3 | 38.5 | 0.184 | 0.206 | 121.37 |
| SPIRAL | CLASP mean | 5 min | 304 | 0.983 | 0.127 | 118.7 | 38.6 | 0.192 | 0.210 | 121.71 |
| SPIRAL | CLASP mean | 30 min | 49 | 0.998 | 0.048 | 38.6 | 38.6 | 0.186 | 0.186 | 122.12 |
| SPIRAL | LaBSE text mean | one recording | 1,012 | 0.630 | 0.601 | 317.2 | 42.6 | 0.159 | 0.175 | 0.53 |
| SPIRAL | LaBSE text mean | 5 min | 304 | 0.861 | 0.367 | 189.6 | 43.1 | 0.130 | 0.150 | 0.45 |
| SPIRAL | LaBSE text mean | 30 min | 49 | 0.976 | 0.153 | 43.6 | 43.6 | 0.134 | 0.134 | 0.42 |

**Contraction against 1/√n on SPIRAL.** Distance to centroid relative to one
recording, next to what averaging n independent vectors would give:

| Duration | Recordings per document (n) | 1/√n | CLASP mean | LaBSE text mean |
|---|---|---|---|---|
| one recording | 1.0 | 1.00 | 1.00 | 1.00 |
| 5 min | 3.3 | 0.55 | 0.53 | 0.61 |
| 30 min | 20.7 | 0.22 | 0.20 | 0.25 |

On Spoken-SQuAD, where a document's chunks come from one article, the
contraction is much slower: relative to 30 s documents, CLASP's distance to
the centroid is ×0.58 at 5 min and ×0.48 at 30 min, against 0.32 and 0.13 for
independent vectors (n = 10 and 60).

**Query-document cosines.** Mean cosine between a query and its gold document,
mean cosine to its best-scoring wrong document, and the mean of the
difference (positive = the gold wins on average):

| Dataset | Arm | Query | Duration | Gold cosine | Best negative cosine | Margin |
|---|---|---|---|---|---|---|
| Spoken-SQuAD | CLASP mean | question | paragraph | 0.066 | 0.126 | -0.060 |
| Spoken-SQuAD | CLASP mean | question | 30 s | 0.072 | 0.146 | -0.073 |
| Spoken-SQuAD | CLASP mean | question | 1 min | 0.060 | 0.114 | -0.054 |
| Spoken-SQuAD | CLASP mean | question | 5 min | 0.045 | 0.071 | -0.026 |
| Spoken-SQuAD | CLASP mean | question | 30 min | 0.038 | 0.049 | -0.010 |
| Spoken-SQuAD | LaBSE text mean | question | paragraph | 0.461 | 0.474 | -0.013 |
| Spoken-SQuAD | LaBSE text mean | question | 30 s | 0.454 | 0.479 | -0.025 |
| Spoken-SQuAD | LaBSE text mean | question | 1 min | 0.449 | 0.477 | -0.028 |
| Spoken-SQuAD | LaBSE text mean | question | 5 min | 0.439 | 0.458 | -0.019 |
| Spoken-SQuAD | LaBSE text mean | question | 30 min | 0.425 | 0.407 | +0.019 |
| SPIRAL | CLASP mean | question | one recording | 0.033 | 0.087 | -0.054 |
| SPIRAL | CLASP mean | question | 5 min | 0.019 | 0.044 | -0.025 |
| SPIRAL | CLASP mean | question | 30 min | 0.014 | 0.022 | -0.008 |
| SPIRAL | CLASP mean | key sentence | one recording | -0.012 | 0.040 | -0.053 |
| SPIRAL | CLASP mean | key sentence | 5 min | -0.029 | -0.005 | -0.024 |
| SPIRAL | CLASP mean | key sentence | 30 min | -0.034 | -0.026 | -0.008 |
| SPIRAL | LaBSE text mean | question | one recording | 0.456 | 0.482 | -0.026 |
| SPIRAL | LaBSE text mean | question | 5 min | 0.405 | 0.446 | -0.041 |
| SPIRAL | LaBSE text mean | question | 30 min | 0.387 | 0.406 | -0.018 |
| SPIRAL | LaBSE text mean | key sentence | one recording | 0.524 | 0.515 | +0.009 |
| SPIRAL | LaBSE text mean | key sentence | 5 min | 0.460 | 0.490 | -0.030 |
| SPIRAL | LaBSE text mean | key sentence | 30 min | 0.437 | 0.454 | -0.017 |

## Reading the numbers

1. **Retrieval falls with duration under mean pooling.** On SPIRAL, CLASP
   goes 0.098 → 0.057 → 0.030 with the question as query (chance 0.020, inside
   the interval at 30 min). Mean-pooled LaBSE text goes 0.686 → 0.093 (−86%).
2. **The pooling rule is what fails, not the audio encoder alone.** Mean-pooled
   gold text falls as far as mean-pooled audio. BM25, which does not average,
   loses 25% on SPIRAL with the question and 3% with the key sentence.
3. **Topical mixing decides how fast.** At 30 min, mean-pooled text keeps
   0.596 on Spoken-SQuAD (one article per document, pool 73) and 0.093 on
   SPIRAL (21 unrelated recordings per document, pool 49).
4. **The latent space contracts, it does not flatten.** On SPIRAL the
   documents move toward the centroid at about 1/√n while the effective rank
   at equal n stays put (CLASP 38.5 → 38.6). At 30 min the mean pairwise
   cosine of CLASP documents is 0.998. On Spoken-SQuAD the contraction is
   slower and the effective rank falls instead (55.5 → 41.8 of 73), as
   documents of one article cluster.
5. **CLASP sits at a floor on text → audio retrieval.** On Spoken-SQuAD it is
   flat across the five durations (0.211–0.231 at pool 73) because it finds
   the right article for only 19–31% of questions. On SPIRAL the key sentence
   barely helps it (0.111 against 0.098 for the question), so the floor is not
   about question style. It does about three times better on lectures (0.181)
   than on conversations (0.059) or meetings (0.050).

## Limits

- CLASP never exceeds 0.231 (Spoken-SQuAD, pool 73) or 0.111 (SPIRAL, pool
  49), so the audio curve has little room to fall. The evidence for H2.1 is
  the SPIRAL curves and the text arms.
- One checkpoint (the released one), one pooling rule (mean). No arm yet
  shows that a different pooling of the same audio features recovers the
  loss.
- Both datasets are synthetic speech. SPIRAL's sessions are one random order
  (seed 0).
- SPIRAL gives no timestamps inside a recording, so its shortest document is a
  whole recording (87 s), itself a mean over about 5 chunks and about 18
  sentences.
- The two datasets use different pool sizes (73 and 49), so comparisons
  between them are indicative.

## Appendix

### First run, 3 articles (Mac, 2026-11-09)

629 questions, fixed pool 27 (chance 0.037). Superseded by the 48-article
runs. Here the pool is mostly same-topic, the likely reason CLASP falls with
duration in this run and not on 48 articles.

| Arm | Duration | Documents | Fixed-pool (27) Hits@1 [95% CI] | Fixed-pool MRR | Full-pool Hits@1 | Pairwise cosine |
|---|---|---|---|---|---|---|
| CLASP mean | paragraph | 144 | 0.183 [0.158, 0.209] | 0.351 | 0.065 | 0.892 |
| CLASP mean | 30 s | 271 | 0.202 [0.179, 0.226] | 0.372 | 0.041 | 0.876 |
| CLASP mean | 1 min | 135 | 0.154 [0.133, 0.175] | 0.317 | 0.045 | 0.909 |
| CLASP mean | 5 min | 27 | 0.110 [0.086, 0.135] | 0.288 | 0.110 | 0.963 |
| LaBSE text mean | paragraph | 144 | 0.683 [0.654, 0.711] | 0.795 | 0.429 | 0.382 |
| LaBSE text mean | 30 s | 271 | 0.679 [0.650, 0.706] | 0.791 | 0.362 | 0.323 |
| LaBSE text mean | 1 min | 135 | 0.614 [0.582, 0.643] | 0.747 | 0.351 | 0.423 |
| LaBSE text mean | 5 min | 27 | 0.417 [0.378, 0.455] | 0.603 | 0.417 | 0.617 |
| BM25 text | paragraph | 144 | 0.858 [0.838, 0.879] | 0.910 | 0.677 | – |
| BM25 text | 30 s | 271 | 0.841 [0.816, 0.863] | 0.892 | 0.606 | – |
| BM25 text | 1 min | 135 | 0.830 [0.808, 0.853] | 0.890 | 0.636 | – |
| BM25 text | 5 min | 27 | 0.731 [0.696, 0.765] | 0.833 | 0.731 | – |

### Reproducing

```sh
uv pip install -e ".[dev,cascade,clasp]"
uv run python scripts/download_spiral.py
uv run python scripts/build_longaudio.py    --config configs/spiral_pilot.yaml
uv run python scripts/run_duration_pilot.py --config configs/spiral_pilot.yaml
# Spoken-SQuAD: configs/duration_pilot.yaml
# Both, end to end on the 4090: bash scripts/run_pilot_4090.sh
```

The article split, the by-type table and the distance to centroid are not
written by `run_duration_pilot.py`. They were computed afterwards from each
run's `embeddings.npz`, `ids.json` and the gold file.
