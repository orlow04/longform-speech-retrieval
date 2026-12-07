# Pipeline

What runs, on what, with which models, and what every embedding is. Set
2026-11-30. The plan and the results live in [PLAN.md](PLAN.md) and
[PILOT.md](PILOT.md); this file is the map.

**Nothing in this pipeline is trained.** Every model is a released checkpoint,
loaded frozen (`lsr.obs.freeze`: eval mode, gradients off) and run under
`torch.inference_mode`. The trace reads the trainable-parameter count back from
each model as it loads, and it says "frozen" only when that count is zero. The
only CLASP part that was ever trained, its 6.3 M fusion head, was trained by
CLASP's authors. Heavy work runs on the 4090, one model in GPU memory at a time.
The CPU does BM25, ranking and metrics. The Mac runs smoke tests only.

## Stage 2, end to end

![Stage 2 pipeline](pipeline.svg)

Every dataset gets the same task: find the window that holds the answer inside
the question's own recording, then answer from what was found. The haystack
crop (5 or 30 min, gold inside) controls how much audio competes. It changes
which windows are candidates, not how any window is embedded.

## What each tower computes

![Inside the encoders](pipeline_encoders.svg)

| Arm | Audio (document) side | Text (query) side | Space |
|---|---|---|---|
| SENSE | 30 s window → 80-mel fbank, 2 frames stacked [1,500 × 160] → w2v-BERT 2.0, 24 layers [1,500 × 1,024] → attention pooling [1,024] → L2 | question → bge-m3 dense (CLS) → L2. bge-m3 is SENSE's teacher. | 1,024 |
| LCO, Ovis | 30 s window → 128-mel [128 × 3,000] → Qwen2.5-Omni audio encoder, 32 layers, 25 tokens/s [750 × 2,048] → 36-layer LLM with the prompt → last token's final hidden state → L2 | the question inside the same prompt template → same LLM → last token → L2 | 2,048 |
| CLASP | 20 s chunks → HuBERT-large frame mean [1,024] and EfficientNet-B7 logits of the log-STFT image [1,000] → mean over chunks → fusion MLP → [768] → L2 | question → LaBSE → L2 | 768 |
| Cascade | whole recording → Whisper large-v3-turbo, long-form → timed segments → window text → BM25 terms, or BGE-base [768] → L2 | question (+ BGE query prefix) | 768 or sparse |

Feature extraction (fbank, mel, STFT image, chunking) runs on the CPU inside
each processor. Model forwards run on the GPU. The Qwen-Omni processor caps
audio at 300 s, so LCO and Ovis embed at most 5 min per pass, and longer input
raises an error instead of being cut. LCO's prompt is published ("Summarize the
above audio in one word:"). Ovis's is not, so its format is chosen on
LibriSpeech dev-clean (`scripts/check_embedders.py`).

## Stage 2b additions

- **Assembled CORAAL** (`filler: other`): a haystack of 19 or 119 windows,
  made of a 90 s gold block from the question's recording plus 90 s blocks from
  other speakers' interviews. No new embeddings: the windows are the same ones,
  regrouped. For `full_audio`, the blocks are joined into one clip.
- **Text side of each embedder** (`<embedder>_text_clean|asr`): the window's
  gold or Whisper transcript goes through the embedder's own text tower,
  document side, with no query instruction. For SENSE that tower is bge-m3; for
  LCO and Ovis it is the same Qwen-Omni LLM with its text prompt. The question
  vectors are the audio arm's, so only the document modality changes.
- **Judge v2**: P("correct") against P("incorrect") for the first reply token,
  instead of yes/no. Its grades go to `grades_v2.jsonl`, and label-free checks
  to `judge_check_v2.json`. Tried and not adopted: against CORAAL's transcripts
  it fails correct short answers, so v1 stays the reported grader
  ([STAGE2.md](STAGE2.md), "Grader v2").

## Stage 1, the pilot: how a long document becomes a score

![Mean pooling versus max-sim](pipeline_pooling.svg)

Documents of a paragraph, 30 s, 1, 5 or 30 min. Mean pooling gives one vector
per document. Max-sim keeps one vector per 20 s chunk and scores the best one.
Results: [PILOT.md](PILOT.md), "Max-sim versus mean pooling".

## Models

| Role | Checkpoint | Params | Runs on | Used in |
|---|---|---|---|---|
| SENSE audio tower | LIA-AvignonUniversity/SENSE @7ea6b612 | 580 M | 4090, fp32 | stage 2 retrieval |
| SENSE text tower | BAAI/bge-m3 (dense) | 568 M | 4090 | stage 2 retrieval |
| LCO embedder | LCO-Embedding/LCO-Embedding-Omni-3B @73434565 | 4.39 B (measured; incl. an unused vision tower) | 4090, bf16 | stage 2 retrieval |
| Ovis embedder | ATH-MaaS/Ovis-Omni-Embedding-3B @9726d1ad, thinker only | 4.39 B (measured) | 4090, bf16 | stage 2 retrieval |
| CLASP audio | HuBERT-large + EfficientNet-B7 + fusion MLP (official, sha256 9ad6954a…) | 316 M + 66 M + 6.3 M | 4090 | pilot; stage 2 if enabled |
| CLASP text | sentence-transformers/LaBSE | 471 M | 4090 | pilot |
| ASR | openai/whisper-large-v3-turbo | 809 M | 4090, fp16 | cascade arms; SPIRAL key-sentence timing |
| Dense text | BAAI/bge-base-en-v1.5 | 109 M | 4090 | dense arms |
| Sparse text | BM25, no model | – | CPU | BM25 arms |
| Generator | mistralai/Voxtral-Mini-3B-2507 | 4.68 B | 4090, bf16 | stage 2 generation |
| Judge | Qwen/Qwen2.5-7B-Instruct | 7.62 B | 4090, bf16 | stage 2 grading |

Counts come from the checkpoints' metadata. CLASP's fusion head is counted from
the official file, and HuBERT-large's is the published figure. The trace
records the exact count of whatever was loaded.

## Data

| Dataset | What it is | Size | Gold | Reference for grading |
|---|---|---|---|---|
| CORAAL-QA | real sociolinguistic interviews (CORAAL, CC BY-NC-SA 4.0) | 143 recordings, mostly over 45 min; 1,946 questions | labelled span, ≈ 8 s | the gold span's transcript |
| Spoken-SQuAD dev | TTS sentences joined in article order | 48 recordings, median 43 min; 5,342 questions | the answer's sentence | SQuAD annotator answers |
| SPIRAL | TTS lectures, conversations and meetings (GPT-4o scripts) joined in shuffled order | 1,012 recordings, 24.7 h, in 25 sessions; 1,012 questions | key sentence, timed by Whisper | the correct choice |
| LibriSpeech dev-clean | read speech; no test set uses it | 1,000 utterances | its own transcript | wiring check; picks Ovis's format |

## Phases

| Phase | Script | Runs on | Input → output |
|---|---|---|---|
| Build | `build_longaudio.py` | CPU (GPU for SPIRAL timing) | audio + annotations → `recordings.jsonl`, `questions.jsonl` (gold span in s, answers), timed transcripts |
| Check | `check_embedders.py` | 4090 | 1,000 utterances → each embedder's text and audio vectors → Hits@1; Ovis format |
| Embed | `run_longaudio.py` | 4090, one model at a time | every 30 s window → [windows × d] per recording (cached); every question → [questions × d] |
| ASR | `run_longaudio.py` | 4090 | recordings → timed segments → window text |
| Score, rank | `run_longaudio.py` | CPU | cosine (or BM25) [questions × windows] → rank inside each haystack → Hits@1, MRR; top-5 and crop per question |
| Generate | `run_rag.py` | 4090 | question + context (none, 30 s, ≤ 90 s, or 300–1,800 s of audio, or text) → short answer, with the seconds of audio heard |
| Judge | `run_rag.py` | 4090, then CPU | answer + reference → P(yes) → accuracy, EM / F1, accuracy given a retrieval hit |
| Pilot | `run_duration_pilot.py` | 4090 | documents → CLASP chunk features (HuBERT [K, 1,024], image [K, 1,000]) → mean or per-chunk fusion [·, 768]; LaBSE queries [Q, 768] → cosine / max-sim → full- and fixed-pool Hits@1 |

## Observability

`lsr.obs` records every run. A script calls `obs.start(name)`; each backend
records into that trace as it loads a model; each phase records its steps; the
script writes the trace next to its results:

- `runs/<stamp>_longaudio_pipeline.{md,json}`
- `runs/<stamp>_duration_pilot_pipeline.{md,json}`
- `runs/<stamp>_embedder_check_pipeline.{md,json}`
- `runs/<stamp>_rag/pipeline_<stamp>.{md,json}`

What it records:

- **models**: role, checkpoint, revision, architecture, parameter count,
  trainable count, device, dtype;
- **data**: per build, recordings, hours, kind, questions, windows, and
  questions kept at each haystack length;
- **steps**: phase, input, operation, and output. Embedding outputs carry their
  shape, dtype, mean norm, and mean pairwise cosine, which shows how bunched
  the vectors are. Steps also carry timings.

The same lines print as the run goes:

```
[model] embed:sense/audio  LIA-AvignonUniversity/SENSE@7ea6b612  580.5M params, 0 trainable (frozen)  mps/float32
[step]  embed | sense | spiral_smoke_sentence: 216 windows of 30 s (cached) -> [216, 1024] float32, |x| 1.000, mean pairwise cos 0.59
[step]  rank | sense | spiral_smoke_sentence: 22 questions in L1800 haystacks (~119 windows each) -> Hits@1 1.000
[step]  context | rag_audio | 18 items -> audio delivered: mean 72 s, max 90 s
```
