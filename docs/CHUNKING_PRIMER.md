# Chunking long audio: a primer

For the Notion card "Testar chunking básico em documentos longos". Written
2026-12-07. It explains the ideas, says what our own runs already show, and
gives a reading list in order, with what to look for in each.

## 1. What chunking is, here

A question about a 45-minute interview has an answer that lasts a few seconds
(CORAAL's median gold span is 8.4 s). No encoder turns 45 minutes into one
vector that still "contains" those seconds: in the pilot, mean pooling over a
long document flattened out. So the recording is cut into **chunks**, each
chunk is embedded, the question is compared with every chunk, and the best
chunks go to the generator. That is RAG with audio as the document.

How you cut decides three things at once:

1. **What can be found.** The chunk is the retrieval unit. An answer cut in
   half by a boundary may not be found at all.
2. **What competes.** More and smaller chunks give a wrong chunk more chances
   to outscore the right one.
3. **What the generator hears.** In stage 2 the same 30 s windows are also the
   context unit: the top 3, merged.

## 2. The ideas to have in your head

- **Size.** Small chunks match precisely but carry little context, and there
  are more of them to beat. Large chunks carry context but dilute the answer:
  8 s of answer is a quarter of a 30 s window and 3% of a 5 min chunk. The best
  size depends on the data and on the model (reading 4).
- **Overlap (hop, stride).** Overlapping windows make it less likely that the
  answer straddles a boundary, at the cost of more chunks. Our 30 s windows
  every 15 s double the count. With hop = window, nothing overlaps.
- **Where boundaries go.** Fixed time windows ignore the content.
  Structure-based boundaries follow the speech: sentences, speaker turns,
  paragraphs, topics, or pauses found by voice activity detection (VAD).
  *Semantic* chunking puts a boundary where the meaning shifts, measured as the
  embedding distance between consecutive sentences. One fact from our builds: on
  CORAAL, 78% of answer-span edges fall at a pause, against 43% of random
  points, so boundaries at pauses should cut fewer answers.
- **From frames to one vector per chunk (pooling).** Mean pooling averages
  (CLASP), attention pooling learns the weights (SENSE), and last-token pooling
  takes the LLM's final state after a prompt (LCO, Ovis).
- **From many chunks to one score per document.** Either one vector per
  document (mean pooling) or the best chunk's score (*max-sim*). ColBERT goes
  further: one vector per token, each query token matched to its best document
  token (reading 8).
- **Context loss.** A chunk embedded alone forgets the rest of the recording:
  "he moved there in '68" (who? where?). Fixes: overlap; prepend a short
  summary of the document to each chunk before embedding (*contextual
  retrieval*, reading 2); run the model over the whole document and pool per
  chunk afterwards (*late chunking*, reading 6); or summaries at several levels
  (RAPTOR, Sarthi et al., ICLR 2024).
- **Train–test mismatch.** Encoders are trained on inputs of a certain length:
  SENSE on Common Voice clips of a few seconds, CLASP on whole paragraphs, LCO
  and Ovis on up to 300 s with a prompt. Chunks of other lengths are out of
  distribution. The pilot saw one case: padding CLASP's short last chunk cost
  3.5–11 points.
- **Measuring.** Hits@1 asks whether the top chunk is relevant. In our code a
  window is relevant if it overlaps the gold span by 2 s, or by the whole span
  if it is shorter. Chunk-level metrics hide how much useless material comes
  with the answer; Chroma's token-level IoU measures that for text (reading 1).
  Our audio analogue is the seconds of audio delivered per question (`audio_s`
  in the RAG runs).
- **Cost.** The number of chunks times the embedding cost per chunk, plus the
  index. Stage 2's 30 s windows cost about 15 s of 4090 time per hour of audio
  for LCO or Ovis, and 31 s for SENSE.

## 3. What the card asks, and what our runs already show

| The card asks | Already known | What the run adds |
|---|---|---|
| Fixed windows, with and without overlap | Only 30 s every 15 s (stage 2) | Windows of 10–60 s, hop = window or half of it, for each encoder |
| Splits by sentence or paragraph | Pilot, text side: LaBSE per sentence with max-sim beat mean pooling by 4–51 points | Audio cut at sentences (Spoken-SQuAD, SPIRAL), speaker turns (CORAAL) or pauses (VAD) |
| Comparison with whole-document mean pooling and max-sim | Pilot, CLASP: max-sim +7 points up to 1 min, −2 to −5 at 5–30 min | The same comparison on CORAAL, and for SENSE, LCO and Ovis |
| Where each fails: evidence cut at a boundary | Not measured | Share of gold spans cut by a boundary, per chunker, and Hits@1 on those questions |
| Where each fails: loss of the document's context | Not measured | Errors where the gold window *was* retrieved, by chunk size |
| Where each fails: the model never saw excerpts in training | Pilot: padded last chunk −3.5 to −11 points. Stage 2b: SENSE's and Ovis's audio towers lose 16–19 points on spontaneous speech | Hits@1 by chunk length, per encoder: each one's best size |

## 4. Reading list, in order

About two to three days. Practical pieces first, then the papers, then speech.

### A. Start here (about 2 hours)

1. **Chroma, "Evaluating Chunking Strategies for Retrieval"** (Smith and
   Troynikov, 2024). <https://research.trychroma.com/evaluating-chunking>.
   The clearest walk-through of chunk size and overlap, and of scoring
   chunking by tokens (IoU, precision, recall) instead of by whole document.
   Look for: popular default settings doing worse than simple splitters set
   sensibly; how token IoU would become seconds of audio.
2. **Anthropic, "Introducing Contextual Retrieval"** (2024).
   <https://www.anthropic.com/news/contextual-retrieval>. The context-loss
   problem in one concrete example, and a fix: prepend 50–100 tokens of
   document context to each chunk before embedding it and indexing it for BM25.
   Look for: the top-20 failure rate falling from 5.7% to 3.7% with contextual
   embeddings, and to 2.9% with contextual BM25 too; why lexical and dense
   retrieval combine well.

### B. The core papers (about a day)

3. **Qu, Tu and Bao, "Is Semantic Chunking Worth the Computational Cost?"**
   Findings of NAACL 2025. <https://arxiv.org/abs/2410.13070>. The card's
   question, for text: do smarter boundaries beat fixed-size chunks? Mostly not
   by enough to pay for themselves. Read it as a template for our experiment:
   the datasets, the chunkers, and how it separates finding the document from
   finding the evidence.
4. **Bhat et al., "Rethinking Chunk Size for Long-Document Retrieval: A
   Multi-Dataset Analysis"** (2025). <https://arxiv.org/abs/2505.21700>.
   Fixed-size chunks from 64 to 1,024 tokens, six datasets, two embedding
   models: the best size depends on both. SQuAD barely cares; NarrativeQA needs
   large chunks. Expect the same with our encoders. Some of its long documents
   are built by joining short ones, the setup stage 2 warns about.
5. **Chen et al., "Dense X Retrieval: What Retrieval Granularity Should We
   Use?"** EMNLP 2024. <https://arxiv.org/abs/2312.06648>. Passages vs.
   sentences vs. *propositions* (single facts) as the retrieval unit: the unit
   matters as much as the model. In audio, the closest thing to a proposition
   is the answer span.
6. **Günther et al., "Late Chunking: Contextual Chunk Embeddings Using
   Long-Context Embedding Models"** (Jina AI, 2024).
   <https://arxiv.org/abs/2409.04701>, code at
   <https://github.com/jina-ai/late-chunking>. Embed the whole document first,
   then mean-pool the token states per chunk, so each chunk's vector has seen
   its neighbours. No training needed. For us: LCO and Ovis could read 300 s at
   once and pool per 30 s window. That needs mean pooling over audio tokens
   instead of their last token, which changes the model, so it belongs to the
   adaptations card.
7. **Merola and Singh, "Reconstructing Context: Evaluating Advanced Chunking
   Strategies for Retrieval-Augmented Generation"** (ECIR 2025 workshop).
   <https://arxiv.org/abs/2504.19754>. Late chunking against contextual
   retrieval in one RAG pipeline: contextual retrieval keeps more meaning, late
   chunking is cheaper.
8. **Khattab and Zaharia, "ColBERT: Efficient and Effective Passage Search via
   Contextualized Late Interaction over BERT"** SIGIR 2020.
   <https://arxiv.org/abs/2004.12832>. Where max-sim comes from. Sections 1–3
   are enough. Our pilot's max-sim is the case with one query vector.

### C. Speech (about a day)

9. **Lee, Glass, Lee and Chan, "Spoken Content Retrieval—Beyond Cascading
   Speech Recognition with Text Retrieval"** IEEE/ACM TASLP 23(9), 2015. Free
   copy: <https://speech.ee.ntu.edu.tw/~tlkagk/paper/Overview.pdf>. The survey
   of spoken content retrieval before speech embeddings: why "ASR, then text
   search" loses information, and what the field tried instead. Read the
   introduction and skim the rest for the map.
10. **Garofolo, Auzanne and Voorhees, "The TREC Spoken Document Retrieval Track:
    A Success Story"** RIAO 2000. TREC-8 version:
    <https://trec.nist.gov/pubs/trec8/papers/trec8-sdr-overview.pdf>. The first
    large benchmark of retrieval from broadcast audio. Look for the condition
    without story boundaries, where systems had to find the right place in
    continuous audio: our problem, 25 years earlier.
11. **Bain et al., "WhisperX: Time-Accurate Speech Transcription of Long-Form
    Audio"** Interspeech 2023. <https://arxiv.org/abs/2303.00747>. A
    speech-native way to cut long audio: voice activity detection, then "cut &
    merge" at pauses into pieces of up to 30 s. A ready recipe for a
    pause-based chunker.
12. **Malioutov and Barzilay, "Minimum Cut Model for Spoken Lecture
    Segmentation"** COLING-ACL 2006, <https://aclanthology.org/P06-1004/>, and
    **Hearst, "TextTiling: Segmenting Text into Multi-paragraph Subtopic
    Passages"** Computational Linguistics 23(1), 1997,
    <https://aclanthology.org/J97-1003/>. Topic segmentation: how to find
    "paragraphs" in speech, which has none. Optional; read them if topic-based
    chunks look worth a try.
13. **Ours already:** SpeechRAG (Min et al., ICASSP 2025,
    <https://arxiv.org/abs/2412.16500>) takes spoken passages of about 60 s as
    given, and CLSR's long-form test ([PAPERS.md](PAPERS.md)) cuts 30 min
    Spoken Wikipedia documents into 40 s segments. Neither tests the choice.

### D. Recent long-audio RAG (2026; found, not yet read)

For the paper's related work and the "Mapear sistemas" card.

- **PlanRAG-Audio** (Someki et al., Findings of ACL 2026,
  <https://arxiv.org/abs/2605.20414>). Its retrieval units come from ASR
  segments, speaker diarization, and sliding windows for sound events, and an
  LLM plans a query over them.
- **GRGA, with the LongAudioQA dataset** (Tang et al., Findings of ACL 2026,
  <https://aclanthology.org/2026.findings-acl.1038/>). Long meeting audio, cut
  by speaker diarization and retrieved through a graph by a planning agent.
- **"Chunking Strategies for Multimodal AI Systems"** (survey, 2025,
  <https://arxiv.org/abs/2512.00185>). Covers audio, including silence-based
  segmentation.
- **Conti et al., "Context is Gold to find the Gold Passage"** (EMNLP 2025,
  <https://arxiv.org/abs/2505.24782>). The ConTEB benchmark: do chunk
  embeddings use their document's context?

## 5. Check yourself

1. With 30 s windows and no overlap, how often is an 8 s answer cut by a
   boundary? With a 15 s hop? *About 8/30 ≈ 27% of the time. With a 15 s hop,
   never: some window always holds it whole, since 8 s ≤ 30 − 15 s.*
2. Max-sim scores a document by its best chunk. Why can it get worse as
   documents get longer? *Each wrong document gets more chances for one chunk
   to beat the gold by noise (pilot, "What the max-sim run says", point 2).*
3. Late chunking mean-pools token states per chunk. Why don't LCO and Ovis fit
   as they are? *Their vector is the last token's state after a prompt that
   follows the audio. It summarizes everything before it, so there is no
   per-window state to pool without changing the model.*
4. Why might sentence-sized chunks help SENSE more than LCO? *SENSE was trained
   on clips of a few seconds; LCO and Ovis take up to 300 s. A hypothesis to
   test, not a fact.*
5. Does diluting the answer (8 s inside 90 s of context) hurt our generator?
   *Not yet: in stage 2, accuracy when the gold window is in the top 3 matches
   the oracle (0.73–0.78 on CORAAL against 0.773). Retrieval, not dilution, is
   the bottleneck for now.*
