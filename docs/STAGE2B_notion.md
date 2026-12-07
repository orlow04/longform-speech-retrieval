# Stage 2b: native or style, model size, and the grader

Box run 2026-12-03 (RTX 4090, 1 h). It reuses stage 2's embeddings and answers; nothing was trained. Full results: docs/STAGE2.md, "Stage 2b".

## Questions

1. Is CORAAL different from the joined datasets because its recordings are native, or because its speech is spontaneous?
2. Does audio really beat text, or was that a bigger model?
3. Does a new grader prompt fix the grading of yes/no questions?

## Answers

- **Speech style, not nativeness.** CORAAL joined from other speakers' interviews ranks and separates the encoders like native CORAAL. A new dataset needs spontaneous speech; native long recordings matter less.
- **Model size, not modality.** With the model held fixed, audio doesn't beat text: LCO on audio matches LCO on the gold transcript. SENSE and Ovis lose 16 and 19 points to their own text side on real interviews, and almost nothing on TTS speech.
- **Grader v2 is worse, so v1 stays.** It fails correct short answers when the reference is a transcript. The fix that remains: reference answers for CORAAL's 300 sampled questions.

## 1. Native or style?

**Setup:** the same CORAAL questions. Each haystack is 90 s of the question's own interview (holding the answer) plus 90 s blocks from other speakers' interviews, with as many windows as the native stretch.

Hits@1 (%), 5 min → 30 min stretch:

| Retriever | CORAAL native | CORAAL joined |
|---|---|---|
| LCO (audio) | 84.4 → 77.2 | 89.9 → 81.5 |
| Ovis (audio) | 76.5 → 62.4 | 80.0 → 65.8 |
| SENSE (audio) | 74.4 → 60.9 | 80.8 → 64.9 |
| BGE on Whisper transcript | 79.0 → 69.3 | 84.0 → 72.7 |
| BM25 on gold transcript | 77.3 → 67.8 | 82.1 → 72.9 |

- **Joined is 3–6 points easier** for every retriever: other people's interviews are easier to tell apart from the answer than the rest of the same conversation.
- **Otherwise it behaves like native CORAAL.** At 30 min, LCO leads by the same margin: 16.6 points over SENSE and 15.6 over Ovis (native: 16.3 and 14.7). The retrievers rank the same way (Kendall τ 0.87; Spoken-SQuAD 0.14–0.28, SPIRAL 0.20–0.33), and accuracy falls with length just as steeply.
- **End to end,** every retriever stays within 4 points of native except Ovis (+5.7 at 30 min). The pre-registered rule fires narrowly on one criterion, the ranking at 30 min (τ 0.55 against a 0.6 threshold), and only because of Ovis. Spoken-SQuAD and SPIRAL failed several criteria.

## 2. Model size

*[Figure: drag in docs/figures/stage2b_audio_vs_text.png]*

Hits@1 (%) at 30 min. Each model on the audio / the same model's text tower on the gold transcript:

| Model | CORAAL | Spoken-SQuAD | SPIRAL |
|---|---|---|---|
| LCO | 77.2 / 78.5 | 75.4 / 77.1 | 94.2 / 92.9 |
| Ovis | 62.4 / 81.5 | 76.5 / 77.2 | 92.4 / 90.9 |
| SENSE | 60.9 / 76.4 | 74.9 / 78.3 | 92.1 / 90.4 |
| BGE-base (text only) | – / 72.1 | – / 79.0 | – / 88.6 |

- **On real interviews, SENSE and Ovis lose 16 and 19 points to their own text side.** LCO loses 1.3, which is within noise.
- **On TTS speech, audio ≈ text** for all three.
- **Stage 2's "LCO beats BGE even on the human transcript" was model size.** Every model's text side beats BGE-base on CORAAL, by 4–9 points.
- **So the encoders' spread on real speech is in their audio towers.** On transcripts the three are 5 points apart; on audio, 16.

## 3. Grader

- **v2 asks for "correct"/"incorrect" instead of "yes"/"no".** On Spoken-SQuAD and SPIRAL it agrees with v1 on 97–98% of answers.
- **On CORAAL, where the reference is a transcript, v2 fails correct answers.** Example: "Marijuana" for the charge the speaker was jailed for, when the transcript says "my M-O is smoking marijuana". 8 of the 9 flips we could check were v2's mistakes, and even the oracle drops from 81% to 73%.
- **Yes/no grading barely changes:** 56% → 59% of yes/no questions get exactly one of "Yes"/"No" accepted.
- **Decision:** keep v1; stage 2's conclusions hold under both. Next: reference answers for CORAAL's 300 sampled questions (an LLM drafts them from the transcript, a person checks).
