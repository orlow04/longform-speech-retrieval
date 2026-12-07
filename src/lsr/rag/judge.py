"""An LLM judge for free-form answers: P(yes) from the next-token logits.

Datasets disagree on what a reference is (Spoken-SQuAD: annotator answers;
SPIRAL: the correct choice; CORAAL-QA: only a time span), so every answer, in
every dataset, is graded the same way: one instruction-tuned text LLM, greedy,
reading the question, the reference (answers, or the gold span's transcript),
and the candidate. Its verdict is the probability mass on "yes" against "no"
for the first reply token, so there is no parsing and no sampling. Where SQuAD
F1 exists, the runner reports the judge's agreement with it.

Prompt versions. ``v1`` asks "Is the candidate answer correct? ... yes or no".
It grades yes/no questions unreliably (docs/STAGE2.md, "Judge check"). ``v2``
asks for "correct" or "incorrect", quotes the candidate, and says that on a
yes/no question the candidate must take the reference's side. Tried in stage 2b
and not adopted: it agrees with v1 where references are answers, but against a
transcript (CORAAL) it fails correct short answers ("Marijuana" against "my M-O
is smoking marijuana"), and the yes/no check barely moves (docs/STAGE2.md,
"Grader v2"). ``v1`` is the default and the reported grader.
"""

from __future__ import annotations

import numpy as np

JUDGE_REPO = "Qwen/Qwen2.5-7B-Instruct"

_SYSTEM = "You grade answers to questions about recordings. You are strict and brief."

# first-token verdict words per prompt version: (counts as correct, counts as incorrect)
VERDICTS = {
    "v1": (["yes", "Yes", " yes", " Yes", "YES"], ["no", "No", " no", " No", "NO"]),
    "v2": (["correct", "Correct", " correct", " Correct"],
           ["incorrect", "Incorrect", " incorrect", " Incorrect"]),
}


def judge_prompt(question: str, answer: str, references: list[str] | None = None,
                 evidence: str | None = None, version: str = "v1") -> str:
    if references:
        ref = ("Reference answer: " + references[0] if len(references) == 1 else
               "Reference answers (any one is correct): " + " | ".join(references))
    elif evidence is not None:
        ref = ("Transcript of the part of the recording that answers the question:\n"
               f"\"\"\"\n{evidence}\n\"\"\"")
    else:
        raise ValueError("need references or evidence")
    if version == "v1":
        return (f"Question about a recording: {question}\n{ref}\nCandidate answer: {answer}\n\n"
                "Is the candidate answer correct? It is correct if it gives the same answer as "
                "the reference, even in other words or with extra correct detail. It is "
                "incorrect if it is wrong, if it leaves out what the question asks for, or if it "
                "says it does not know. Reply with one word: yes or no.")
    if version == "v2":
        return (f"Question about a recording: {question}\n{ref}\n"
                f"Candidate answer: \"{answer}\"\n\n"
                "Grade the candidate answer. It is correct if it gives the same answer as the "
                "reference, even in other words or with extra correct detail. It is incorrect if "
                "it is wrong, if it leaves out what the question asks for, or if it says it does "
                "not know. If the question asks for a yes or a no, the candidate is correct only "
                "if it takes the same side as the reference. Reply with one word: correct or "
                "incorrect.")
    raise ValueError(f"unknown judge prompt version {version!r}; use one of {sorted(VERDICTS)}")


class LocalJudge:
    def __init__(self, model: str = JUDGE_REPO, revision: str | None = None,
                 device: str | None = None, batch_size: int = 16, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from lsr.backends.embedders import default_device

        self.torch, self.device = torch, device or default_device()
        self.name = model.rsplit("/", 1)[-1]
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.batch_size = batch_size
        from lsr.obs import current, freeze

        current().model("judge", freeze(self.model), model_id=model, revision=revision,
                        device=self.device,
                        arch="instruction-tuned LLM; verdict = P(correct) vs P(incorrect) "
                        "(prompt v2; v1: P(yes) vs P(no)) of the first reply token, given "
                        "question, reference, candidate")
        self.verdicts = {v: (self._single_tokens(pos), self._single_tokens(neg))
                         for v, (pos, neg) in VERDICTS.items()}
        for v, (pos, neg) in self.verdicts.items():
            if not pos or not neg:
                raise ValueError(f"{model}: prompt {v}'s verdict words are not single tokens")

    def _single_tokens(self, words: list[str]) -> list[int]:
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        return sorted(ids)

    def _chat(self, prompt: str) -> str:
        messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def p_yes(self, prompts: list[str], version: str = "v1") -> np.ndarray:
        """P(correct) against P(incorrect) for the first reply token, per prompt."""
        pos, neg = self.verdicts[version]
        out = []
        for a in range(0, len(prompts), self.batch_size):
            batch = self.tok([self._chat(p) for p in prompts[a:a + self.batch_size]],
                             return_tensors="pt", padding=True).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**batch, use_cache=False).logits[:, -1, :].float()
            lp = self.torch.log_softmax(logits, dim=-1)
            yes = self.torch.logsumexp(lp[:, pos], dim=-1)
            no = self.torch.logsumexp(lp[:, neg], dim=-1)
            out.append(self.torch.sigmoid(yes - no).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def load_judge(spec: dict, device: str | None = None) -> LocalJudge:
    return LocalJudge(spec.get("model", JUDGE_REPO), spec.get("revision"), device=device,
                      batch_size=spec.get("batch_size", 16))
