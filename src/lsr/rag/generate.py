"""Answer generation for the end-to-end arms: a speech LLM hears the retrieved audio.

The default generator is Voxtral-Mini-3B-2507 (Mistral, Apache-2.0;
transformers >= 4.54 plus ``mistral-common[audio]``). It takes up to 40 min of
audio for understanding in one 32k-token prompt (its processor cuts audio into
30 s blocks; 12.5 audio tokens per second), so the no-retrieval arm can hear a
whole 30 min haystack. The same model reads text, so audio and transcript
contexts go through one generator and differ only in modality. Decoding is
greedy and answers are kept short, so SQuAD EM / F1 stay meaningful.

Every call reports the seconds of audio it delivered: PAPERS.md's
Qwen-Audio trap (30 s truncation) is checked, not assumed away.
"""

from __future__ import annotations

import base64
import io

import numpy as np

SR = 16_000
VOXTRAL_REPO = "mistralai/Voxtral-Mini-3B-2507"

_RULES = ("Reply with a short answer of a few words, with no explanation. If {where} do not "
          "contain the answer, reply \"unknown\".")


def build_prompt(question: str, n_audio: int = 0, text: str | None = None) -> str:
    """The user-turn text: instructions, an optional transcript, then the question."""
    if text is not None:
        return ("Below is a transcript excerpt from a longer recording.\n\n"
                f"\"\"\"\n{text}\n\"\"\"\n\n"
                "Answer the question using only the transcript excerpt. "
                + _RULES.format(where="the excerpt") + f"\n\nQuestion: {question}")
    if n_audio:
        what = "audio excerpt above is" if n_audio == 1 else f"{n_audio} audio excerpts above are"
        return (f"The {what} taken from a longer recording. Answer the question using only "
                "what is said in the audio. " + _RULES.format(where="the audio")
                + f"\n\nQuestion: {question}")
    return ("Answer the question. Reply with a short answer of a few words, with no "
            "explanation. If you do not know, reply \"unknown\".\n\n"
            f"Question: {question}")


def wav_base64(x: np.ndarray, rate: int = SR) -> str:
    """Mono float audio as a base64 16-bit WAV, the form mistral-common accepts inline."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VoxtralGenerator:
    name = "voxtral-mini-3b"
    max_audio_s = 40 * 60.0

    def __init__(self, model: str = VOXTRAL_REPO, revision: str | None = None,
                 device: str | None = None, max_new_tokens: int = 48, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        from lsr.backends.embedders import default_device

        self.torch, self.device = torch, device or default_device()
        self.name = model.rsplit("/", 1)[-1]
        # mistral_format=True: without mistral-common (>= the version transformers wants),
        # AutoProcessor silently falls back to a tokenizer with no chat template.
        self.processor = AutoProcessor.from_pretrained(model, revision=revision,
                                                       mistral_format=True)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            model, revision=revision, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        from lsr.obs import current, freeze

        current().model("generate", freeze(self.model), model_id=model, revision=revision,
                        device=self.device,
                        arch="Voxtral-Mini-3B: Whisper-large-v3 encoder (30 s blocks) -> adapter "
                        "(12.5 audio tokens/s) -> Ministral-3B LLM; greedy, short answers")

    def answer(self, question: str, audio: list[np.ndarray] | None = None,
               text: str | None = None) -> str:
        audio = audio or []
        total = sum(len(a) for a in audio) / SR
        if total > self.max_audio_s:
            raise ValueError(f"{total:.0f} s of audio exceeds {self.max_audio_s:.0f} s")
        content = [{"type": "audio", "base64": wav_base64(a)} for a in audio]
        content.append({"type": "text", "text": build_prompt(question, len(audio), text)})
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}])
        dtype = self.model.dtype
        inputs = {k: (v.to(self.device, dtype=dtype) if v.is_floating_point() else
                      v.to(self.device)) for k, v in inputs.items()}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()


def load_generator(spec: dict, device: str | None = None):
    kind = spec.get("kind", "voxtral")
    if kind == "voxtral":
        return VoxtralGenerator(spec.get("model", VOXTRAL_REPO), spec.get("revision"),
                                device=device, max_new_tokens=spec.get("max_new_tokens", 48))
    raise ValueError(f"unknown generator kind {kind!r}")
