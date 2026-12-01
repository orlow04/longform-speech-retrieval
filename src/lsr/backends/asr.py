"""Whisper ASR over whole recordings, with segment-level timestamps.

One pass per recording; the timestamps are what let a long-form cascade cut its
transcript on the same windows a direct audio retriever would embed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

TARGET_SR = 16_000


@dataclass(frozen=True)
class Chunk:
    start_s: float
    end_s: float
    text: str


class WhisperASR:
    """Whisper over whole recordings, with Whisper's own long-form algorithm.

    Sequential 30 s windows shifted by the predicted timestamps, with the
    temperature fallback of the original recipe (compression-ratio and
    log-probability checks), batched across recordings. Segment times come from
    Whisper's timestamp tokens.

    Not the transformers ``pipeline(chunk_length_s=30)`` used before: on the
    SPIRAL sessions (2026-11-30) its chunked timestamps came back with segments
    hundreds of seconds long and stitched repetition loops, which put text in
    the wrong windows. That would have made the ASR arms look worse than they
    are, and it broke key-sentence alignment.
    """

    def __init__(self, model: str = "openai/whisper-large-v3-turbo", device: str = "cuda",
                 batch_size: int = 8, language: str = "en"):
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.name = model.rsplit("/", 1)[-1]
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model, dtype=self.dtype).to(device).eval()
        from lsr.obs import current, freeze

        current().model("asr", freeze(self.model), model_id=model, device=device,
                        arch="Whisper encoder-decoder; long-form: sequential 30 s windows, "
                        "temperature fallback; timestamped segments")
        self.generate_kwargs = {
            "return_timestamps": True, "return_segments": True,
            "condition_on_prev_tokens": False,
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }
        # English-only checkpoints (*.en) reject language/task arguments.
        if not self.name.endswith(".en"):
            self.generate_kwargs.update(language=language, task="transcribe")

    def transcribe(self, audio_path: str) -> list[Chunk]:
        return self.transcribe_many([audio_path])[0]

    def transcribe_many(self, audio_paths: list[str]) -> list[list[Chunk]]:
        """Recordings of any length (resampled to 16 kHz) -> time-stamped chunks each."""
        import librosa

        out = []
        for a in range(0, len(audio_paths), self.batch_size):
            wavs = [librosa.load(p, sr=TARGET_SR, mono=True)[0]
                    for p in audio_paths[a:a + self.batch_size]]
            out += self._run(wavs)
        return out

    def _run(self, wavs) -> list[list[Chunk]]:
        kw = {"sampling_rate": TARGET_SR, "return_tensors": "pt", "return_attention_mask": True}
        inputs = self.processor(wavs, truncation=False, padding="longest", **kw)
        if inputs["input_features"].shape[-1] <= 3000:  # every input <= 30 s: short-form
            inputs = self.processor(wavs, **kw)
        inputs = {k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else
                      v.to(self.device)) for k, v in inputs.items()}
        with self.torch.inference_mode():
            res = self.model.generate(**inputs, **self.generate_kwargs)
        out = []
        for i, wav in enumerate(wavs):
            duration = len(wav) / TARGET_SR
            segments = res["segments"][i] if isinstance(res, dict) and "segments" in res else None
            if not segments:  # short-form output: one chunk for the whole input
                seq = res["sequences"][i] if isinstance(res, dict) else res[i]
                text = self.processor.decode(seq, skip_special_tokens=True).strip()
                out.append([Chunk(0.0, duration, text)] if text else [])
                continue
            chunks = []
            for seg in segments:
                text = self.processor.decode(seg["tokens"], skip_special_tokens=True).strip()
                start, end = float(seg["start"]), min(float(seg["end"]), duration)
                if text and end > start:
                    chunks.append(Chunk(start, end, text))
            out.append(chunks)
        return out


def asr_cache_path(build_dir, model: str) -> Path:
    """Where a build keeps its ASR: ``asr_<model name>.jsonl``, one recording per line."""
    return Path(build_dir) / f"asr_{model.rsplit('/', 1)[-1]}.jsonl"


def read_asr_cache(path) -> dict[str, list[Chunk]]:
    """Recording id -> chunks, from a cache written by ``transcribe_build``."""
    done: dict[str, list[Chunk]] = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["recording_id"]] = [Chunk(**c) for c in row["chunks"]]
    return done


def transcribe_build(asr, build_dir, recordings: dict[str, dict]) -> dict[str, list[Chunk]]:
    """Recording id -> ASR chunks for every recording, cached next to the build.

    The cache is appended one recording at a time, so an interrupted run
    resumes where it stopped. Audio paths are relative to ``build_dir``.
    """
    cache = asr_cache_path(build_dir, asr.name)
    done = read_asr_cache(cache)
    todo = [rid for rid in recordings if rid not in done]
    step = getattr(asr, "batch_size", 1)
    with open(cache, "a") as f:
        for a in range(0, len(todo), step):
            ids = todo[a:a + step]
            paths = [str(Path(build_dir) / recordings[rid]["audio"]) for rid in ids]
            results = (asr.transcribe_many(paths) if hasattr(asr, "transcribe_many")
                       else [asr.transcribe(p) for p in paths])
            for rid, chunks in zip(ids, results):
                done[rid] = chunks
                f.write(json.dumps({"recording_id": rid,
                                    "chunks": [c.__dict__ for c in chunks]}) + "\n")
            f.flush()
            print(f"  ASR {min(a + step, len(todo))}/{len(todo)} recordings", flush=True)
    return {rid: done[rid] for rid in recordings}


def text_in_span(chunks: list[Chunk], start_s: float, end_s: float) -> str:
    """Concatenate the chunks whose midpoint falls in [start_s, end_s)."""
    return " ".join(c.text for c in chunks
                    if start_s <= (c.start_s + c.end_s) / 2 < end_s).strip()


def normalize_for_wer(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace. Numbers are left as is."""
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())
