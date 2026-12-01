"""Speech-text embedders screened against CLASP (stage 2), behind one interface.

    emb = load_embedder("lco", {"kind": "qwen_omni", "preset": "lco"}, device="cuda")
    q = emb.embed_text(questions)    # [Nq, d] float32, L2-normalised
    a = emb.embed_audio(waves)       # [Na, d] float32, L2-normalised; 16 kHz mono float

Text and audio of one embedder share a space, so cosine is the dot product.

What each one is, read from the released configs and code (2026-11-30):

- ``sense``: LIA-AvignonUniversity/SENSE. w2v-BERT 2.0 (24 layers, 1024-d) plus
  attention pooling, trained with a cosine loss to land on BAAI/bge-m3's dense
  embedding of the transcript (SpeechBrain recipe ``CommonVoice/SENSE``), on
  Common Voice clips of a few seconds. Text side: bge-m3 dense (CLS,
  normalised). Its pooling has no padding mask, so audio is only ever batched
  with inputs of the same length. The repo runs its own code
  (``trust_remote_code``), pinned to the revision that was read.
- ``lco``: LCO-Embedding/LCO-Embedding-Omni-3B (Apache-2.0), a Qwen2.5-Omni-3B
  thinker. Qwen chat template, "Summarize the above {text|audio} in one word:"
  after the content inside the user turn, generation prompt added; the
  embedding is the final hidden state of the last token, L2-normalised (its
  sentence-transformers config: ``lasttoken`` pooling, then ``Normalize``).
- ``ovis``: ATH-MaaS/Ovis-Omni-Embedding-3B (Apache-2.0), the same backbone
  saved as the full Qwen2.5-Omni model (keys under ``thinker.``; only the
  thinker is loaded). Last non-padding token, L2-normalised. Its input format
  is not published: the report says only "native processor and chat template"
  plus the benchmark's task instruction. So the format is a config choice
  (``OVIS_FORMATS``), selected on LibriSpeech dev-clean by
  ``scripts/check_embedders.py``, never on a test set.
- ``clasp``: the reproduced CLASP (``lsr.backends.clasp``), mean of 20 s chunk
  features fused once (CLASP's long-audio rule); text side LaBSE.

The Qwen2.5-Omni processor pads every audio to 300 s and truncates beyond it
(WhisperFeatureExtractor, ``n_samples`` 4,800,000). ``max_audio_s`` is
therefore 300 for both Qwen-Omni embedders, and longer input raises here
instead of being cut silently.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

import numpy as np

SR = 16_000

SENSE_REPO = "LIA-AvignonUniversity/SENSE"
SENSE_REVISION = "7ea6b612e47e605125d4b85fdcd0f2465ef62d2b"  # the code read on 2026-11-30
LCO_REPO = "LCO-Embedding/LCO-Embedding-Omni-3B"
LCO_REVISION = "73434565c33d032551639362f7fc91fa3c6f065f"
OVIS_REPO = "ATH-MaaS/Ovis-Omni-Embedding-3B"
OVIS_REVISION = "9726d1ad56420a07ba745aafaf5d7030963cda4e"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def load_16k(path: str, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    """A WAV (or a slice of it) as 16 kHz mono float32, resampled with librosa."""
    import librosa

    from lsr.audio import read_wav

    x, rate = read_wav(path, start_s, end_s)
    if rate != SR and len(x):
        x = librosa.resample(x, orig_sr=rate, target_sr=SR)
    return np.asarray(x, dtype=np.float32)


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def batches_by_budget(lengths: list[int], budget: int, max_items: int) -> list[list[int]]:
    """Index batches in ascending length, each within a total-length budget.

    Sorting first keeps padding small. An item longer than the budget gets a
    batch of its own, so nothing is dropped.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur, total = [], [], 0
    for i in order:
        if cur and (total + lengths[i] > budget or len(cur) == max_items):
            out.append(cur)
            cur, total = [], 0
        cur.append(i)
        total += lengths[i]
    if cur:
        out.append(cur)
    return out


def last_token_index(attention_mask) -> np.ndarray:
    """Position of the last non-padding token per row, for left or right padding."""
    m = np.asarray(attention_mask)
    pos = np.arange(m.shape[1])[None, :]
    return np.where(m > 0, pos, -1).max(axis=1)


# --------------------------------------------------------------------------- SENSE


class SenseEmbedder:
    """SENSE speech encoder, with bge-m3 (its teacher) for text."""

    name = "sense"
    max_audio_s = None

    def __init__(self, model: str = SENSE_REPO, revision: str | None = SENSE_REVISION,
                 text_model: str = "BAAI/bge-m3", device: str | None = None,
                 batch_s: float = 240.0, max_batch: int = 16):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoFeatureExtractor, AutoModel

        self.device = device or default_device()
        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision,
                                               trust_remote_code=True).to(self.device).eval()
        self.text = SentenceTransformer(text_model, device=self.device)
        self.batch_samples, self.max_batch = int(batch_s * SR), max_batch
        from lsr.obs import current, freeze

        freeze(self.model)
        freeze(self.text)
        current().model("embed:sense/audio", self.model, model_id=model, revision=revision,
                        device=self.device, arch="w2v-BERT 2.0 (24 layers) + attention pooling "
                        "-> L2, 1024-d; trained to land on bge-m3's embedding of the transcript")
        current().model("embed:sense/text", self.text, model_id=text_model, device=self.device,
                        arch="XLM-RoBERTa large, CLS -> L2, 1024-d (bge-m3 dense: SENSE's teacher)")

    def embed_text(self, texts: list[str]) -> np.ndarray:
        emb = self.text.encode(list(texts), batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return emb.astype(np.float32)

    def embed_audio(self, waves: list[np.ndarray]) -> np.ndarray:
        out: list[np.ndarray | None] = [None] * len(waves)
        by_length: dict[int, list[int]] = {}
        for i, w in enumerate(waves):
            by_length.setdefault(len(w), []).append(i)
        for n, idx in by_length.items():  # equal lengths only: the pooling ignores masks
            step = max(1, min(self.max_batch, self.batch_samples // max(n, 1)))
            for a in range(0, len(idx), step):
                part = idx[a:a + step]
                inputs = self.fe([waves[i] for i in part], sampling_rate=SR,
                                 return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with self.torch.inference_mode():
                    emb = self.model(**inputs).embeddings.float().cpu().numpy()
                for i, e in zip(part, emb):
                    out[i] = e
        return l2n(np.stack(out)) if out else np.zeros((0, 1024), np.float32)


# ----------------------------------------------------------------------- Qwen-Omni


@dataclass(frozen=True)
class OmniFormat:
    """How one input becomes a chat prompt for a Qwen-Omni embedder.

    ``system=None`` keeps the template's default ("You are a helpful
    assistant."). ``query_instruction`` goes on query texts only: before the
    text in the user turn, or as the system prompt with
    ``instruction_in_system``. ``append_eos`` adds ``<|endoftext|>`` after the
    prompt, so that token is the one pooled.
    """

    system: str | None = None
    text_suffix: str = ""
    audio_suffix: str = ""
    query_instruction: str = ""
    instruction_in_system: bool = False
    add_generation_prompt: bool = True
    append_eos: bool = False


LCO_FORMAT = OmniFormat(text_suffix="\nSummarize the above text in one word:",
                        audio_suffix="\nSummarize the above audio in one word:")
QUESTION_INSTRUCTION = "Given a question, retrieve the speech recording that answers it."
OVIS_FORMATS = {
    "plain": OmniFormat(),
    "plain_eos": OmniFormat(append_eos=True),
    "instruct": OmniFormat(query_instruction=QUESTION_INSTRUCTION),
    "instruct_system": OmniFormat(query_instruction=QUESTION_INSTRUCTION,
                                  instruction_in_system=True),
    "instruct_eos": OmniFormat(query_instruction=QUESTION_INSTRUCTION, append_eos=True),
}


class QwenOmniEmbedder:
    """A Qwen2.5-Omni thinker as an embedder: last token's final hidden state, L2-normalised.

    ``lm_head`` is replaced by the identity, so the forward pass returns the
    final (normed) hidden states instead of vocabulary logits for every
    position, which for 300 s of audio would not fit in memory.
    """

    max_audio_s = 300.0

    def __init__(self, name: str, model: str, fmt: OmniFormat, revision: str | None = None,
                 subfolder: str = "", thinker_prefix: bool = False, device: str | None = None,
                 dtype: str = "bfloat16", batch_s: float = 480.0, max_batch: int = 16,
                 text_batch: int = 32):
        import torch
        from transformers import (
            AutoConfig,
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        self.name, self.fmt, self.torch = name, fmt, torch
        self.device = device or default_device()
        kw = {"revision": revision, "subfolder": subfolder} if subfolder else {"revision": revision}
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model, **kw)
        load = {"dtype": getattr(torch, dtype)}
        if thinker_prefix:  # checkpoint saved as the full Omni model: take its thinker only
            load["config"] = AutoConfig.from_pretrained(model, **kw).thinker_config
            load["key_mapping"] = {r"^thinker\.": ""}
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model, **kw, **load).to(self.device).eval()
        self.model.lm_head = torch.nn.Identity()
        from lsr.obs import current, freeze

        freeze(self.model)
        current().model(f"embed:{name}", self.model, model_id=model, revision=revision,
                        device=self.device,
                        arch="Qwen2.5-Omni-3B thinker: audio encoder (32 layers, 25 tokens/s, "
                        "<= 300 s) + 36-layer LLM (vision tower loaded, unused); last token's "
                        "final hidden state -> L2, 2048-d",
                        note=f"prompt format {asdict(fmt)}")
        self.batch_frames = int(batch_s * SR)
        self.max_batch, self.text_batch = max_batch, text_batch

    # prompts ---------------------------------------------------------------
    def _prompt(self, content, instruction: str = "") -> str:
        f = self.fmt
        system = instruction if (instruction and f.instruction_in_system) else f.system
        messages = [{"role": "system", "content": system}] if system is not None else []
        messages.append({"role": "user", "content": content})
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=f.add_generation_prompt)
        return text + "<|endoftext|>" if f.append_eos else text

    def text_prompt(self, text: str, as_query: bool = True) -> str:
        f = self.fmt
        instruction = f.query_instruction if as_query else ""
        body = text if (not instruction or f.instruction_in_system) else f"{instruction}\n{text}"
        return self._prompt(body + f.text_suffix, instruction)

    def audio_prompt(self) -> str:
        content = [{"type": "audio", "audio": "<audio>"}]
        if self.fmt.audio_suffix:
            content.append({"type": "text", "text": self.fmt.audio_suffix})
        return self._prompt(content)

    # forward ---------------------------------------------------------------
    def _fit_padding(self, audio: list[np.ndarray]) -> None:
        """Pad features to this batch's longest clip + 1 s, not to 300 s.

        The processor always pads to the feature extractor's ``n_samples``
        (300 s); for 30 s windows that is 10x the log-mel work, all of it on
        padding the model never sees (it keeps only frames under
        ``feature_attention_mask``). The margin keeps the last real frames
        computed against zeros, as with full padding; the per-clip log-mel
        clamp is set by the loudest frame, so padding does not move it.
        """
        fe = self.processor.feature_extractor
        hop = fe.hop_length
        n = max(len(a) for a in audio) + SR
        n = min(-(-n // hop) * hop, int(self.max_audio_s * SR))
        fe.n_samples, fe.nb_max_frames = n, n // hop

    def _embed(self, prompts: list[str], audio: list[np.ndarray] | None) -> np.ndarray:
        kw = {"audio": audio, "sampling_rate": SR} if audio is not None else {}
        if audio is not None:
            self._fit_padding(audio)
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, **kw)
        last = last_token_index(inputs["attention_mask"].numpy())
        dtype = self.model.dtype
        inputs = {k: (v.to(self.device, dtype=dtype) if v.is_floating_point() else
                      v.to(self.device)) for k, v in inputs.items()}
        with self.torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False, return_dict=True).logits
        rows = self.torch.arange(hidden.shape[0], device=hidden.device)
        picked = hidden[rows, self.torch.as_tensor(last, device=hidden.device)]
        return picked.float().cpu().numpy()

    def embed_text(self, texts: list[str], as_query: bool = True) -> np.ndarray:
        prompts = [self.text_prompt(t, as_query) for t in texts]
        out = [self._embed(prompts[a:a + self.text_batch], None)
               for a in range(0, len(prompts), self.text_batch)]
        return l2n(np.concatenate(out)) if out else np.zeros((0, 2048), np.float32)

    def embed_audio(self, waves: list[np.ndarray]) -> np.ndarray:
        too_long = [len(w) / SR for w in waves if len(w) > self.max_audio_s * SR]
        if too_long:
            raise ValueError(f"{self.name}: {len(too_long)} inputs exceed {self.max_audio_s:.0f} s "
                             f"(longest {max(too_long):.0f} s); the processor would truncate them")
        out: list[np.ndarray | None] = [None] * len(waves)
        prompt = self.audio_prompt()
        for part in batches_by_budget([len(w) for w in waves], self.batch_frames, self.max_batch):
            emb = self._embed([prompt] * len(part), [waves[i] for i in part])
            for i, e in zip(part, emb):
                out[i] = e
        return l2n(np.stack(out)) if out else np.zeros((0, 2048), np.float32)


# --------------------------------------------------------------------------- CLASP


class ClaspEmbedder:
    """The reproduced CLASP behind the same interface (mean pooling, fused once)."""

    name = "clasp"
    max_audio_s = None

    def __init__(self, checkpoint: str, device: str | None = None):
        from lsr.backends.clasp import ClaspEncoder

        self.enc = ClaspEncoder(checkpoint, device=device)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return self.enc.embed_texts(list(texts))

    def embed_audio(self, waves: list[np.ndarray]) -> np.ndarray:
        feats = [self.enc.chunk_features(w, SR) for w in waves]
        return l2n(np.stack(self.enc.pool(feats, "mean")))


# ------------------------------------------------------------------------ registry


PRESETS = {
    "lco": {"model": LCO_REPO, "revision": LCO_REVISION, "format": "lco"},
    "lco2605": {"model": "LCO-Embedding/LCO-Embedding-Omni-3B-2605",
                "revision": "5f6b5329da5141367da30e06a9826d1322d6c9b2", "format": "lco"},
    "ovis": {"model": OVIS_REPO, "revision": OVIS_REVISION, "subfolder": "model",
             "thinker_prefix": True, "format": "instruct"},
}


def resolve_format(spec: dict) -> OmniFormat:
    """``format``: "lco", a key of ``OVIS_FORMATS``, or a dict of ``OmniFormat`` fields.

    ``query_instruction`` in the spec overrides the format's instruction (the
    LibriSpeech check uses a transcription instruction, the main runs a
    question one).
    """
    f = spec.get("format", "plain")
    if isinstance(f, dict):
        fmt = OmniFormat(**f)
    elif f == "lco":
        fmt = LCO_FORMAT
    elif f in OVIS_FORMATS:
        fmt = OVIS_FORMATS[f]
    else:
        raise ValueError(f"unknown format {f!r}; use 'lco', one of {sorted(OVIS_FORMATS)}, "
                         "or a dict of OmniFormat fields")
    if "query_instruction" in spec and fmt.query_instruction:
        fmt = replace(fmt, query_instruction=spec["query_instruction"])
    return fmt


def full_spec(spec: dict) -> dict:
    """The spec with its preset filled in: what identifies an embedder's outputs."""
    spec = dict(spec)
    if spec.get("kind") == "qwen_omni" and spec.get("preset"):
        spec = {**PRESETS[spec["preset"]], **spec}
    if spec.get("kind") == "qwen_omni":
        spec["format_fields"] = asdict(resolve_format(spec))
    if spec.get("kind") == "sense":
        spec.setdefault("model", SENSE_REPO)
        spec.setdefault("revision", SENSE_REVISION)
        spec.setdefault("text_model", "BAAI/bge-m3")
    return spec


def spec_hash(spec: dict) -> str:
    """Short hash of everything that changes an embedder's vectors (not the device)."""
    keep = {k: v for k, v in full_spec(spec).items() if k not in ("device", "batch_s", "max_batch")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


def load_embedder(name: str, spec: dict, device: str | None = None):
    spec = full_spec(spec)
    kind = spec.get("kind")
    if kind == "sense":
        return SenseEmbedder(spec["model"], spec["revision"], spec["text_model"], device=device)
    if kind == "qwen_omni":
        return QwenOmniEmbedder(name, spec["model"], resolve_format(spec),
                                revision=spec.get("revision"), subfolder=spec.get("subfolder", ""),
                                thinker_prefix=spec.get("thinker_prefix", False), device=device,
                                batch_s=spec.get("batch_s", 480.0),
                                max_batch=spec.get("max_batch", 16))
    if kind == "clasp":
        return ClaspEmbedder(spec["checkpoint"], device=device)
    raise ValueError(f"{name}: unknown embedder kind {kind!r}")
