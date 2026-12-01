"""Observability: what a run loaded, read and computed, with the shapes in between.

Every script records into one ``Trace`` and writes it next to its outputs:

    pipeline.json   models, data, steps and timings, machine-readable
    pipeline.md     the same as tables, for reading

and prints one line per event as it happens::

    [model] embed:sense/audio  LIA-AvignonUniversity/SENSE@7ea6b612  580.6M params,
            0 trainable (frozen)  cuda/float32  w2v-BERT 2.0 + attention pooling -> L2
    [data]  coraal_native  143 recordings, 110.2 h, 1,946 questions, kind native
    [step]  embed | sense | 26,412 windows x 30 s @ 16 kHz -> [26412, 1024] float32
            |x| 1.000, mean pairwise cos 0.41

"Frozen" is checked, not assumed. Backends load every model through
``freeze`` (eval mode, gradients off) and the trainable count is read back from
the module. Nothing in this repository trains: every weight used is a released
one, and all computation runs under ``torch.inference_mode``.

Backends record into the *current* trace (``current()``), so a script only has
to ``start`` one and ``write`` it.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def freeze(module):
    """Eval mode and no gradients, for a torch module (or anything wrapping one)."""
    if hasattr(module, "eval"):
        module.eval()
    if hasattr(module, "requires_grad_"):
        module.requires_grad_(False)
    return module


def count_params(module) -> tuple[int, int]:
    """(total, trainable) parameters of a torch module; (0, 0) for anything else."""
    params = getattr(module, "parameters", None)
    if params is None:
        return 0, 0
    total = trainable = 0
    seen = set()
    for p in params():
        if id(p) in seen:  # tied weights count once
            continue
        seen.add(id(p))
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
    return total, trainable


def describe(x, sample: int = 512) -> dict:
    """Shape, dtype and the geometry of a [N, d] embedding matrix (or any array)."""
    a = np.asarray(x)
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.ndim == 2 and len(a) and np.issubdtype(a.dtype, np.floating):
        norms = np.linalg.norm(a, axis=1)
        out.update(norm_mean=float(norms.mean()), norm_min=float(norms.min()),
                   norm_max=float(norms.max()))
        s = a[np.random.default_rng(0).choice(len(a), size=min(sample, len(a)), replace=False)]
        s = s / np.clip(np.linalg.norm(s, axis=1, keepdims=True), 1e-12, None)
        if len(s) > 1:
            c = s @ s.T
            out["mean_pairwise_cos"] = float((c.sum() - len(s)) / (len(s) * (len(s) - 1)))
    return out


def _fmt_shape(d: dict) -> str:
    s = f"[{', '.join(str(n) for n in d['shape'])}] {d['dtype']}"
    if "norm_mean" in d:
        s += f", |x| {d['norm_mean']:.3f}"
    if "mean_pairwise_cos" in d:
        s += f", mean pairwise cos {d['mean_pairwise_cos']:.2f}"
    return s


def _short(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n >= 1e6 else str(n)


@dataclass
class Trace:
    name: str
    started: float = field(default_factory=time.time)
    models: list[dict] = field(default_factory=list)
    data: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    quiet: bool = False

    def _print(self, line: str) -> None:
        if not self.quiet:
            print(line, flush=True)

    def model(self, role: str, module=None, *, model_id: str, revision: str | None = None,
              arch: str = "", device=None, dtype=None, note: str = "") -> dict:
        """A loaded model: who it is, how big, whether anything in it can train."""
        total, trainable = count_params(module)
        if module is not None and dtype is None:
            p = next(iter(module.parameters()), None) if hasattr(module, "parameters") else None
            dtype = str(p.dtype).replace("torch.", "") if p is not None else None
        row = {"role": role, "model_id": model_id, "revision": revision, "arch": arch,
               "params": total, "trainable": trainable, "device": str(device) if device else None,
               "dtype": str(dtype).replace("torch.", "") if dtype else None, "note": note,
               "t": round(time.time() - self.started, 1)}
        self.models.append(row)
        rev = f"@{revision[:8]}" if revision else ""
        state = ("frozen" if total and not trainable
                 else "TRAINABLE" if trainable else "no torch params")
        self._print(f"[model] {role}  {model_id}{rev}  {_short(total)} params, {_short(trainable)} "
                    f"trainable ({state})  {row['device']}/{row['dtype']}  {arch}")
        return row

    def datum(self, name: str, **facts) -> dict:
        row = {"name": name, **facts, "t": round(time.time() - self.started, 1)}
        self.data.append(row)
        shown = ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}"
                          for k, v in facts.items())
        self._print(f"[data]  {name}  {shown}")
        return row

    def step(self, phase: str, name: str, inputs: str, output=None, op: str = "",
             seconds: float | None = None, **facts) -> dict:
        """One operation: what went in, what it did, what came out (shape and geometry)."""
        out = output if output is None or isinstance(output, (str, dict)) else describe(output)
        row = {"phase": phase, "name": name, "inputs": inputs, "op": op, "output": out,
               "seconds": None if seconds is None else round(seconds, 2), **facts,
               "t": round(time.time() - self.started, 1)}
        self.steps.append(row)
        shown = _fmt_shape(out) if isinstance(out, dict) and "shape" in out else (out or "")
        extra = "".join(f"  {k} {v}" for k, v in facts.items())
        self._print(f"[step]  {phase} | {name} | {inputs} -> {op + ' -> ' if op else ''}"
                    f"{shown}{extra}")
        return row

    # output -----------------------------------------------------------------
    def to_dict(self) -> dict:
        return {**asdict(self), "host": platform.node(), "python": platform.python_version(),
                "all_frozen": all(m["trainable"] == 0 for m in self.models)}

    def to_markdown(self) -> str:
        d = self.to_dict()
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.started))
        lines = [f"# Pipeline: {self.name} ({when}, {d['host']})", ""]
        frozen = "yes: 0 trainable parameters in every model" if d["all_frozen"] else "NO"
        header = "| Role | Model | Revision | Architecture | Params | Trainable | Device | Dtype |"
        lines += [f"All models frozen: {frozen}.", "", "## Models", "", header,
                  "|---|---|---|---|---|---|---|---|"]
        for m in self.models:
            lines.append(f"| {m['role']} | {m['model_id']} | {(m['revision'] or '')[:8]} | "
                         f"{m['arch']} | {_short(m['params'])} | {_short(m['trainable'])} | "
                         f"{m['device'] or ''} | {m['dtype'] or ''} |")
        lines += ["", "## Data", "", "| Name | Facts |", "|---|---|"]
        for r in self.data:
            facts = ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("name", "t"))
            lines.append(f"| {r['name']} | {facts} |")
        lines += ["", "## Steps", "",
                  "| # | Phase | Step | Input | Operation | Output | Seconds |",
                  "|---|---|---|---|---|---|---|"]
        for i, s in enumerate(self.steps, 1):
            out = s["output"]
            shown = _fmt_shape(out) if isinstance(out, dict) and "shape" in out else (out or "")
            extra = "; ".join(f"{k} {v}" for k, v in s.items()
                              if k not in ("phase", "name", "inputs", "op", "output", "seconds",
                                           "t"))
            lines.append(f"| {i} | {s['phase']} | {s['name']} | {s['inputs']} | {s['op']} | "
                         f"{shown}{'; ' + extra if extra else ''} | {s['seconds'] or ''} |")
        return "\n".join(lines) + "\n"

    def write(self, out_dir: Path, stem: str = "pipeline") -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{stem}.json").write_text(json.dumps(self.to_dict(), indent=2, default=str))
        (out_dir / f"{stem}.md").write_text(self.to_markdown())
        self._print(f"[trace] {out_dir / (stem + '.md')}")
        return out_dir / f"{stem}.md"


_CURRENT = Trace("unnamed", quiet=True)


def start(name: str, quiet: bool = False) -> Trace:
    """Begin the run's trace; backends record into it from here on."""
    global _CURRENT
    _CURRENT = Trace(name, quiet=quiet)
    return _CURRENT


def current() -> Trace:
    return _CURRENT
