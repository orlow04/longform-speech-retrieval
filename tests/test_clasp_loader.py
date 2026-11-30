import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lsr.backends.clasp import SR, _fusion_class, chunks_of, end_window, load_fusion  # noqa: E402


def _model():
    torch.manual_seed(0)
    return _fusion_class()(1024, 1000).eval()


def _out(model):
    torch.manual_seed(1)
    h, i = torch.randn(3, 1024), torch.randn(3, 1000)
    with torch.no_grad():
        return model(h, i).numpy()


def test_loads_module_pickled_from_the_clasp_package(tmp_path, monkeypatch):
    # scripts/train.py pickles clasp.models.fusion.HubertLabseConcat
    model = _model()
    cls = type(model)
    for name in ("clasp", "clasp.models", "clasp.models.fusion"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["clasp.models.fusion"].HubertLabseConcat = cls
    cls.__module__, cls.__qualname__ = "clasp.models.fusion", "HubertLabseConcat"  # fresh class
    torch.save(model, tmp_path / "ours.pt")
    for name in ("clasp", "clasp.models", "clasp.models.fusion"):
        monkeypatch.delitem(sys.modules, name)  # not importable at load time
    np.testing.assert_allclose(_out(load_fusion(tmp_path / "ours.pt", "cpu")), _out(model),
                               atol=1e-6)


def test_loads_a_state_dict(tmp_path):
    model = _model()
    torch.save(model.state_dict(), tmp_path / "sd.pt")
    loaded = load_fusion(tmp_path / "sd.pt", "cpu")
    assert loaded.mode == "joint"
    np.testing.assert_allclose(_out(loaded), _out(model), atol=1e-6)


def test_end_window_replaces_only_a_partial_last_chunk():
    chunk = 20 * SR
    y = np.arange(50 * SR, dtype=np.float32)                 # 20 s + 20 s + a 10 s partial
    assert [len(c) for c in chunks_of(y, chunk)] == [chunk, chunk, 10 * SR]
    w = end_window(y, chunk)
    np.testing.assert_array_equal(w, y[-chunk:])             # full length, ends with the audio
    assert w[0] == 30 * SR                                   # overlaps the second chunk by 10 s
    assert end_window(y[:40 * SR], chunk) is None            # whole chunks only
    assert end_window(y[:15 * SR], chunk) is None            # one chunk

