"""Listede olmayan modellerin indirilmesi ve kurulması (ağ yok; küçük yapay modeller)."""

from __future__ import annotations

import hashlib
import http.server
import threading
from typing import ClassVar

import numpy as np
import pytest

from stemlab.backends import audio_separator_backend as real_backend
from stemlab.backends import direct
from stemlab.models import MODELS, ModelFile, ModelSpec
from stemlab.types import JobCancelled

pytest.importorskip("requests")

DATA = np.random.default_rng(0).bytes(3_500_000)


@pytest.fixture
def server():
    """Range isteklerini destekleyen, istekleri kaydeden küçük dosya sunucusu."""

    class Handler(http.server.BaseHTTPRequestHandler):
        ranges: ClassVar[list] = []
        body = DATA
        resumable = True
        cut: int | None = None  # yanıtı bu kadar bayttan sonra kes

        def do_GET(self):
            asked = self.headers.get("Range")
            self.ranges.append(asked)
            start = int(asked[6:-1]) if asked and self.resumable else 0
            part = self.body[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part if self.cut is None else part[: self.cut])

        def log_message(self, *args):
            pass

    Handler.ranges = []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{httpd.server_port}/m.ckpt"
    yield Handler
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def model_file(server, data=DATA) -> ModelFile:
    return ModelFile("m.ckpt", server.url, len(DATA), hashlib.sha256(data).hexdigest())


def test_download_reports_progress_and_happens_once(server, tmp_path):
    messages = []
    path = direct.fetch(model_file(server), tmp_path / "models", messages.append)
    assert path.read_bytes() == DATA
    assert messages[-1] == "Model indiriliyor (%100, 4 MB)…"
    assert direct.fetch(model_file(server), tmp_path / "models") == path
    assert server.ranges == [None]
    assert [p.name for p in path.parent.iterdir()] == ["m.ckpt"]


def test_interrupted_download_resumes(server, tmp_path):
    requests = pytest.importorskip("requests")
    server.cut = 1_500_000
    with pytest.raises(requests.RequestException):
        direct.fetch(model_file(server), tmp_path)
    kept = (tmp_path / "m.ckpt.partial").stat().st_size
    assert 0 < kept <= 1_500_000 and not (tmp_path / "m.ckpt").exists()
    # Açılışta eski yarım dosyaları silen temizlik, sürdürülebilir olanı bırakmalı.
    real_backend._remove_stale_downloads(tmp_path)
    server.cut = None
    assert direct.fetch(model_file(server), tmp_path).read_bytes() == DATA
    assert server.ranges == [None, f"bytes={kept}-"]


def test_server_without_resume_restarts(server, tmp_path):
    (tmp_path / "m.ckpt.partial").write_bytes(b"x" * 1000)
    server.resumable = False
    assert direct.fetch(model_file(server), tmp_path).read_bytes() == DATA


def test_wrong_content_is_rejected(server, tmp_path):
    with pytest.raises(RuntimeError, match="beklenenle aynı değil"):
        direct.fetch(model_file(server, b"baska"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_partial_is_downloaded_again(server, tmp_path):
    (tmp_path / "m.ckpt.partial").write_bytes(b"x" * 1000)
    assert direct.fetch(model_file(server), tmp_path).read_bytes() == DATA
    assert server.ranges == ["bytes=1000-", None]


def test_cancel_keeps_partial(server, tmp_path):
    cancel = threading.Event()
    with pytest.raises(JobCancelled):
        direct.fetch(model_file(server), tmp_path, lambda message: cancel.set(), cancel)
    assert (tmp_path / "m.ckpt.partial").stat().st_size > 0


# -- ağın kurulması -------------------------------------------------------------------------

NETWORK = {
    "dim": 8, "depth": 1, "heads": 2, "dim_head": 4, "stereo": True, "freqs_per_bands": (400, 625),
    "time_transformer_depth": 1, "freq_transformer_depth": 1, "mlp_expansion_factor": 1,
    "stft_hop_length": 512, "flash_attn": False,
}  # fmt: skip


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Ortak gövdeli, iki çıkışlı yapay model; dosyaları yarım duyarlıkla saklanır."""
    pytest.importorskip("audio_separator")
    torch = pytest.importorskip("torch")
    from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

    monkeypatch.setenv("STEMLAB_MODELS", str(tmp_path / "models"))
    (tmp_path / "models").mkdir()
    torch.manual_seed(0)
    files = []
    trunk = BSRoformer(num_stems=1, **NETWORK).state_dict()
    for name in ("a", "b"):
        head = BSRoformer(num_stems=1, **NETWORK).state_dict()
        state = {k: (head if k.startswith("mask_") else trunk)[k].half() for k in trunk}
        path = tmp_path / "models" / f"{name}.ckpt"
        torch.save(state, path)
        files.append(ModelFile(path.name, "http://127.0.0.1:9/", path.stat().st_size, ""))
    # "keys" listedeki modellerde piyano demektir; burada kendi adıyla kalmalı.
    spec = ModelSpec(
        "tiny", ("a", "keys"), 1.0, files=tuple(files), network=NETWORK, chunk=512 * 400
    )
    monkeypatch.setitem(MODELS, "tiny", spec)
    return spec, [tmp_path / "models" / f.name for f in files]


def test_shared_trunk_equals_separate_models(tiny, tmp_path):
    import dataclasses

    backend = real_backend.AudioSeparatorBackend()
    mix = np.random.default_rng(1).standard_normal((2, 100_000)).astype(np.float32) * 0.1
    both = backend.run("tiny", mix, tmp_path, device="cpu")
    assert list(both) == ["a", "keys"] and both["a"].shape == mix.shape
    assert np.abs(both["a"] - both["keys"]).max() > 1e-4
    for index, name in enumerate(("a", "keys")):
        spec, _ = tiny
        MODELS["tiny"] = dataclasses.replace(spec, stems=(name,), files=(spec.files[index],))
        backend.release()
        alone = backend.run("tiny", mix, tmp_path, device="cpu")
        assert np.abs(alone[name] - both[name]).max() < 1e-5


def test_model_is_reused_and_released(tiny, tmp_path, monkeypatch):
    built = []
    build = direct.build
    monkeypatch.setattr(direct, "build", lambda *a: built.append(1) or build(*a))
    backend = real_backend.AudioSeparatorBackend()
    mix = np.zeros((2, 1000), np.float32)
    backend.run("tiny", mix, tmp_path, device="cpu")
    backend.run("tiny", mix, tmp_path, device="cpu")
    assert len(built) == 1
    backend.release()
    assert backend._direct is None and backend._loaded is None


def test_files_with_different_trunks_are_refused(tiny):
    import torch

    spec, files = tiny
    state = torch.load(files[1], weights_only=True)
    state["final_norm.gamma"] = state["final_norm.gamma"] + 1
    torch.save(state, files[1])
    with pytest.raises(RuntimeError, match="ortak bölümü uyuşmuyor"):
        direct.build(spec, files, "cpu")


def test_offline_message(tiny, tmp_path):
    _, files = tiny
    files[1].unlink()
    with pytest.raises(RuntimeError, match="Model indirilemedi: tiny.*internet bağlantısı"):
        real_backend.AudioSeparatorBackend().run(
            "tiny", np.zeros((2, 10), np.float32), tmp_path, device="cpu"
        )


def test_registry_entries_are_complete():
    for spec in MODELS.values():
        if spec.files:
            assert len(spec.files) in (1, len(spec.stems))
            assert spec.chunk % spec.network.get("stft_hop_length", 1) == 0 and spec.network
            assert all(f.url.startswith("https://") and len(f.sha256) == 64 for f in spec.files)
