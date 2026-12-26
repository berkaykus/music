"""NVIDIA hızlandırma paketi düzeneği: işaret dosyası, etkinleştirme, kaldırma, temizlik.

Gerçek paket indirilmez; ağ gerektiren kurulum CI'daki kurulum programı işinde denenir.
"""

from __future__ import annotations

import json
import os
import sys
import threading

import pytest

from stemlab import gpu_pack


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMLAB_HOME", str(tmp_path))
    monkeypatch.delenv("STEMLAB_NO_GPU_PACK", raising=False)
    saved = list(sys.path)
    yield tmp_path
    sys.path[:] = saved
    os.environ.pop("STEMLAB_NO_GPU_PACK", None)


def make_pack(home, name="p-11111111", torch_body="__version__ = '9.9.9+cu128'\n"):
    folder = home / "gpu-pack" / name
    (folder / "torch").mkdir(parents=True)
    (folder / "torch" / "__init__.py").write_text(torch_body, encoding="utf-8")
    (folder / "torchvision").mkdir()
    (folder / "torchvision" / "__init__.py").write_text("", encoding="utf-8")
    gpu_pack._write_marker({"dir": name, "torch": "9.9.9+cu128"})
    return folder


def test_no_pack(home):
    assert gpu_pack.installed_version() is None
    assert gpu_pack.active_dir() is None
    assert gpu_pack.ensure_usable() is False
    gpu_pack.cleanup_leftovers()  # klasör yokken sorun çıkarmaz
    gpu_pack.remove()


def test_marker_roundtrip_and_other_python(home):
    folder = make_pack(home)
    assert gpu_pack.installed_version() == "9.9.9+cu128"
    assert gpu_pack.active_dir() == folder
    marker = home / "gpu-pack" / gpu_pack.MARKER
    data = json.loads(marker.read_text())
    marker.write_text(json.dumps(dict(data, python="2.7")))
    assert gpu_pack.installed_version() is None  # başka Python sürümü için kurulmuş


@pytest.mark.parametrize("name", ["../x", "p-1/../../x", "tmp-1", ""])
def test_marker_rejects_odd_folder_names(home, name):
    make_pack(home)
    marker = home / "gpu-pack" / gpu_pack.MARKER
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), dir=name)))
    assert gpu_pack.active_dir() is None


def test_marker_without_files_is_not_installed(home):
    folder = make_pack(home)
    (folder / "torch" / "__init__.py").unlink()
    (folder / "torch").rmdir()
    assert gpu_pack.installed_version() is None


def test_ensure_usable_accepts_working_pack(home, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    make_pack(home)
    assert gpu_pack.ensure_usable() is True
    assert gpu_pack.installed_version() == "9.9.9+cu128"


def test_broken_pack_is_skipped_for_this_session_but_kept(home, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(gpu_pack, "_session_problem", None)
    monkeypatch.setattr(gpu_pack, "detect_nvidia", lambda: "NVIDIA Test")
    folder = make_pack(home, torch_body="raise OSError('DLL yüklenemedi')\n")
    sys.path.insert(0, str(folder))
    assert gpu_pack.ensure_usable() is False
    assert str(folder) not in sys.path
    assert os.environ.get("STEMLAB_NO_GPU_PACK") == "1"
    assert "işlemci kullanılacak" in capsys.readouterr().out
    # Denetim geçici bir nedenle de başarısız olabilir: paket silinmez.
    gpu_pack.cleanup_leftovers()
    assert folder.exists() and gpu_pack.installed_version() == "9.9.9+cu128"
    status = gpu_pack.status()
    assert status.broken and not status.needs_restart and not status.cuda_unavailable
    # Kullanıcı kaldırırsa gider.
    gpu_pack.remove()
    assert not folder.exists() and not gpu_pack.status().broken


def test_pack_for_older_program_version_is_not_used(home, monkeypatch):
    folder = make_pack(home)
    monkeypatch.setattr(gpu_pack, "TORCH_VERSION", "3.0.0+cu999")
    assert gpu_pack.installed_version() is None and gpu_pack.active_dir() is None
    gpu_pack.cleanup_leftovers()
    assert not folder.exists()


@pytest.mark.parametrize("content", ["null", "[]", "3", '"x"', "{", ""])
def test_malformed_marker_is_ignored(home, content):
    make_pack(home)
    (home / "gpu-pack" / gpu_pack.MARKER).write_text(content)
    assert gpu_pack.installed_version() is None
    assert gpu_pack.activate() is False


def test_remove_and_cleanup_keep_only_current(home):
    current = make_pack(home, "p-22222222")
    old = home / "gpu-pack" / "p-00000000"
    (old / "torch").mkdir(parents=True)
    dead = home / "gpu-pack" / "tmp-dead"
    dead.mkdir()
    (dead / "pid").write_text("999999999")
    live = home / "gpu-pack" / "tmp-live"
    live.mkdir()
    (live / "pid").write_text(str(os.getpid()))
    gpu_pack.cleanup_leftovers()
    assert current.exists() and live.exists()
    assert not old.exists() and not dead.exists()

    gpu_pack.remove()
    assert gpu_pack.installed_version() is None
    assert not current.exists()
    assert live.exists()  # süren kurulum korunur


def test_install_refuses_while_another_install_runs(home):
    live = home / "gpu-pack" / "tmp-live"
    live.mkdir(parents=True)
    (live / "pid").write_text(str(os.getpid()))
    with pytest.raises(gpu_pack.GpuPackError, match="başka bir pencerede"):
        gpu_pack.install()


def test_install_failure_and_cancel_leave_nothing(home):
    # Var olmayan paket: pip hata verir, kurulum klasörü temizlenir.
    with pytest.raises(gpu_pack.GpuPackError):
        gpu_pack.install(
            requirements=("stemlab-boyle-bir-paket-yok==0",), index_url="http://127.0.0.1:9/simple"
        )
    assert list((home / "gpu-pack").iterdir()) == []

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(gpu_pack.GpuPackCancelled):
        gpu_pack.install(
            cancel=cancel,
            requirements=("stemlab-boyle-bir-paket-yok==0",),
            index_url="http://127.0.0.1:9/simple",
        )
    assert list((home / "gpu-pack").iterdir()) == []


def test_status_shape(home, monkeypatch):
    monkeypatch.setattr(gpu_pack, "detect_nvidia", lambda: None)
    status = gpu_pack.status().to_dict()
    assert set(status) == {
        "supported", "nvidia_detected", "gpu_name", "installed", "active",
        "needs_restart", "cuda_unavailable", "broken", "version", "download_mb",
    }  # fmt: skip
    assert status["installed"] is False and status["needs_restart"] is False
