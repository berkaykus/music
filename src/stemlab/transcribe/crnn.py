"""Gitar ve piyano notalarının sinir ağı: Kong ve arkadaşlarının piyano ağı (evrişim + GRU).

Aynı ağ iki ayrı ağırlık dosyasıyla kullanılır (``models.NOTE_MODELS``). Bu modül torch'u
yükler; yalnız ``polyphonic.py`` içinden, gerektiğinde içe aktarılır.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .signal import librosa_module

RATE = 16000
HOP = 160  # saniyede 100 çerçeve
_FFT = 2048
_MELS = 229
_KEYS = 88


class _ConvBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        # Ağırlıklar eps=0,01 ile eğitildi; torch'un varsayılanıyla sonuç sessizce bozulur.
        self.bn1 = nn.BatchNorm2d(outputs, eps=0.01)
        self.bn2 = nn.BatchNorm2d(outputs, eps=0.01)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        return F.avg_pool2d(F.relu(self.bn2(self.conv2(x))), (1, 2))


class _AcousticModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_block1 = _ConvBlock(1, 48)
        self.conv_block2 = _ConvBlock(48, 64)
        self.conv_block3 = _ConvBlock(64, 96)
        self.conv_block4 = _ConvBlock(96, 128)
        self.fc5 = nn.Linear(1792, 768, bias=False)
        self.bn5 = nn.BatchNorm1d(768)
        self.gru = nn.GRU(768, 256, 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, _KEYS)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(x))))
        x = self.fc5(x.transpose(1, 2).flatten(2))
        x = F.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))
        return torch.sigmoid(self.fc(self.gru(x)[0]))


class NoteNetwork(nn.Module):
    """Ses ``(pencere, örnek)`` → başlangıç, bitiş, sürme, vuruş gücü: ``(pencere, çerçeve, 88)``.

    Çerçeve 10 ms'dir, ilk sütun piyanonun en pes tuşudur (La0, MIDI 21).
    """

    def __init__(self) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(_MELS, eps=0.01)
        self.frame_model = _AcousticModel()
        self.reg_onset_model = _AcousticModel()
        self.reg_offset_model = _AcousticModel()
        self.velocity_model = _AcousticModel()
        self.reg_onset_gru = nn.GRU(2 * _KEYS, 256, 1, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, _KEYS)
        self.frame_gru = nn.GRU(3 * _KEYS, 256, 1, batch_first=True, bidirectional=True)
        self.frame_fc = nn.Linear(512, _KEYS)
        self.register_buffer("window", torch.hann_window(_FFT, periodic=True))
        mel = librosa_module().filters.mel(
            sr=RATE, n_fft=_FFT, n_mels=_MELS, fmin=30, fmax=RATE / 2
        )
        self.register_buffer("mel", torch.from_numpy(mel.T.copy()))

    def forward(self, audio: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        spectrum = torch.stft(
            audio, _FFT, HOP, _FFT, self.window, center=True, pad_mode="reflect",
            return_complex=True,
        )  # fmt: skip
        power = (spectrum.real**2 + spectrum.imag**2).transpose(1, 2)
        x = 10 * torch.log10(torch.clamp(power @ self.mel, min=1e-10))
        x = self.bn0(x[:, None].transpose(1, 3)).transpose(1, 3)
        frame, onset = self.frame_model(x), self.reg_onset_model(x)
        offset, velocity = self.reg_offset_model(x), self.velocity_model(x)
        both = torch.cat((onset, onset**0.5 * velocity), dim=2)
        onset = torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(both)[0]))
        every = torch.cat((frame, onset, offset), dim=2)
        frame = torch.sigmoid(self.frame_fc(self.frame_gru(every)[0]))
        return onset, offset, frame, velocity


def load_network(path: Path) -> NoteNetwork:
    state = _safetensors(path) if path.suffix == ".safetensors" else _checkpoint(path)
    # Tayf ve mel katmanları burada hesaplanır; piyano dosyasındaki mel süzgeci yarı duyarlıklıdır.
    ready = ("spectrogram_extractor.", "logmel_extractor.")
    state = {name: value for name, value in state.items() if not name.startswith(ready)}
    network = NoteNetwork()
    missing, unknown = network.load_state_dict(state, strict=False)
    if unknown or set(missing) - {"window", "mel"}:
        raise RuntimeError(f"Model dosyası beklenen ağa uymuyor: {path.name}")
    return network.eval().to(memory_format=torch.channels_last)


def _checkpoint(path: Path) -> dict[str, Tensor]:
    """PyTorch dosyası. Yalnız sayı dizisi türlerine izin verilir; dosya kod çalıştıramaz."""
    kinds = {type(np.dtype(name)) for name in ("f4", "f8", "i8", "u4", "?")}
    allowed = [
        # Dosya numpy 1 ile yazılmış; işlev o günkü adıyla aranır.
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, *kinds,
    ]  # fmt: skip
    with torch.serialization.safe_globals(allowed):
        return dict(torch.load(path, map_location="cpu", weights_only=True)["model"])


def _safetensors(path: Path) -> dict[str, Tensor]:
    """safetensors: 8 baytlık başlık uzunluğu, JSON başlık, ardından ham sayılar."""
    kinds = {"F16": np.float16, "F32": np.float32, "I32": np.int32, "I64": np.int64}
    data = path.read_bytes()
    (size,) = struct.unpack("<Q", data[:8])
    out = {}
    for name, entry in json.loads(data[8 : 8 + size]).items():
        if name == "__metadata__":
            continue
        first, last = entry["data_offsets"]
        values = np.frombuffer(data[8 + size + first : 8 + size + last], kinds[entry["dtype"]])
        tensor = torch.from_numpy(values.reshape(entry["shape"]).copy())
        out[name] = tensor.float() if tensor.is_floating_point() else tensor
    return out
