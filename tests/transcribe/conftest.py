from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_models(request, monkeypatch):
    """Gitar ve piyano ağlarının yerine yer tutucu çalışır; model indirilmez."""
    if request.node.get_closest_marker("slow") is None:
        monkeypatch.setenv("STEMLAB_BACKEND", "fake")
    else:
        monkeypatch.delenv("STEMLAB_BACKEND", raising=False)
