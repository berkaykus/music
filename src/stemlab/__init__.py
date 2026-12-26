"""stemlab: müzik dosyalarını enstrüman kanallarına ayırır."""

__version__ = "0.1.0"

# NVIDIA hızlandırma paketi kuruluysa, torch içe aktarılmadan önce yolunu etkinleştir.
from . import gpu_pack as _gpu_pack

_gpu_pack.activate()
