"""CI yardımcı betiği: bir komutu çalıştırır, çıktısını gösterir ve sonucunu
GitHub denetim açıklaması (annotation) olarak da yazar.

Kullanım: python scripts/ci_run.py "Adım adı" -- komut arg1 arg2 ...
"""

from __future__ import annotations

import subprocess
import sys
import time

TAIL_CHARS = 6000


def _escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def main() -> int:
    if "--" not in sys.argv:
        print(__doc__)
        return 2
    split = sys.argv.index("--")
    title = " ".join(sys.argv[1:split]) or "adım"
    command = sys.argv[split + 1 :]
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
    )
    lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    code = process.wait()
    elapsed = time.monotonic() - started
    tail = "".join(lines)[-TAIL_CHARS:]
    kind = "notice" if code == 0 else "error"
    label = f"{title} - {'ok' if code == 0 else f'exit {code}'} - {elapsed:.0f}s"
    label = _escape(label).replace(":", "%3A").replace(",", "%2C")
    print(f"::{kind} title={label}::{_escape(tail)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
