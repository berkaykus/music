"""CI yardımcı betiği: bir komutu çalıştırır, çıktısını gösterir ve sonucunu
GitHub denetim açıklaması (annotation) olarak da yazar.

Kullanım: python scripts/ci_run.py "Adım adı" -- komut arg1 arg2 ...
"""

from __future__ import annotations

import subprocess
import sys
import time

MAX_PARTS = 4
TAIL_CHARS = 3800  # GitHub açıklama iletisini 4096 karakterde keser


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
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    code = process.wait()
    elapsed = time.monotonic() - started
    # Sunucunun istek günlüğü açıklamada yer kaplamasın.
    kept = [line for line in lines if not line.startswith("INFO:")]
    text = "".join(kept)[-TAIL_CHARS * MAX_PARTS :]
    parts = [text[i : i + TAIL_CHARS] for i in range(0, len(text), TAIL_CHARS)] or [""]
    kind = "notice" if code == 0 else "error"
    for number, part in enumerate(parts, start=1):
        label = f"{title} - {'ok' if code == 0 else f'exit {code}'} - {elapsed:.0f}s"
        if len(parts) > 1:
            label += f" ({number}/{len(parts)})"
        label = _escape(label).replace(":", "%3A").replace(",", "%2C")
        print(f"::{kind} title={label}::{_escape(part)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
