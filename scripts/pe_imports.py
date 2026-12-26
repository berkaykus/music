"""Bir klasördeki .exe/.dll/.pyd dosyalarının gereksindiği, ama bulunamayan DLL'leri listeler.

Kurulum sınamasında kullanılır: programla gelen ffmpeg ve Python, bilgisayarda bulunmayan
bir sistem kitaplığına bağlıysa (ör. Windows N sürümlerinde Media Foundation) hangisi
olduğunu söyler. Yalnızca standart kitaplığı kullanır.

Kullanım: python pe_imports.py [--ignore a.dll,b.dll] [--shipped onek1,onek2] KLASOR [...]
  --ignore   eksik olsa da sayılmayacak (isteğe bağlı) kitaplıklar
  --shipped  adı bu öneklerle başlayan kitaplıklar sistemde bulunsa bile klasörün içinde
             olmalıdır (ör. Visual C++ çalışma zamanı: hedef bilgisayarda kurulu olmayabilir)
Çıkış kodu: eksik varsa 1.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path


def _imports(path: Path) -> tuple[set[str], set[str]]:
    """(doğrudan içe aktarılan DLL adları, gecikmeli yüklenenler); PE değilse boş."""
    data = path.read_bytes()
    if data[:2] != b"MZ" or len(data) < 0x40:
        return set(), set()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe : pe + 4] != b"PE\0\0":
        return set(), set()
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    magic = struct.unpack_from("<H", data, optional)[0]
    directories = optional + (112 if magic == 0x20B else 96)
    table = optional + optional_size
    layout = [struct.unpack_from("<IIII", data, table + 40 * i + 8) for i in range(sections)]

    def offset(rva: int) -> int | None:
        for size, address, raw_size, raw in layout:
            if address <= rva < address + max(size, raw_size):
                return raw + rva - address
        return None

    def name(rva: int) -> str | None:
        start = offset(rva)
        if start is None:
            return None
        return data[start : data.index(b"\0", start)].decode("ascii", "replace").lower()

    def walk(index: int, entry: int, field: int) -> set[str]:
        rva = struct.unpack_from("<I", data, directories + 8 * index)[0]
        start = offset(rva) if rva else None
        found: set[str] = set()
        while start is not None and start + entry <= len(data):
            record = data[start : start + entry]
            if not any(record):
                break
            dll = name(struct.unpack_from("<I", record, field)[0])
            if dll:
                found.add(dll)
            start += entry
        return found

    return walk(1, 20, 12), walk(13, 32, 4)


def _system_dirs() -> list[Path]:
    root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return [root / "System32", root]


def missing(
    folders: list[Path], ignore: frozenset[str] = frozenset(), shipped_only: tuple[str, ...] = ()
) -> dict[str, dict[str, list[str]]]:
    files = [
        p for folder in folders for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in (".exe", ".dll", ".pyd")
    ]  # fmt: skip
    shipped = {p.name.lower() for p in files}
    system = _system_dirs()
    known: dict[str, bool] = {}

    def present(dll: str) -> bool:
        if dll.startswith(("api-ms-", "ext-ms-")) or dll in shipped or dll in ignore:
            return True
        if shipped_only and dll.startswith(shipped_only):
            return False
        if dll not in known:
            known[dll] = any((folder / dll).exists() for folder in system)
        return known[dll]

    report: dict[str, dict[str, list[str]]] = {"direct": {}, "delayed": {}}
    for path in files:
        try:
            direct, delayed = _imports(path)
        except (OSError, ValueError, struct.error):
            continue
        for kind, names in (("direct", direct), ("delayed", delayed)):
            for dll in sorted(names):
                if not present(dll):
                    report[kind].setdefault(dll, []).append(path.name)
    return report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    arguments = sys.argv[1:]
    options = {"--ignore": "", "--shipped": ""}
    while arguments and arguments[0] in options:
        options[arguments[0]] = arguments[1]
        arguments = arguments[2:]
    ignore = frozenset(name.lower() for name in options["--ignore"].split(",") if name)
    prefixes = tuple(name.lower() for name in options["--shipped"].split(",") if name)
    report = missing([Path(arg) for arg in arguments], ignore, prefixes)
    for kind, title in (("direct", "EKSIK"), ("delayed", "eksik (gecikmeli yukleme)")):
        for dll, users in sorted(report[kind].items()):
            shown = ", ".join(users[:6]) + (f" (+{len(users) - 6})" if len(users) > 6 else "")
            print(f"  {title}: {dll}  <- {shown}")
    if not report["direct"] and not report["delayed"]:
        print("  eksik sistem kitapligi yok")
    return 1 if report["direct"] else 0


if __name__ == "__main__":
    sys.exit(main())
