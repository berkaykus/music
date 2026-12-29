/** Made-up transcription result, in the shape of `GET /api/jobs/{id}/notes`. */
import type { NoteFile, NotePart, NotesSummary } from "../src/api/types";

export function notesFiles(title: string): NoteFile[] {
  const file = (label: string, part: NotePart | null, kind: NoteFile["kind"], bytes: number): NoteFile => ({ name: `${title} - ${label}`, part, kind, bytes });
  return [
    ...(["bas", "vokal", "davul"] as const).flatMap((part) => [
      file(`${part}.mid`, part, "midi", 4100),
      file(`${part}.musicxml`, part, "musicxml", 182_000),
      ...(part === "bas" ? [file("bas tab.txt", part, "tab", 16_300)] : []),
    ]),
    file("notalar.mid", null, "midi", 12_900),
    file("bilgi.txt", null, "info", 1500),
  ];
}

export const notesSummary = (title: string): NotesSummary => ({
  key: { name: "Re minör", score: 1.02 },
  key_confidence: 0.35,
  alternatives: [{ name: "Re majör", score: 0.97 }, { name: "Sol minör", score: 0.71 }, { name: "Fa majör", score: 0.66 }, { name: "La minör", score: 0.58 }],
  tempo: 127.96,
  tempo_alternative: 63.98,
  tempo_steady: true,
  meter: "4/4",
  meter_is_guess: true,
  tuning_hz: 442.31,
  tuning_cents: 9.1,
  parts: [{ name: "bas", count: 412 }, { name: "vokal", count: 268 }, { name: "davul", count: 1104 }],
  warnings: [
    "Ton kesin değil: Re majör de hemen hemen aynı ölçüde uyuyor.",
    "Tempo 128.0 yerine 64.0 de sayılabilir (yarım ya da iki kat); nota değerleri buna göre değişir, sesin hızı değişmez.",
    "4/4 ölçü ve ölçü başının yeri bir tahmindir; belirgin bir düzen bulunamadı.",
    "Zil kanalındaki güçlü vuruşlar crash, zayıflar ride yazılır; bu bir tahmindir. Açık ve kapalı hi-hat ayrılmaz.",
  ],
  files: notesFiles(title),
});

export function notesTab(title: string): string {
  const bar = (cells: string) => cells.padEnd(32, "-");
  const line = (n: number) => [
    `Ölçü ${n}  (${Math.floor((n * 1.875) / 60)}:${((n * 1.875) % 60).toFixed(1).padStart(4, "0")})`,
    `   ${"1       2       3       4       ".repeat(2)}`.trimEnd(),
    `G |${bar("")}|${bar("")}|`,
    `D |${bar("0---0-------3---")}|${bar("----------------0---")}|`,
    `A |${bar("--------3---")}|${bar("5---5---3---")}|`,
    `E |${bar("")}|${bar("------------------------1---")}|`,
    "",
  ];
  return [`${title} - bas tabı`, "Ton: Re minör · 128.0 vuruş/dk", "Akort (pesten tize): E1 A1 D2 G2", "Sütun başına 1/16 nota; üstteki sayılar vuruşlardır.", "",
    ...Array.from({ length: 24 }, (_, i) => line(i * 2 + 1)).flat()].join("\n");
}
