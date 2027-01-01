import { describe, expect, it } from "vitest";
import { notesSummary } from "../mock/notes.ts";
import type { NotesSummary } from "../src/api/types";
import { AUTOMATIC, KEYS, extraTime, fileRows, keyValue, movesBeats, noteFacts, readKey, readTempo, sameOverrides, slowParts, tempoChoice, tempoOf } from "../src/lib/notes";

const summary = (patch: Partial<NotesSummary> = {}): NotesSummary => ({ ...notesSummary("şarkı"), ...patch });
const facts = (patch?: Partial<NotesSummary>) => noteFacts(summary(patch)).map(({ value, note }) => [value, note]);

describe("song facts", () => {
  it("shows the value and what else is possible", () => {
    expect(facts()).toEqual([
      ["Re minör", "Diğer adaylar: Re majör, Sol minör, Fa majör"],
      ["128 vuruş/dk", "64 de sayılabilir"],
      ["4/4", "tahmin"],
      ["La = 442,3 Hz", "440 Hz'e göre +9 sent"],
    ]);
  });

  it("leaves out what the server did not find", () => {
    const plain = facts({ alternatives: [], tempo_alternative: null, meter_is_guess: false, tuning_cents: -0.3, tuning_hz: 439.92 });
    expect(plain.map(([, note]) => note)).toEqual(["", "", "", "standart akort"]);
  });

  it("says when the tempo is an average, and shows a flat tuning", () => {
    const [, tempo, , tuning] = facts({ tempo: 93.25, tempo_steady: false, tuning_cents: -21.6 });
    expect(tempo).toEqual(["93,3 vuruş/dk", "ortalama; tempo sabit değil; 64 de sayılabilir"]);
    expect(tuning![1]).toBe("440 Hz'e göre −22 sent");
  });
});

describe("values set by hand", () => {
  it("are shown with what was found", () => {
    const overrides = { tempo: "half", beats_per_bar: 3, bar_shift: 0, key: { tonic: 7, mode: "minor" } } as const;
    const notes = facts({ overrides, tempo: 64, meter: "3/4", tempo_alternative: null }).map(([, note]) => note);
    expect(notes.slice(0, 3)).toEqual(["elle verildi; bulunan: Re minör", "elle verildi; bulunan: 128", "elle verildi; bulunan: 4/4"]);
  });

  it("read the tempo, and keep the heard beats for the half and the double", () => {
    expect(["92,5", " 74 ", "", "hızlı", "5", "401"].map(readTempo)).toEqual([92.5, 74, null, null, null, null]);
    expect([148.3, 74.2, 74.1, 296.6, 90].map((bpm) => tempoChoice(bpm, 148.3))).toEqual([null, "half", "half", "double", 90]);
    expect([null, "half", "double", 90].map((v) => tempoOf(v as never, 148))).toEqual([148, 74, 296, 90]);
  });

  it("know what has changed", () => {
    const key = { tonic: 9, mode: "minor" } as const;
    expect(sameOverrides(AUTOMATIC, { ...AUTOMATIC })).toBe(true);
    expect(sameOverrides(AUTOMATIC, { ...AUTOMATIC, key })).toBe(false);
    expect(movesBeats(AUTOMATIC, { ...AUTOMATIC, key, bar_shift: 1 })).toBe(false);
    expect(movesBeats(AUTOMATIC, { ...AUTOMATIC, beats_per_bar: 3 })).toBe(true);
    expect([readKey(keyValue(key)), readKey("")]).toEqual([key, null]);
    expect(KEYS).toHaveLength(24);
    expect(KEYS.find((k) => k.value === "9 minor")!.label).toBe("La minör");
  });
});

describe("file rows", () => {
  it("gives every part its files and ends with the whole song", () => {
    const rows = fileRows(summary()).map((r) => [r.label, r.count, r.files.map((f) => f.kind)]);
    expect(rows).toEqual([
      ["Bas", 412, ["midi", "musicxml", "tab"]],
      ["Vokal", 268, ["midi", "musicxml"]],
      ["Davul", 1104, ["midi", "musicxml"]],
      ["Gitar", 930, ["midi", "musicxml", "tab"]],
      ["Piyano", 645, ["midi", "musicxml"]],
      ["Hepsi bir arada", null, ["midi", "chords", "info"]],
    ]);
  });

  it("keeps a part without notes, with nothing to download", () => {
    const { files, parts } = summary();
    const row = fileRows(summary({
      files: files.filter((f) => f.part !== "vokal"),
      parts: parts.map((p) => (p.name === "vokal" ? { ...p, count: 0 } : p)),
    }))[1]!;
    expect([row.count, row.files]).toEqual([0, []]);
  });
});

describe("parts that take long", () => {
  const stems = [{ name: "bass", silent: false }, { name: "guitar", silent: false }, { name: "piano", silent: true }];

  it("are offered only when the stem has sound", () => {
    expect(slowParts(stems)).toEqual(["guitar"]);
    expect(slowParts(stems.map((s) => ({ ...s, silent: false })))).toEqual(["guitar", "piano"]);
    expect(slowParts([])).toEqual([]);
  });

  it("tell the extra time of those that are wanted", () => {
    const both = { guitar: true, piano: true };
    expect(extraTime(240, ["guitar", "piano"], both)).toBe("Yaklaşık 2,5 dakika");
    expect(extraTime(240, ["guitar", "piano"], { ...both, piano: false })).toBe("Yaklaşık 1,5 dakika");
    expect(extraTime(240, ["guitar"], { ...both, guitar: false })).toBe("");
  });

  it("are missing from the files when they were left out", () => {
    const rows = fileRows(notesSummary("şarkı", { guitar: false, piano: true }));
    expect(rows.map((r) => r.part)).toEqual(["bas", "vokal", "davul", "piyano", null]);
  });
});
