import { describe, expect, it } from "vitest";
import { notesSummary } from "../mock/notes.ts";
import type { NotesSummary } from "../src/api/types";
import { extraTime, fileRows, noteFacts, slowParts } from "../src/lib/notes";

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
