import { afterEach, describe, expect, it, vi } from "vitest";
import { notesSummary } from "../mock/notes.ts";
import type { Chord, ChordEdit } from "../src/api/types";
import {
  QUALITIES, chordBars, chordEdits, loadChordView, noteNames, placeOf, sameChord, saveChordView, shownChords, solfege, splitChord, withChord, withoutChord, type ShownChord,
} from "../src/lib/chords";

const chord = (name: string, simple: string, at: number, beats: number, patch: Partial<Chord> = {}): Chord => ({
  start: at / 2, end: (at + beats) / 2, measure: Math.floor(at / 4), beat: at % 4, beats,
  name_tr: name, name_en: `en ${name}`, degree: `d ${simple}`, simple_tr: simple, simple_en: `en ${simple}`, simple_degree: `d ${simple}`,
  confidence: 1, detail_confidence: 1, sure: true, root: 0, quality: "maj", bass: null, edited: false, ...patch,
});
const SONG = [chord("Rem", "Rem", 0, 4), chord("Rem7", "Rem", 4, 2, { sure: false }), chord("Lasus4", "La", 6, 1), chord("La", "La", 7, 5)];
const names = (shown: ShownChord[]) => shown.map((c) => [c.name, c.start, c.measure, c.beat, c.beats, c.doubtful]);

describe("chord names", () => {
  it("shows every detail and what is doubtful", () => {
    expect(names(shownChords(SONG, { naming: "tr", detailed: true }))).toEqual([
      ["Rem", 0, 0, 0, 4, false], ["Rem7", 2, 1, 0, 2, true], ["Lasus4", 3, 1, 2, 1, false], ["La", 3.5, 1, 3, 5, false],
    ]);
  });

  it("joins neighbours that become the same plain chord", () => {
    expect(names(shownChords(SONG, { naming: "en", detailed: false }))).toEqual([["en Rem", 0, 0, 0, 6, false], ["en La", 3, 1, 2, 6, false]]);
  });

  it("writes letters as solfège, the bass too", () => {
    expect(["F#m7/C#", "Bb", "Asus4", "G♯dim", "Dmadd9", "N.C."].map(solfege)).toEqual(["Fa#m7/Do#", "Sib", "Lasus4", "Sol♯dim", "Remadd9", "N.C."]);
  });
});

describe("bars", () => {
  const place = { meter: "4/4", pickup_beats: 0, measure_starts: [0, 2, 4] };
  const cells = (shown: ShownChord[], summary = place) =>
    chordBars(shown, summary).map((b) => [b.number, b.start, b.cells.map((c) => [c.chord, c.name, c.held, c.beat, c.beats])]);

  it("splits a chord at the bar lines", () => {
    expect(cells(shownChords(SONG, { naming: "tr", detailed: false }))).toEqual([
      [1, 0, [[0, "Rem", false, 0, 4]]],
      [2, 2, [[0, "Rem", true, 0, 2], [1, "La", false, 2, 2]]],
      [3, 4, [[1, "La", true, 0, 4]]],
    ]);
  });

  it("gives an incomplete first measure the number 0 and its own length", () => {
    const shown = [{ start: 0, name: "Rem", doubtful: false, edited: false, measure: 0, beat: 0, beats: 4 }];
    const bars = chordBars(shown, { meter: "3/4", pickup_beats: 1, measure_starts: [0, 0.5] });
    expect(bars.map((b) => [b.number, b.beats, b.cells.map((c) => c.beats)])).toEqual([[0, 1, [1]], [1, 3, [3]]]);
  });

  it("fills the mock song without a gap", () => {
    const summary = notesSummary("şarkı");
    for (const detailed of [true, false]) {
      const bars = chordBars(shownChords(summary.chords, { naming: "degree", detailed }), summary);
      expect(bars).toHaveLength(summary.measure_starts.length);
      for (const bar of bars) expect(bar.cells.reduce((at, c) => (expect(c.beat).toBe(at), at + c.beats), 0)).toBe(4);
    }
  });
});

describe("editing", () => {
  const edit = (root: number | null, beats: number, quality = "maj", bass: number | null = null): ChordEdit => ({ beats, root, quality, bass });
  const song = [edit(0, 4), edit(5, 3, "7", 9), edit(null, 1, "N")];

  it("changes, removes and splits without changing the length", () => {
    expect(withChord(song, 1, edit(7, 3))).toEqual([song[0], edit(7, 3), song[2]]);
    expect(withoutChord(song, 1)).toEqual([edit(0, 7), song[2]]);
    expect(withoutChord(song, 0)).toEqual([edit(5, 7, "7", 9), song[2]]);
    expect(splitChord(song, 1, 1)).toEqual([song[0], edit(5, 1, "7", 9), edit(5, 2, "7", 9), song[2]]);
  });

  it("knows when nothing was changed", () => {
    expect(sameChord(edit(5, 1, "7", 5), edit(5, 2, "7"))).toBe(true);
    expect(sameChord(edit(5, 1, "7", 9), edit(5, 1, "7"))).toBe(false);
    expect(sameChord(edit(null, 1, "N"), edit(null, 1, "maj"))).toBe(true);
  });

  it("shows neighbours of the same name one by one, and what was edited", () => {
    const chords = [chord("Do", "Do", 0, 2), chord("Do", "Do", 2, 2, { edited: true })];
    const view = { naming: "tr", detailed: true } as const;
    expect(shownChords(chords, view, true).map((c) => [c.beats, c.edited])).toEqual([[2, false], [2, true]]);
    expect(shownChords(chords, view).map((c) => [c.beats, c.edited])).toEqual([[4, true]]);
    expect(chordEdits(chords)).toEqual([edit(0, 2), edit(0, 2)]);
  });

  it("names the beat of a cut across bar lines", () => {
    const place = { meter: "3/4", pickup_beats: 2 };
    expect([0, 1, 2, 5].map((after) => placeOf({ measure: 0, beat: 0 }, after, place))).toEqual([
      { measure: 0, beat: 1 }, { measure: 0, beat: 2 }, { measure: 1, beat: 1 }, { measure: 2, beat: 1 },
    ]);
    expect(placeOf({ measure: 1, beat: 3 }, 1, { meter: "4/4", pickup_beats: 0 })).toEqual({ measure: 3, beat: 1 });
  });

  it("offers every note and quality once", () => {
    expect(noteNames("degree")).toEqual(noteNames("tr"));
    expect([noteNames("tr")[1], noteNames("tr")[7], noteNames("en")[10]]).toEqual(["Do# / Reb", "Sol", "A# / Bb"]);
    expect(new Set(QUALITIES.map(([q]) => q)).size).toBe(20);
  });
});

describe("the chosen names", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("survive a reload, and nonsense in the storage", () => {
    const stored = new Map<string, string>();
    vi.stubGlobal("localStorage", { getItem: (k: string) => stored.get(k) ?? null, setItem: (k: string, v: string) => stored.set(k, v) });
    expect(loadChordView()).toEqual({ naming: "tr", detailed: true });
    saveChordView({ naming: "degree", detailed: false });
    expect(loadChordView()).toEqual({ naming: "degree", detailed: false });
    for (const bad of ["{", '{"naming":"toString","detailed":3}', "null"]) {
      stored.set("stemlab.chords", bad);
      expect(loadChordView()).toEqual({ naming: "tr", detailed: true });
    }
  });
});
