import type { Chord, ChordEdit, NotesSummary } from "../api/types";

export type Naming = "tr" | "en" | "degree";

export interface ChordView {
  naming: Naming;
  /** Sevenths, suspensions, added tones and inversions; otherwise only major, minor and "5". */
  detailed: boolean;
}

export interface ShownChord {
  start: number;
  name: string;
  /** The added tones are uncertain; the plain chord is more reliable. */
  doubtful: boolean;
  edited: boolean;
  measure: number;
  beat: number;
  beats: number;
}

/** Where a chord (or the rest of it, after a bar line) stands inside a measure. */
export interface ChordCell {
  /** Position in the list of shown chords. */
  chord: number;
  name: string;
  doubtful: boolean;
  edited: boolean;
  /** The chord was already sounding before the bar line. */
  held: boolean;
  /** From 0. */
  beat: number;
  beats: number;
}

export interface ChordBar {
  number: number;
  start: number;
  beats: number;
  cells: ChordCell[];
}

export const NO_CHORD = "N";

const FIELDS = {
  tr: ["name_tr", "simple_tr"],
  en: ["name_en", "simple_en"],
  degree: ["degree", "simple_degree"],
} as const;

/** The chords under the chosen names; neighbours that end up with the same name become one, unless `apart`. */
export function shownChords(chords: Chord[], { naming, detailed }: ChordView, apart = false): ShownChord[] {
  const field = FIELDS[naming][detailed ? 0 : 1];
  const shown: ShownChord[] = [];
  for (const chord of chords) {
    const name = chord[field];
    const doubtful = detailed && !chord.sure;
    const last = shown.at(-1);
    // Degrees leave out the bass, so a chord and its inversion can share a name.
    if (!apart && last && last.name === name && last.doubtful === doubtful) {
      last.beats += chord.beats;
      last.edited ||= chord.edited;
    } else shown.push({ start: chord.start, name, doubtful, edited: !!chord.edited, measure: chord.measure, beat: chord.beat, beats: chord.beats });
  }
  return shown;
}

/** Measures with their chords. A chord that crosses a bar line is repeated as `held`. */
export function chordBars(chords: ShownChord[], summary: Pick<NotesSummary, "meter" | "measure_starts" | "pickup_beats">): ChordBar[] {
  const full = Number.parseInt(summary.meter, 10);
  const pickup = summary.pickup_beats;
  const bars: ChordBar[] = [];
  chords.forEach((chord, index) => {
    let { measure, beat, beats } = chord;
    for (let held = false; beats > 0; held = true) {
      const size = pickup && measure === 0 ? pickup : full;
      const here = Math.min(beats, size - beat);
      const bar = (bars[measure] ??= { number: measure + (pickup ? 0 : 1), start: summary.measure_starts[measure] ?? chord.start, beats: size, cells: [] });
      bar.cells.push({ chord: index, name: chord.name, doubtful: chord.doubtful, edited: chord.edited, held, beat, beats: here });
      beats -= here;
      beat = 0;
      measure++;
    }
  });
  return bars;
}

/** Written in the chord name after the root; the same order in the editor. */
export const QUALITIES: [quality: string, suffix: string][] = [
  ["maj", ""], ["min", "m"], ["7", "7"], ["m7", "m7"], ["maj7", "maj7"], ["5", "5"], ["sus4", "sus4"], ["sus2", "sus2"], ["7sus4", "7sus4"],
  ["6", "6"], ["m6", "m6"], ["add9", "add9"], ["madd9", "madd9"], ["9", "9"], ["m9", "m9"], ["maj9", "maj9"],
  ["dim", "dim"], ["dim7", "dim7"], ["m7b5", "m7b5"], ["aug", "aug"],
];

const LETTERS = ["C", "C# / Db", "D", "D# / Eb", "E", "F", "F# / Gb", "G", "G# / Ab", "A", "A# / Bb", "B"];

/** The twelve notes from C; degrees have no names of their own for them. */
export const noteNames = (naming: Naming) => (naming === "en" ? LETTERS : LETTERS.map((name) => name.split(" / ").map(solfege).join(" / ")));

export const chordEdits = (chords: Chord[]): ChordEdit[] => chords.map(({ beats, root, quality, bass }) => ({ beats, root, quality, bass }));

export const sameChord = (a: ChordEdit, b: ChordEdit) =>
  a.root === b.root && (a.root === null || (a.quality === b.quality && (a.bass ?? a.root) === (b.bass ?? b.root)));

export const withChord = (chords: ChordEdit[], index: number, chord: ChordEdit) => chords.map((c, i) => (i === index ? chord : c));

/** The chord before it (for the first one, the next) takes over the time. */
export function withoutChord(chords: ChordEdit[], index: number): ChordEdit[] {
  const heir = index > 0 ? index - 1 : 1;
  return chords.map((c, i) => (i === heir ? { ...c, beats: c.beats + chords[index]!.beats } : c)).filter((_, i) => i !== index);
}

/** Two chords of the same name; the second starts `at` beats after the first. */
export const splitChord = (chords: ChordEdit[], index: number, at: number) =>
  chords.flatMap((c, i) => (i === index ? [{ ...c, beats: at }, { ...c, beats: c.beats - at }] : [c]));

/** Measure number and beat (from 1) that lie `after` beats behind the start of the chord. */
export function placeOf(chord: Pick<Chord, "measure" | "beat">, after: number, summary: Pick<NotesSummary, "meter" | "pickup_beats">): { measure: number; beat: number } {
  let { measure } = chord;
  let beat = chord.beat + after;
  const size = () => (summary.pickup_beats && measure === 0 ? summary.pickup_beats : Number.parseInt(summary.meter, 10));
  while (beat >= size()) {
    beat -= size();
    measure++;
  }
  return { measure: measure + (summary.pickup_beats ? 0 : 1), beat: beat + 1 };
}

const SOLFEGE: Record<string, string> = { C: "Do", D: "Re", E: "Mi", F: "Fa", G: "Sol", A: "La", B: "Si" };

/** "F#m7/C#" → "Fa#m7/Do#". */
export const solfege = (name: string) =>
  name === "N.C." ? name : name.replace(/(^|\/)([A-G])/g, (_, before: string, letter: string) => before + SOLFEGE[letter]);

const KEY = "stemlab.chords";

/** The chosen names survive a reload. Storage may be unavailable. */
export function loadChordView(): ChordView {
  const view: ChordView = { naming: "tr", detailed: true };
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<ChordView>;
    if (saved.naming && Object.hasOwn(FIELDS, saved.naming)) view.naming = saved.naming;
    if (typeof saved.detailed === "boolean") view.detailed = saved.detailed;
  } catch {
    // the defaults will do
  }
  return view;
}

export function saveChordView(view: ChordView) {
  try {
    localStorage.setItem(KEY, JSON.stringify(view));
  } catch {
    // not essential
  }
}
