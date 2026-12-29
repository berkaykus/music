import type { Chord, NotesSummary } from "../api/types";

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

/** The chords under the chosen names; neighbours that end up with the same name become one. */
export function shownChords(chords: Chord[], { naming, detailed }: ChordView): ShownChord[] {
  const field = FIELDS[naming][detailed ? 0 : 1];
  const shown: ShownChord[] = [];
  for (const chord of chords) {
    const name = chord[field];
    const doubtful = detailed && !chord.sure;
    const last = shown.at(-1);
    // Degrees leave out the bass, so a chord and its inversion can share a name.
    if (last && last.name === name && last.doubtful === doubtful) last.beats += chord.beats;
    else shown.push({ start: chord.start, name, doubtful, measure: chord.measure, beat: chord.beat, beats: chord.beats });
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
      bar.cells.push({ chord: index, name: chord.name, doubtful: chord.doubtful, held, beat, beats: here });
      beats -= here;
      beat = 0;
      measure++;
    }
  });
  return bars;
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
