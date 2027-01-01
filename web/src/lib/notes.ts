import type { NoteFile, NotePart, NotesOptions, NotesOverrides, NotesSummary, Stem } from "../api/types";
import { t } from "../strings";
import { decimal } from "./format";

const OTHER_KEYS = 3;
/** Measured on four processor cores: time taken, per second of song and part. */
const SLOW_PACE = 0.3;

/** The parts that take long and have something to transcribe. */
export const slowParts = (stems: Pick<Stem, "name" | "silent">[]): (keyof NotesOptions)[] =>
  (["guitar", "piano"] as const).filter((name) => stems.some((s) => s.name === name && !s.silent));

/** Extra time in words, rounded up to half a minute; empty when none of them is wanted. */
export function extraTime(seconds: number, parts: (keyof NotesOptions)[], options: NotesOptions): string {
  const wanted = parts.filter((name) => options[name]).length;
  return wanted ? t.notes.minutes(decimal(Math.ceil((wanted * seconds * SLOW_PACE) / 30) / 2)) : "";
}

export interface Fact {
  label: string;
  value: string;
  /** Shown smaller below the value; empty when there is nothing to add. */
  note: string;
}

/** Key, tempo, meter and tuning as they are shown. */
export function noteFacts(s: NotesSummary): Fact[] {
  const cents = Math.round(s.tuning_cents);
  const { overrides: given, detected } = s;
  const byHand = (set: unknown, found: string | null | undefined) => (set && found ? t.fix.byHand(found) : "");
  const tempoNotes = [
    ...(given?.tempo ? [byHand(true, detected && decimal(detected.tempo))] : []),
    ...(s.tempo_steady ? [] : [t.notes.average]),
    ...(s.tempo_alternative === null ? [] : [t.notes.otherTempo(decimal(s.tempo_alternative))]),
  ];
  const others = s.alternatives.slice(0, OTHER_KEYS).map((k) => k.name).join(", ");
  return [
    { label: t.notes.key, value: s.key.name, note: byHand(given?.key, detected?.key) || (others && t.notes.otherKeys(others)) },
    { label: t.notes.tempo, value: t.notes.bpm(decimal(s.tempo)), note: tempoNotes.filter(Boolean).join("; ") },
    { label: t.notes.meter, value: s.meter, note: byHand(given?.beats_per_bar, detected?.meter) || (s.meter_is_guess ? t.notes.meterGuess : "") },
    {
      label: t.notes.tuning,
      value: t.notes.tuningValue(decimal(s.tuning_hz)),
      note: cents === 0 ? t.notes.standard : t.notes.cents(`${cents > 0 ? "+" : "−"}${Math.abs(cents)}`),
    },
  ];
}

export interface FileRow {
  part: NotePart | null;
  label: string;
  /** null for the row of files that cover the whole song. */
  count: number | null;
  files: NoteFile[];
}

/** One row per part, then the files of the whole song. */
export function fileRows(s: NotesSummary): FileRow[] {
  const rows: FileRow[] = s.parts.map(({ name, count }) => ({
    part: name, label: t.notes.parts[name], count, files: s.files.filter((f) => f.part === name),
  }));
  const whole = s.files.filter((f) => f.part === null);
  return whole.length ? [...rows, { part: null, label: t.notes.whole, count: null, files: whole }] : rows;
}

export const AUTOMATIC: NotesOverrides = { tempo: null, beats_per_bar: null, bar_shift: 0, key: null };
const TEMPO_MIN = 20;
const TEMPO_MAX = 400;

/** Tempo in beats per minute that the overrides stand for. */
export const tempoOf = (tempo: NotesOverrides["tempo"], detected: number) =>
  tempo === "half" ? detected / 2 : tempo === "double" ? detected * 2 : (tempo ?? detected);

/** What to ask for to get `bpm`. A number as good as the detected tempo, its half or double keeps the beats that were heard. */
export function tempoChoice(bpm: number, detected: number): NotesOverrides["tempo"] {
  const near = (value: number) => Math.abs(bpm - value) < 0.06;
  return near(detected) ? null : near(detected / 2) ? "half" : near(detected * 2) ? "double" : bpm;
}

/** "92,5" → 92.5; null when it is not a possible tempo. */
export function readTempo(text: string): number | null {
  const bpm = Number(text.trim().replace(",", "."));
  return text.trim() && bpm >= TEMPO_MIN && bpm <= TEMPO_MAX ? bpm : null;
}

/** Chords edited by hand can only be kept while the beats stay where they are. */
export const movesBeats = (a: NotesOverrides, b: NotesOverrides) => a.tempo !== b.tempo || a.beats_per_bar !== b.beats_per_bar;

export const sameOverrides = (a: NotesOverrides, b: NotesOverrides) =>
  !movesBeats(a, b) && a.bar_shift === b.bar_shift && keyValue(a.key) === keyValue(b.key);

/** The value of a key in a list: "9 minor", or "" when it is found automatically. */
export const keyValue = (key: NotesOverrides["key"]) => (key ? `${key.tonic} ${key.mode}` : "");
export function readKey(value: string): NotesOverrides["key"] {
  const [tonic, mode] = value.split(" ");
  return mode ? { tonic: Number(tonic), mode: mode as "major" | "minor" } : null;
}

/** All keys from Do, named as the server names them. */
export const KEYS = (["major", "minor"] as const).flatMap((mode) =>
  t.fix.tonics[mode].map((name, tonic) => ({ value: keyValue({ tonic, mode }), label: `${name} ${t.fix.modes[mode]}` })),
);
