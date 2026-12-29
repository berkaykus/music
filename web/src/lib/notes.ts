import type { NoteFile, NotePart, NotesOptions, NotesSummary, Stem } from "../api/types";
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
  const tempoNotes = [
    ...(s.tempo_steady ? [] : [t.notes.average]),
    ...(s.tempo_alternative === null ? [] : [t.notes.otherTempo(decimal(s.tempo_alternative))]),
  ];
  const others = s.alternatives.slice(0, OTHER_KEYS).map((k) => k.name).join(", ");
  return [
    { label: t.notes.key, value: s.key.name, note: others && t.notes.otherKeys(others) },
    { label: t.notes.tempo, value: t.notes.bpm(decimal(s.tempo)), note: tempoNotes.join("; ") },
    { label: t.notes.meter, value: s.meter, note: s.meter_is_guess ? t.notes.meterGuess : "" },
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
