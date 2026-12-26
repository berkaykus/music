import type { PitchSettings, Stem } from "../api/types";
import { ancestorsOf, treeRows } from "../audio/mix";
import { LOCALE, t } from "../strings";

export const MAX_SEMITONES = 12;
export const MAX_CENTS = 50;
const DRUMS = "drums";

/** What the user sets. The server only receives the resulting value of every stem. */
export interface PitchForm {
  /** The song value: whole semitones plus cents. */
  steps: number;
  cents: number;
  /** The song value also applies to the drums and their parts. */
  drums: boolean;
  /** Keep the voice colour of the vocals. */
  voice: boolean;
  /** Stems with a value of their own, in semitones; 0 is a value too. */
  own: Record<string, number>;
}

export const NEUTRAL_PITCH: PitchForm = { steps: 0, cents: 0, drums: false, voice: true, own: {} };

const tidy = (semitones: number) => Math.round(semitones * 100) / 100 + 0;
export const clampPitch = (semitones: number) => tidy(Math.max(-MAX_SEMITONES, Math.min(MAX_SEMITONES, semitones)));

/** The whole song's value in semitones. */
export const songPitch = (form: PitchForm) => clampPitch(form.steps + form.cents / 100);

const isDrum = (stems: Stem[], name: string) => name === DRUMS || ancestorsOf(stems, name).includes(DRUMS);

export type PitchSource = "own" | "parent" | "song" | "drums";

/** Value of one stem and where it comes from: its own, the nearest stem above it with an own value, or the song. */
export function pitchOf(stems: Stem[], form: PitchForm, name: string, ignoreOwn = false): { value: number; from: PitchSource } {
  const own = ignoreOwn ? undefined : form.own[name];
  if (own !== undefined) return { value: own, from: "own" };
  const parent = ancestorsOf(stems, name).find((a) => form.own[a] !== undefined);
  if (parent) return { value: form.own[parent]!, from: "parent" };
  if (!form.drums && isDrum(stems, name)) return { value: 0, from: "drums" };
  return { value: songPitch(form), from: "song" };
}

export function pitchSettings(stems: Stem[], form: PitchForm): PitchSettings {
  const values = stems.map((s) => [s.name, pitchOf(stems, form, s.name).value] as const);
  return { semitones: Object.fromEntries(values.filter(([, v]) => v !== 0)), preserve_voice: form.voice };
}

export function samePitch(a: PitchSettings, b: PitchSettings): boolean {
  const names = new Set([...Object.keys(a.semitones), ...Object.keys(b.semitones)]);
  return a.preserve_voice === b.preserve_voice && [...names].every((n) => (a.semitones[n] ?? 0) === (b.semitones[n] ?? 0));
}

export const isUnchanged = (settings: PitchSettings) => Object.values(settings.semitones).every((v) => v === 0);

/**
 * The form that gives these values, with as few own values as possible. The server keeps only the
 * values, so an own value that equals the song's comes back as "song value": the sound is the same.
 */
export function formFrom(stems: Stem[], settings: PitchSettings): PitchForm {
  const target = (name: string) => settings.semitones[name] ?? 0;
  const songs = [...new Set([0, ...stems.map((s) => target(s.name))])];
  let best: PitchForm | null = null;
  for (const song of songs)
    for (const drums of [false, true]) {
      // 0.5 reads as 0 semitones + 50 cents, 0.51 as 1 semitone − 49 cents.
      const steps = Math.sign(song) * Math.ceil(tidy(Math.abs(song) - 0.5)) + 0;
      const form: PitchForm = { steps, cents: Math.round((song - steps) * 100) + 0, drums, voice: settings.preserve_voice, own: {} };
      for (const { stem } of treeRows(stems)) // a stem comes before its parts
        if (pitchOf(stems, form, stem.name).value !== target(stem.name)) form.own[stem.name] = target(stem.name);
      if (!best || Object.keys(form.own).length < Object.keys(best.own).length) best = form;
    }
  return best!;
}

const format = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 2 });
/** 2 → "+2", -1.5 → "−1,5". */
export const pitchText = (semitones: number) =>
  (semitones > 0 ? "+" : semitones < 0 ? "−" : "") + format.format(Math.abs(semitones));

/** One line: "+2 yarım ton, davullar hariç; Bas −1". Empty when nothing is changed. */
export function describePitch(stems: Stem[], settings: PitchSettings): string {
  if (isUnchanged(settings)) return "";
  const form = formFrom(stems, settings);
  const song = songPitch(form);
  const own = Object.entries(form.own).map(([name, v]) => `${stems.find((s) => s.name === name)?.label ?? name} ${pitchText(v)}`);
  if (!song) return `${own.join(", ")} ${t.pitch.unit}`;
  const without = !form.drums && form.own[DRUMS] === undefined && stems.some((s) => s.name === DRUMS && !s.silent);
  return [`${pitchText(song)} ${t.pitch.unit}${without ? `, ${t.pitch.noDrums}` : ""}`, ...(own.length ? [own.join(", ")] : [])].join("; ");
}
