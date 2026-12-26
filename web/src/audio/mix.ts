import type { Stem } from "../api/types";

export const FADER_MAX_DB = 6;
export const FADER_MIN_DB = -60;

export interface StripState {
  /** dB; -Infinity when the fader is fully down. */
  level: number;
  mute: boolean;
  solo: boolean;
  /** Only meaningful for a stem with children: play the children instead of the stem itself. */
  split: boolean;
}

export type MixState = Record<string, StripState>;

export const NEUTRAL: StripState = { level: 0, mute: false, solo: false, split: false };

export const stripOf = (mix: MixState, name: string): StripState => mix[name] ?? NEUTRAL;

// ---- stem tree: a stem may have parts, a part may have parts of its own, to any depth ----

export const childrenOf = (stems: Stem[], name: string) => stems.filter((s) => s.parent === name && s.name !== name);

/** Names of the stems this one is a part of, nearest first. Stops at a parent the job does not have. */
export function ancestorsOf(stems: Stem[], name: string): string[] {
  const chain: string[] = [];
  let parent = stems.find((s) => s.name === name)?.parent;
  while (parent && parent !== name && !chain.includes(parent)) {
    const found = stems.find((s) => s.name === parent);
    if (!found) break;
    chain.push(found.name);
    parent = found.parent;
  }
  return chain;
}

export const rootsOf = (stems: Stem[]) => stems.filter((s) => ancestorsOf(stems, s.name).length === 0);

export interface TreeRow {
  stem: Stem;
  /** 0 for a main stem. */
  depth: number;
}

/** Every stem right after the one it is a part of; the parts of a stem are left out when `open` says so. */
export function treeRows(stems: Stem[], open: (stem: Stem) => boolean = () => true): TreeRow[] {
  const visit = (level: Stem[], depth: number): TreeRow[] =>
    level.flatMap((stem) => [
      { stem, depth },
      ...(open(stem) ? visit(childrenOf(stems, stem.name), depth + 1) : []),
    ]);
  return visit(rootsOf(stems), 0);
}

/** The finest non-empty stems; together they hold every sound exactly once. */
export const partsOf = (stems: Stem[]) =>
  stems.filter((s) => !s.silent && !childrenOf(stems, s.name).some((c) => !c.silent));

/**
 * What each stem contributes, in dB (-Infinity = not heard).
 *
 * A stem and its parts never sound together. "Whole" plays the stem; "split" plays its parts
 * and turns the stem's own strip into their group fader, mute and solo. A part can be split again.
 */
export function mixLevels(stems: Stem[], mix: MixState): Record<string, number> {
  const levels: Record<string, number> = Object.fromEntries(stems.map((s) => [s.name, -Infinity]));
  /** Parts in use: solo and mute of parts that are not shown have no effect. */
  const partsInUse = (s: Stem) => (stripOf(mix, s.name).split ? childrenOf(stems, s.name) : []);
  const hasSolo = (s: Stem): boolean => stripOf(mix, s.name).solo || partsInUse(s).some(hasSolo);
  const play = (level: Stem[], bus: number) => {
    const anySolo = level.some(hasSolo);
    for (const stem of level) {
      const strip = stripOf(mix, stem.name);
      if (strip.mute || (anySolo && !hasSolo(stem))) continue;
      const parts = partsInUse(stem);
      const sum = round(bus + strip.level);
      if (parts.length) play(parts, sum);
      else levels[stem.name] = sum;
    }
  };
  play(rootsOf(stems), 0);
  return levels;
}

export const dbToGain = (db: number) => (db === -Infinity ? 0 : 10 ** (db / 20));

/** Fader travel 0..100 → dB. 0 dB sits at 75; the lower part is coarser, like a console fader. */
export function faderToDb(position: number): number {
  if (position <= 0) return -Infinity;
  if (position >= 75) return round(((position - 75) / 25) * FADER_MAX_DB);
  if (position >= 25) return round(((position - 75) / 50) * 24);
  return round(-24 + ((position - 25) / 25) * (-24 - FADER_MIN_DB));
}

export function dbToFader(db: number): number {
  if (db < FADER_MIN_DB) return 0;
  if (db >= 0) return 75 + (Math.min(db, FADER_MAX_DB) / FADER_MAX_DB) * 25;
  if (db >= -24) return 75 + (db / 24) * 50;
  return 25 + ((db + 24) / (-24 - FADER_MIN_DB)) * 25;
}

const round = (db: number) => Math.round(db * 10) / 10 + 0;
