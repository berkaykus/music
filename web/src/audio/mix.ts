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
export const childrenOf = (stems: Stem[], name: string) => stems.filter((s) => s.parent === name);
export const rootsOf = (stems: Stem[]) => stems.filter((s) => !s.parent || !stems.some((p) => p.name === s.parent));

/**
 * What each stem contributes, in dB (-Infinity = not heard).
 *
 * A stem and its children never sound together. "Whole" plays the stem; "split" plays the children
 * and turns the stem's own strip into their group fader, mute and solo.
 */
export function mixLevels(stems: Stem[], mix: MixState): Record<string, number> {
  const roots = rootsOf(stems);
  const groups = roots.map((root) => {
    const children = childrenOf(stems, root.name);
    return { root, children: children.length > 0 && stripOf(mix, root.name).split ? children : [] };
  });
  const solo = (s: Stem) => stripOf(mix, s.name).solo;
  const anySolo = groups.some((g) => solo(g.root) || g.children.some(solo));

  const levels: Record<string, number> = Object.fromEntries(stems.map((s) => [s.name, -Infinity]));
  for (const { root, children } of groups) {
    const bus = stripOf(mix, root.name);
    const childSolo = children.some(solo);
    if (bus.mute || (anySolo && !bus.solo && !childSolo)) continue;
    if (children.length === 0) levels[root.name] = bus.level;
    for (const child of children) {
      const strip = stripOf(mix, child.name);
      if (!strip.mute && (!childSolo || strip.solo)) levels[child.name] = round(bus.level + strip.level);
    }
  }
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
