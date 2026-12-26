import type { MixState, StripState } from "../audio/mix";

const key = (jobId: string) => `stemlab.mix.${jobId}`;

/** Mixer settings survive a reload. Storage may be unavailable; the mixer then starts neutral. */
export function loadMix(jobId: string): MixState {
  try {
    const saved = JSON.parse(localStorage.getItem(key(jobId)) ?? "{}") as Record<string, StripState & { level: number | null }>;
    // JSON has no -Infinity: a fader that is fully down is stored as null.
    return Object.fromEntries(Object.entries(saved).map(([name, s]) => [name, { ...s, level: s.level ?? -Infinity }]));
  } catch {
    return {};
  }
}

export function saveMix(jobId: string, mix: MixState) {
  try {
    localStorage.setItem(key(jobId), JSON.stringify(mix));
  } catch {
    // not essential
  }
}

export function forgetMix(jobId: string) {
  try {
    localStorage.removeItem(key(jobId));
  } catch {
    // not essential
  }
}
