import type { JobOptions, Preset } from "../api/types";

/** How stems are divided further: the program decides from the song, or the user ticks parts. */
export interface SplitChoice {
  mode: "auto" | "manual";
  vocals: boolean;
  drums: boolean;
  other: boolean;
}

export const DEFAULT_SPLIT: SplitChoice = { mode: "auto", vocals: false, drums: false, other: false };

const KEY = "stemlab.split";

/** The last choice is kept between sessions; anything unreadable falls back to automatic. */
export function loadSplit(): SplitChoice {
  try {
    return parseSplit(localStorage.getItem(KEY));
  } catch {
    return DEFAULT_SPLIT; // storage unavailable
  }
}

export function parseSplit(text: string | null): SplitChoice {
  try {
    const saved = JSON.parse(text ?? "null") as Partial<SplitChoice> | null;
    return {
      mode: saved?.mode === "manual" ? "manual" : "auto",
      vocals: saved?.vocals === true,
      drums: saved?.drums === true,
      other: saved?.other === true,
    };
  } catch {
    return DEFAULT_SPLIT;
  }
}

export function saveSplit(choice: SplitChoice) {
  try {
    localStorage.setItem(KEY, JSON.stringify(choice));
  } catch {
    // not essential
  }
}

export const canSplit = (preset: Preset) =>
  preset.supports_drum_split || preset.supports_vocal_split || preset.supports_other_split;

export function jobOptions(preset: Preset, choice: SplitChoice): JobOptions {
  const manual = choice.mode === "manual";
  return {
    preset: preset.id,
    auto_split: !manual && canSplit(preset),
    split_drums: manual && choice.drums && preset.supports_drum_split,
    split_vocals: manual && choice.vocals && preset.supports_vocal_split,
    split_other: manual && choice.other && preset.supports_other_split,
  };
}
