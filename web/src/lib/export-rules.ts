import type { BitDepth, ExportFormat, ExportLayout, ExportRequest, Stem } from "../api/types";
import { ancestorsOf } from "../audio/mix";

export const FORMATS: ExportFormat[] = ["wav", "flac", "aiff", "mp3", "m4a", "ogg"];
export const SAMPLE_RATES = [44100, 48000, 88200, 96000];
export const BITRATES = [128, 192, 256, 320];
export const LAYOUTS: ExportLayout[] = ["separate", "multichannel", "mixdown"];
/** The FLAC format itself stops at eight channels. */
const FLAC_MAX_CHANNELS = 8; // every stem is written as a pair, also from a mono source

export const isLossy = (format: ExportFormat) => format === "mp3" || format === "m4a" || format === "ogg";

export const bitDepthsFor = (format: ExportFormat): BitDepth[] =>
  isLossy(format) ? [] : format === "wav" ? ["16", "24", "32f"] : ["16", "24"];

export const sampleRateAllowed = (format: ExportFormat, rate: number) => format !== "mp3" || rate <= 48000;

export function formatAllowed(format: ExportFormat, layout: ExportLayout, stemCount: number): boolean {
  if (layout !== "multichannel") return true;
  if (format === "wav") return true;
  return format === "flac" && stemCount * 2 <= FLAC_MAX_CHANNELS;
}

export interface ExportChoice {
  layout: ExportLayout;
  format: ExportFormat;
  bitDepth: BitDepth;
  sampleRate: number | null;
  bitrate: number;
}

/** Moves a choice to the nearest valid one after the layout, format or stem count changed. */
export function normalize(choice: ExportChoice, stemCount: number): ExportChoice {
  const format = formatAllowed(choice.format, choice.layout, stemCount) ? choice.format : "wav";
  const depths = bitDepthsFor(format);
  return {
    ...choice,
    format,
    bitDepth: depths.length && !depths.includes(choice.bitDepth) ? "24" : choice.bitDepth,
    sampleRate: choice.sampleRate && !sampleRateAllowed(format, choice.sampleRate) ? null : choice.sampleRate,
  };
}

/**
 * Applies a click on one stem. In a multichannel file a stem and its parts, however deep, must not
 * both be present, that sound would be there twice; as separate files both are fine.
 */
export function toggleStem(stems: Stem[], selected: string[], name: string, on: boolean, layout: ExportLayout): string[] {
  const next = new Set(selected);
  if (on) next.add(name);
  else next.delete(name);
  if (on && layout === "multichannel")
    for (const other of selected)
      if (ancestorsOf(stems, other).includes(name) || ancestorsOf(stems, name).includes(other)) next.delete(other);
  return stems.map((s) => s.name).filter((n) => next.has(n)); // mixer order, whatever the order of clicks
}

/** Drops parts whose whole stem is selected too, when the layout cannot hold both. */
export function withoutDoubles(stems: Stem[], selected: string[], layout: ExportLayout): string[] {
  if (layout !== "multichannel") return selected;
  return selected.filter((n) => !ancestorsOf(stems, n).some((a) => selected.includes(a)));
}

/** `levels` are the mixer's effective levels in dB; only a mixdown uses them. */
export function buildRequest(choice: ExportChoice, selected: string[], levels: Record<string, number>, pitch = true): ExportRequest {
  const mixdown = choice.layout === "mixdown";
  const stems = mixdown ? Object.keys(levels).filter((name) => levels[name] !== -Infinity) : selected;
  return {
    stems,
    layout: choice.layout,
    format: choice.format,
    sample_rate: choice.sampleRate,
    ...(pitch ? {} : { pitch: false }),
    ...(isLossy(choice.format) ? { bitrate_kbps: choice.bitrate } : { bit_depth: choice.bitDepth }),
    ...(mixdown ? { gains_db: Object.fromEntries(stems.map((name) => [name, levels[name]!])) } : {}),
  };
}
