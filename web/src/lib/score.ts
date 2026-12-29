import type { NoteFile, NotePart, NotesSummary } from "../api/types";

/** Box of one measure inside its system, in pixels. */
export interface Bar {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One line of the score. */
export interface System {
  svg: string;
  width: number;
  height: number;
  /** Position of its first measure in the piece, from 0. */
  first: number;
  bars: Bar[];
}

/** Seeking lands on a whole sample, which can be a hair before the measure. */
const TOLERANCE = 0.01;

/** Measure sounding at `time`; -1 before the first one or when the times are not known. */
export function measureAt(starts: number[], time: number): number {
  let low = 0;
  let high = starts.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (starts[middle]! <= time + TOLERANCE) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/** Measure of the piece under a horizontal position in a system. Outside, the nearest one. */
export function barUnder(system: System, x: number): number {
  const after = system.bars.findIndex((bar) => x < bar.x + bar.width);
  return system.first + (after === -1 ? system.bars.length - 1 : after);
}

export const systemOf = (systems: System[], measure: number) =>
  systems.findIndex((s) => measure >= s.first && measure < s.first + s.bars.length);

const ZOOMS = [50, 65, 80, 100, 120, 140, 170, 200];

/** Next zoom step in per cent; the same value at the end of the range. */
export function zoomStep(zoom: number, by: 1 | -1): number {
  const next = by > 0 ? ZOOMS.find((z) => z > zoom) : ZOOMS.filter((z) => z < zoom).at(-1);
  return next ?? zoom;
}

/** Parts that can be shown as a score: something was written for them. */
export function sheetParts(s: NotesSummary): { part: NotePart; file: NoteFile }[] {
  return s.parts.flatMap(({ name, count }) => {
    const file = s.files.find((f) => f.part === name && f.kind === "musicxml");
    return file && count > 0 ? [{ part: name, file }] : [];
  });
}
