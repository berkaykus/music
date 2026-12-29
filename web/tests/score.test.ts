import { describe, expect, it } from "vitest";
import { notesSummary, notesXml } from "../mock/notes.ts";
import { barUnder, measureAt, sheetParts, systemOf, zoomStep, type System } from "../src/lib/score";

const system = (first: number, widths: number[]): System => {
  let x = 10;
  const bars = widths.map((width) => ({ x: (x += width) - width, y: 0, width, height: 50 }));
  return { svg: "", width: x, height: 50, first, bars };
};

describe("measure at a time", () => {
  const starts = [-0.135, 0.676, 3.919, 7.162]; // a pick-up that begins before the recording

  it("is the last one that has begun", () => {
    expect([0, 0.6, 0.676, 3.9, 5, 7.162, 99].map((at) => measureAt(starts, at))).toEqual([0, 0, 1, 1, 2, 3, 3]);
  });

  it("belongs to the measure that was just sought, rounding included", () => {
    for (const rate of [44100, 48000]) {
      for (const [i, start] of starts.entries()) {
        if (start > 0) expect(measureAt(starts, Math.floor(start * rate) / rate)).toBe(i);
      }
    }
  });

  it("is none before the first and without times", () => {
    expect(measureAt([2, 4], 1)).toBe(-1);
    expect(measureAt([], 10)).toBe(-1);
  });
});

describe("places in the score", () => {
  const systems = [system(0, [100, 50]), system(2, [80, 80, 80])];

  it("finds the measure under the pointer", () => {
    expect([0, 109, 110, 159, 400].map((x) => barUnder(systems[0]!, x))).toEqual([0, 0, 1, 1, 1]);
    expect(barUnder(systems[1]!, 100)).toBe(3);
  });

  it("finds the line of a measure", () => {
    expect([-1, 0, 1, 2, 4, 5].map((m) => systemOf(systems, m))).toEqual([-1, 0, 0, 1, 1, -1]);
  });
});

it("zooms in steps and stops at the ends", () => {
  expect([zoomStep(100, 1), zoomStep(100, -1), zoomStep(200, 1), zoomStep(50, -1)]).toEqual([120, 80, 200, 50]);
});

describe("parts", () => {
  it("leaves out a part without notes", () => {
    const summary = notesSummary("şarkı");
    expect(sheetParts(summary).map(({ part, file }) => [part, file.name])).toEqual([
      ["bas", "şarkı - bas.musicxml"], ["vokal", "şarkı - vokal.musicxml"], ["davul", "şarkı - davul.musicxml"],
      ["gitar", "şarkı - gitar.musicxml"], ["piyano", "şarkı - piyano.musicxml"],
    ]);
    summary.parts[1]!.count = 0;
    expect(sheetParts(summary).map(({ part }) => part)).toEqual(["bas", "davul", "gitar", "piyano"]);
  });

  it("the mock writes full measures, one per start time", () => {
    for (const { name: part } of notesSummary("a & b").parts) {
      const measures = notesXml("a & b", part).match(/<measure .*?<\/measure>/gs)!;
      expect(measures).toHaveLength(notesSummary("").measure_starts.length);
      for (const measure of measures) {
        const notes = measure.match(/<note>.*?<\/note>/gs)!.filter((n) => !n.includes("<chord/>"));
        const staves = part === "piyano" ? 2 : 1;
        expect(measure.split("<backup>")).toHaveLength(staves);
        expect(notes.reduce((sum, n) => sum + Number(/<duration>(\d+)/.exec(n)![1]), 0)).toBe(16 * staves);
      }
    }
  });
});
