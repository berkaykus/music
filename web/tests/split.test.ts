import { describe, expect, it } from "vitest";
import type { Preset } from "../src/api/types";
import { DEFAULT_SPLIT, jobOptions, parseSplit } from "../src/lib/split-choice";
import { jobStages } from "../src/lib/stages";

const preset = (over: Partial<Preset> = {}): Preset => ({
  id: "balanced", label: "", description: "", stems: [], models: [], relative_speed: 1,
  supports_drum_split: true, supports_vocal_split: true, supports_other_split: true, ...over,
});
const none = { auto_split: false, split_drums: false, split_vocals: false, split_other: false };

describe("split choice", () => {
  it("is automatic unless a manual choice was saved", () => {
    for (const text of [null, "", "{", "5", "[]", '{"mode":"x","drums":"yes"}']) expect(parseSplit(text)).toEqual(DEFAULT_SPLIT);
    expect(parseSplit('{"mode":"manual","drums":true}')).toEqual({ mode: "manual", drums: true, vocals: false, other: false });
  });
  it("sends only what the mode and the preset allow", () => {
    const all = { mode: "manual", drums: true, vocals: true, other: true } as const;
    expect(jobOptions(preset(), DEFAULT_SPLIT)).toEqual({ preset: "balanced", ...none, auto_split: true });
    expect(jobOptions(preset(), { ...all, mode: "auto" })).toEqual({ preset: "balanced", ...none, auto_split: true, split_drums: true });
    expect(jobOptions(preset({ supports_drum_split: false }), { ...all, mode: "auto" })).toEqual({ preset: "balanced", ...none, auto_split: true });
    expect(jobOptions(preset({ supports_other_split: false }), all)).toEqual({ preset: "balanced", ...none, split_drums: true, split_vocals: true });
    const plain = preset({ supports_drum_split: false, supports_vocal_split: false, supports_other_split: false });
    expect(jobOptions(plain, DEFAULT_SPLIT)).toEqual({ preset: "balanced", ...none });
  });
});

describe("progress steps", () => {
  const at = (stage: string, options: object, progress = 0.5) => {
    const { stages, reached } = jobStages({ stage, progress, options: { preset: "x", ...none, ...options } });
    return `${stages.join(" ")} > ${stages[reached]}`;
  };
  it("shares one step when splitting is automatic", () => {
    expect(at("split_other", { auto_split: true })).toBe("decode separate split finalize > split");
    expect(at("finalize", { auto_split: true })).toBe("decode separate split finalize > separate");
    expect(at("finalize", { auto_split: true }, 0.98)).toBe("decode separate split finalize > finalize");
  });
  it("names the chosen splits", () => {
    expect(at("split_other", { split_other: true })).toBe("decode separate split_other finalize > split_other");
    expect(at("finalize", {}, 0.5)).toBe("decode separate finalize > finalize");
  });
});
