import { describe, expect, it } from "vitest";
import type { Stem } from "../src/api/types";
import { NEUTRAL, dbToFader, faderToDb, mixLevels, type MixState } from "../src/audio/mix";
import { buildRequest, normalize, toggleStem, withoutDoubles, type ExportChoice } from "../src/lib/export-rules";

const stem = (name: string, parent: string | null = null): Stem => ({ name, parent, label: name, peak: 1, rms_db: -20, silent: false, color: "#fff" });
const stems = [stem("vocals"), stem("drums"), stem("kick", "drums"), stem("snare", "drums"), stem("bass")];
const heard = (mix: MixState) => Object.entries(mixLevels(stems, mix)).filter(([, l]) => l !== -Infinity).map(([n]) => n);

describe("mixLevels", () => {
  it("never plays a stem together with its parts", () => {
    expect(heard({})).toEqual(["vocals", "drums", "bass"]);
    expect(heard({ drums: { ...NEUTRAL, split: true } })).toEqual(["vocals", "kick", "snare", "bass"]);
  });
  it("uses the parent strip as a group when split", () => {
    const drums = { ...NEUTRAL, split: true };
    expect(mixLevels(stems, { drums: { ...drums, level: -6 }, kick: { ...NEUTRAL, level: -3 } }).kick).toBe(-9);
    expect(heard({ drums: { ...drums, mute: true } })).toEqual(["vocals", "bass"]);
    expect(heard({ drums: { ...drums, solo: true } })).toEqual(["kick", "snare"]);
    expect(heard({ drums: { ...drums, solo: true }, kick: { ...NEUTRAL, solo: true } })).toEqual(["kick"]);
  });
  it("ignores solo and mute on hidden parts", () => {
    expect(heard({ kick: { ...NEUTRAL, solo: true, mute: true } })).toEqual(["vocals", "drums", "bass"]);
  });
  it("mute wins over solo", () => {
    expect(heard({ bass: { ...NEUTRAL, solo: true, mute: true } })).toEqual([]);
  });
});

describe("fader", () => {
  it("round-trips and hits its marks", () => {
    expect([0, 25, 75, 100].map(faderToDb)).toEqual([-Infinity, -24, 0, 6]);
    for (let p = 0; p <= 100; p++) expect(Math.round(dbToFader(faderToDb(p)))).toBe(p);
  });
});

describe("export", () => {
  const choice: ExportChoice = { layout: "separate", format: "wav", bitDepth: "32f", sampleRate: 96000, bitrate: 320 };
  it("replaces invalid combinations", () => {
    expect(normalize({ ...choice, format: "flac" }, 2, 2).bitDepth).toBe("24");
    expect(normalize({ ...choice, format: "mp3" }, 2, 2).sampleRate).toBeNull();
    expect(normalize({ ...choice, layout: "multichannel", format: "flac" }, 5, 2).format).toBe("wav");
    expect(normalize({ ...choice, layout: "multichannel", format: "flac" }, 4, 2).format).toBe("flac");
    expect(normalize({ ...choice, layout: "multichannel", format: "flac" }, 8, 1).format).toBe("flac");
    expect(normalize({ ...choice, layout: "multichannel", format: "aiff" }, 1, 2).format).toBe("wav");
  });
  it("sends mixer levels only for a mixdown and leaves unheard stems out", () => {
    const levels = mixLevels(stems, { bass: { ...NEUTRAL, mute: true }, vocals: { ...NEUTRAL, level: -3 } });
    expect(buildRequest({ ...choice, layout: "mixdown", format: "mp3" }, [], levels)).toEqual({
      stems: ["vocals", "drums"], layout: "mixdown", format: "mp3", sample_rate: 96000, bitrate_kbps: 320, gains_db: { vocals: -3, drums: 0 },
    });
    expect(buildRequest(choice, ["bass"], levels)).toEqual({ stems: ["bass"], layout: "separate", format: "wav", sample_rate: 96000, bit_depth: "32f" });
  });
  it("keeps a stem and its parts apart in a multichannel file", () => {
    expect(toggleStem(stems, ["drums", "bass"], "kick", true, "multichannel")).toEqual(["kick", "bass"]);
    expect(toggleStem(stems, ["kick", "snare", "bass"], "drums", true, "multichannel")).toEqual(["drums", "bass"]);
    expect(toggleStem(stems, ["bass", "drums"], "kick", true, "separate")).toEqual(["drums", "kick", "bass"]);
    expect(withoutDoubles(stems, ["drums", "kick", "bass"], "multichannel")).toEqual(["drums", "bass"]);
  });
});
