import { describe, expect, it } from "vitest";
import type { Stem } from "../src/api/types";
import { NEUTRAL, ancestorsOf, dbToFader, faderToDb, mixLevels, partsOf, rootsOf, treeRows, type MixState } from "../src/audio/mix";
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

// Engine order: main stems first, parts after them. wind is a part of other and has its own parts.
const nested = [
  stem("vocals"), stem("other"), stem("bass"),
  stem("wind", "other"), stem("keys", "other"), stem("other_rest", "other"), stem("sax", "wind"), stem("wind_rest", "wind"),
];
const on = { ...NEUTRAL, split: true };
const open = { other: on, wind: on };
const heardNested = (mix: MixState) => Object.entries(mixLevels(nested, mix)).filter(([, l]) => l !== -Infinity).map(([n]) => n).sort();

describe("stem tree", () => {
  it("lists every part after its stem, with its depth", () => {
    expect(treeRows(nested).map((r) => `${r.depth}${r.stem.name}`)).toEqual([
      "0vocals", "0other", "1wind", "2sax", "2wind_rest", "1keys", "1other_rest", "0bass",
    ]);
    expect(treeRows(nested, (s) => s.name === "other").map((r) => r.stem.name)).toEqual(["vocals", "other", "wind", "keys", "other_rest", "bass"]);
    expect(ancestorsOf(nested, "sax")).toEqual(["wind", "other"]);
  });
  it("treats a part whose stem is missing as a main stem", () => {
    expect(rootsOf([stem("vocals"), stem("sax", "wind")]).map((s) => s.name)).toEqual(["vocals", "sax"]);
  });
  it("finds the finest non-empty stems", () => {
    expect(partsOf(nested).map((s) => s.name)).toEqual(["vocals", "bass", "keys", "other_rest", "sax", "wind_rest"]);
    expect(partsOf(nested.map((s) => ({ ...s, silent: s.name === "keys" || s.name === "vocals" }))).map((s) => s.name)).toEqual(["bass", "other_rest", "sax", "wind_rest"]);
  });
});

describe("mixLevels with parts of parts", () => {
  it("plays each sound once at every state of the tree", () => {
    expect(heardNested({})).toEqual(["bass", "other", "vocals"]);
    expect(heardNested({ wind: on })).toEqual(["bass", "other", "vocals"]); // hidden below a whole stem
    expect(heardNested({ other: on })).toEqual(["bass", "keys", "other_rest", "vocals", "wind"]);
    expect(heardNested(open)).toEqual(["bass", "keys", "other_rest", "sax", "vocals", "wind_rest"]);
  });
  it("adds the faders of all levels and mutes the whole branch", () => {
    expect(mixLevels(nested, { other: { ...on, level: -6 }, wind: { ...on, level: -2 }, sax: { ...NEUTRAL, level: 1 } }).sax).toBe(-7);
    expect(heardNested({ ...open, other: { ...on, mute: true } })).toEqual(["bass", "vocals"]);
    expect(heardNested({ ...open, wind: { ...on, mute: true } })).toEqual(["bass", "keys", "other_rest", "vocals"]);
  });
  it("solo works across levels", () => {
    const solo = { ...NEUTRAL, solo: true };
    expect(heardNested({ ...open, sax: solo })).toEqual(["sax"]);
    expect(heardNested({ ...open, sax: solo, bass: solo })).toEqual(["bass", "sax"]);
    expect(heardNested({ ...open, wind: { ...on, solo: true } })).toEqual(["sax", "wind_rest"]);
    expect(heardNested({ ...open, other: { ...on, solo: true } })).toEqual(["keys", "other_rest", "sax", "wind_rest"]);
    expect(heardNested({ other: on, sax: solo })).toEqual(["bass", "keys", "other_rest", "vocals", "wind"]); // not shown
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
    expect(normalize({ ...choice, format: "flac" }, 2).bitDepth).toBe("24");
    expect(normalize({ ...choice, format: "mp3" }, 2).sampleRate).toBeNull();
    expect(normalize({ ...choice, layout: "multichannel", format: "flac" }, 5).format).toBe("wav");
    expect(normalize({ ...choice, layout: "multichannel", format: "flac" }, 4).format).toBe("flac");
    expect(normalize({ ...choice, layout: "multichannel", format: "aiff" }, 1).format).toBe("wav");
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
  it("applies the same rule across several levels", () => {
    const toggle = (selected: string[], name: string) => toggleStem(nested, selected, name, true, "multichannel").sort();
    expect(toggle(["other", "bass"], "sax")).toEqual(["bass", "sax"]);
    expect(toggle(["sax", "keys", "bass"], "other")).toEqual(["bass", "other"]);
    expect(toggle(["sax", "wind_rest", "keys"], "wind")).toEqual(["keys", "wind"]);
    expect(withoutDoubles(nested, ["other", "sax", "bass"], "multichannel")).toEqual(["other", "bass"]);
    expect(withoutDoubles(nested, ["other", "sax"], "separate")).toEqual(["other", "sax"]);
  });
});
