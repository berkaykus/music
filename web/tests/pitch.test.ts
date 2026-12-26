import { describe, expect, it } from "vitest";
import type { Stem } from "../src/api/types";
import { buildRequest } from "../src/lib/export-rules";
import {
  NEUTRAL_PITCH,
  describePitch,
  formFrom,
  isUnchanged,
  pitchOf,
  pitchSettings,
  pitchText,
  samePitch,
  songPitch,
  type PitchForm,
} from "../src/lib/pitch";

const stem = (name: string, parent: string | null = null, silent = false): Stem => ({
  name, label: name.toUpperCase(), parent, peak: 0.5, rms_db: -20, silent, color: "#fff",
});
const STEMS = [
  stem("vocals"), stem("drums"), stem("bass"), stem("other"),
  stem("lead_vocals", "vocals"), stem("backing_vocals", "vocals"),
  stem("kick", "drums"), stem("snare", "drums"),
  stem("wind", "other"), stem("other_rest", "other"), stem("sax", "wind"), stem("wind_rest", "wind"),
];
const form = (patch: Partial<PitchForm>): PitchForm => ({ ...NEUTRAL_PITCH, ...patch });
const values = (patch: Partial<PitchForm>) => pitchSettings(STEMS, form(patch)).semitones;

describe("pitch map", () => {
  it("gives the song value to every stem except the drums and their parts", () => {
    const map = values({ steps: 2 });
    expect(Object.keys(map).sort()).toEqual(STEMS.map((s) => s.name).filter((n) => !["drums", "kick", "snare"].includes(n)).sort());
    expect(new Set(Object.values(map))).toEqual(new Set([2]));
  });

  it("includes the drums on request", () => {
    expect(values({ steps: -3, drums: true })).toEqual(Object.fromEntries(STEMS.map((s) => [s.name, -3])));
  });

  it("adds cents and stays within an octave", () => {
    expect(values({ steps: 1, cents: -25 }).bass).toBe(0.75);
    expect(songPitch(form({ steps: 12, cents: 50 }))).toBe(12);
    expect(songPitch(form({ steps: -12, cents: -50 }))).toBe(-12);
  });

  it("lets a stem's own value override the song, zero included", () => {
    const map = values({ steps: 2, own: { bass: -5, other_rest: 0 } });
    expect(map.bass).toBe(-5);
    expect(map).not.toHaveProperty("other_rest");
    expect(map.other).toBe(2);
  });

  it("passes a parent's own value to its parts, to any depth, unless they have one", () => {
    const map = values({ steps: 2, own: { other: 4, wind_rest: 1, vocals: 0 } });
    expect([map.other, map.wind, map.sax, map.wind_rest]).toEqual([4, 4, 4, 1]);
    expect(map).not.toHaveProperty("lead_vocals");
    expect(values({ steps: 2, own: { drums: 3 } })).toMatchObject({ drums: 3, kick: 3, snare: 3 });
    expect(values({ steps: 2, own: { kick: 3 } })).not.toHaveProperty("snare");
  });

  it("says where a value comes from", () => {
    const f = form({ steps: 2, own: { other: 4 } });
    const from = (name: string) => pitchOf(STEMS, f, name).from;
    expect([from("other"), from("sax"), from("bass"), from("kick")]).toEqual(["own", "parent", "song", "drums"]);
    expect(pitchOf(STEMS, f, "other", true)).toEqual({ value: 2, from: "song" });
  });

  it("is empty after a reset", () => {
    expect(values({})).toEqual({});
    expect(isUnchanged(pitchSettings(STEMS, NEUTRAL_PITCH))).toBe(true);
  });
});

describe("restoring the form", () => {
  it.each<Partial<PitchForm>>([
    {},
    { voice: false },
    { steps: 2 },
    { steps: -5, cents: 30, drums: true },
    { steps: 0, cents: 50 },
    { steps: 0, cents: -50 },
    { steps: 3, cents: -20 },
    { steps: 2, own: { bass: 0 } },
    { steps: 2, own: { other: 4, wind_rest: 1 } },
    { own: { vocals: 3 } },
    { steps: 1, own: { kick: -2 } },
  ])("gives the same values back: %o", (patch) => {
    const settings = pitchSettings(STEMS, form(patch));
    expect(samePitch(pitchSettings(STEMS, formFrom(STEMS, settings)), settings)).toBe(true);
  });

  it("recognises the song value, the drums choice and own values", () => {
    const f = form({ steps: 2, cents: 10, own: { bass: -1 } });
    expect(formFrom(STEMS, pitchSettings(STEMS, f))).toEqual(f);
    const all = form({ steps: 2, drums: true, voice: false });
    expect(formFrom(STEMS, pitchSettings(STEMS, all))).toEqual(all);
  });
});

describe("texts", () => {
  it("describes the setting in one line", () => {
    const text = (patch: Partial<PitchForm>, stems = STEMS) => describePitch(stems, pitchSettings(stems, form(patch)));
    expect(text({})).toBe("");
    expect(text({ steps: 2 })).toBe("+2 yarım ton, davullar hariç");
    expect(text({ steps: 2, drums: true })).toBe("+2 yarım ton");
    expect(text({ steps: -1, cents: -50, own: { bass: 3 } })).toBe("−1,5 yarım ton, davullar hariç; BASS +3");
    expect(text({ own: { vocals: 3 } })).toBe("VOCALS +3 yarım ton");
    expect(text({ steps: 2 }, [stem("vocals"), stem("bass")])).toBe("+2 yarım ton");
  });

  it("formats values", () => {
    expect([0, 2, -1.25].map(pitchText)).toEqual(["0", "+2", "−1,25"]);
  });
});

it("exports without the change only when asked", () => {
  const choice = { layout: "separate", format: "wav", bitDepth: "24", sampleRate: null, bitrate: 320 } as const;
  expect(buildRequest(choice, ["bass"], {})).not.toHaveProperty("pitch");
  expect(buildRequest(choice, ["bass"], {}, false).pitch).toBe(false);
});
