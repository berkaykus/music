import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { indexMp3 } from "../src/audio/mp3";

/** Written to a real file: ffmpeg fills in the length tag by seeking back, which a pipe cannot do. */
const dir = mkdtempSync(join(tmpdir(), "stemlab-mp3-"));
afterAll(() => rmSync(dir, { recursive: true }));
const encode = (...args: string[]) => {
  const file = join(dir, "noise.mp3");
  spawnSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "lavfi", "-i", "anoisesrc=d=3:a=0.3:r=48000", ...args, file]);
  return new Uint8Array(readFileSync(file));
};

describe.skipIf(spawnSync("ffmpeg", ["-version"]).status !== 0)("indexMp3", () => {
  it.each([
    [44100, 2], [48000, 2], [44100, 1], [32000, 2],
  ])("finds the exact length at %i Hz, %i channels", (rate, channels) => {
    const index = indexMp3(encode("-ar", String(rate), "-ac", String(channels), "-b:a", "192k"))!;
    expect(index.sampleRate).toBe(rate);
    expect(index.length).toBe(rate * 3);
    expect(index.startSkip).toBe(1105);
  });
  it("reads variable bit rate files", () => {
    expect(indexMp3(encode("-ar", "44100", "-q:a", "4"))!.length).toBe(132300);
  });
  it("rejects other data", () => {
    expect(indexMp3(new Uint8Array(5000).fill(255))).toBeNull();
    expect(indexMp3(new TextEncoder().encode("RIFF....WAVEfmt "))).toBeNull();
  });
});
