/** Deterministic little song for the mock API: every stem is generated, their sum is the "original". */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export const RATE = 44100;
const BEAT = 60 / 104;
const BAR = BEAT * 4;
const ROOTS = [45, 41, 48, 43]; // A F C G

const hz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 31 - 1;
  };
}

type Voice = (t: number, i: number) => number;

function note(out: Float32Array, start: number, length: number, level: number, voice: Voice) {
  const from = Math.round(start * RATE);
  const count = Math.min(Math.round(length * RATE), out.length - from);
  for (let i = 0; i < count; i++) {
    const t = i / RATE;
    const release = Math.min(1, (length - t) / 0.02);
    out[from + i]! += level * release * voice(t, i);
  }
}

const saw = (phase: number, harmonics: number) => {
  let v = 0;
  for (let h = 1; h <= harmonics; h++) v += Math.sin(phase * h) / h;
  return v * 0.6;
};

function hit(kind: string, out: Float32Array, at: number, level: number, rand: () => number) {
  let last = 0;
  const high = () => {
    const n = rand();
    const v = n - last;
    last = n;
    return v * 0.5;
  };
  const voices: Record<string, [number, Voice]> = {
    kick: [0.3, (t) => Math.sin(2 * Math.PI * (48 * t + 6 * (1 - Math.exp(-t * 32)))) * Math.exp(-t * 14)],
    snare: [0.22, (t) => (0.7 * high() + 0.5 * Math.sin(2 * Math.PI * 190 * t)) * Math.exp(-t * 20)],
    toms: [0.4, (t) => Math.sin(2 * Math.PI * (95 * t + 2 * (1 - Math.exp(-t * 20)))) * Math.exp(-t * 9)],
    hihat: [0.06, (t) => high() * Math.exp(-t * 70)],
    ride: [0.5, (t) => (high() * 0.5 + 0.3 * Math.sin(2 * Math.PI * 3300 * t)) * Math.exp(-t * 8)],
    crash: [1.8, (t) => high() * Math.exp(-t * 2.4)],
  };
  const [length, voice] = voices[kind]!;
  note(out, at, length, level, voice);
}

export function render(name: string, seconds: number): Float32Array {
  const out = new Float32Array(Math.round(seconds * RATE));
  const rand = rng(name.length * 7919 + name.charCodeAt(0));
  const bars = Math.ceil(seconds / BAR);
  const section = (bar: number) => bar / bars; // intro → verse → chorus → break → chorus
  for (let bar = 0; bar < bars; bar++) {
    const t0 = bar * BAR;
    const s = section(bar);
    const root = ROOTS[bar % 4]!;
    const loud = (s > 0.35 && s < 0.6) || s > 0.75;
    const sparse = s < 0.08 || (s >= 0.6 && s <= 0.68);
    switch (name) {
      case "kick":
        if (!sparse) for (const b of [0, 1.5, 2]) hit("kick", out, t0 + b * BEAT, 0.6, rand);
        break;
      case "snare":
        if (!sparse) for (const b of [1, 3]) hit("snare", out, t0 + b * BEAT, loud ? 0.5 : 0.36, rand);
        break;
      case "toms":
        if (bar % 8 === 7) for (const b of [2, 2.5, 3, 3.5]) hit("toms", out, t0 + b * BEAT, 0.45, rand);
        break;
      case "hihat":
        if (s > 0.04) for (let b = 0; b < 4; b += 0.5) hit("hihat", out, t0 + b * BEAT, b % 1 ? 0.12 : 0.2, rand);
        break;
      case "ride":
        if (loud) for (let b = 0; b < 4; b++) hit("ride", out, t0 + b * BEAT, 0.12, rand);
        break;
      case "crash":
        if (bar % 8 === 0 && s > 0.08) hit("crash", out, t0, 0.3, rand);
        break;
      case "bass":
        if (s > 0.06)
          for (const [b, n] of [[0, 0], [1, 0], [2, 7], [3, 12]] as const)
            note(out, t0 + b * BEAT, BEAT * 0.85, 0.3, (t) => saw(2 * Math.PI * hz(root - 12 + n) * t, 4) * Math.exp(-t * 1.5));
        break;
      case "guitar":
        for (let b = 0; b < 8; b++) {
          const f = hz(root + 12 + [0, 7, 12, 16, 19, 16, 12, 7][b]!);
          note(out, t0 + b * BEAT * 0.5, BEAT * 0.9, loud ? 0.22 : 0.13, (t) => saw(2 * Math.PI * f * t, 9) * Math.exp(-t * 5));
        }
        break;
      case "keys":
        if (loud || sparse)
          for (const n of [0, 7, 16])
            note(out, t0, BAR, 0.06, (t) => saw(2 * Math.PI * hz(root + 24 + n) * t * (1 + 0.0005 * n), 5) * Math.min(1, t * 2));
        break;
      case "lead_vocals":
      case "backing_vocals": {
        const lead = name === "lead_vocals";
        if (lead ? s < 0.12 || (s > 0.6 && s < 0.7) : !loud) break;
        const tune = [12, 14, 16, 12, 19, 16];
        const offset = lead ? 12 : 16;
        for (let p = 0; p < 6; p++) {
          if ((bar * 5 + p) % 7 === 0) continue;
          const f = hz(root + offset + tune[(p + bar) % 6]!);
          const at = p * BEAT * 0.62 + 0.1;
          note(out, t0 + at, BEAT * 0.56, lead ? 0.34 : 0.13, (t) =>
            saw(2 * Math.PI * f * t + 0.5 * Math.sin(2 * Math.PI * 5.5 * t), 6) * Math.min(1, t * 25) * Math.exp(-t * 1.2));
        }
        break;
      }
      case "sax":
        if (s > 0.3)
          for (const [b, n] of [[0.5, 19], [1.5, 24], [2, 21]] as const)
            note(out, t0 + b * BEAT, BEAT * 0.9, 0.16, (t) => saw(2 * Math.PI * hz(root + n) * t, 8) * Math.min(1, t * 18));
        break;
      case "wind_rest":
        if (loud)
          for (const n of [12, 19]) note(out, t0 + 3 * BEAT, BEAT * 0.7, 0.1, (t) => saw(2 * Math.PI * hz(root + n) * t, 6) * Math.exp(-t * 3));
        break;
      case "other_rest":
        if (bar % 4 === 0) note(out, t0, BAR, 0.03, (t) => Math.sin(2 * Math.PI * hz(root + 36) * t) * Math.exp(-t));
        break;
      // "piano" stays silent on purpose: exercises the empty-stem state.
    }
  }
  return out;
}

/** "wind" is a part of "other" and has parts of its own. */
export const CHILDREN: Record<string, string[]> = {
  other: ["wind", "keys", "other_rest"],
  wind: ["sax", "wind_rest"],
  drums: ["kick", "snare", "toms", "hihat", "ride", "crash"],
  vocals: ["lead_vocals", "backing_vocals"],
};
export const MAIN = ["vocals", "drums", "bass", "guitar", "piano", "other"];

const sums = new Map<string, Float32Array>();
export function samples(name: string, seconds: number): Float32Array {
  const key = `${name}:${seconds}`;
  let out = sums.get(key);
  if (!out) {
    const parts = name === "source" ? MAIN : CHILDREN[name];
    if (parts) {
      out = new Float32Array(Math.round(seconds * RATE));
      for (const part of parts) {
        const p = samples(part, seconds);
        for (let i = 0; i < p.length; i++) out[i]! += p[i]!;
      }
    } else out = render(name, seconds);
    sums.set(key, out);
  }
  return out;
}

export function encode(pcm: Float32Array, args: string[]): Buffer {
  const res = spawnSync(
    "ffmpeg",
    ["-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", String(RATE), "-ac", "1", "-i", "-", ...args],
    { input: Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength), maxBuffer: 2 ** 30 },
  );
  if (res.status !== 0) throw new Error(`ffmpeg: ${res.stderr}`);
  return res.stdout;
}

/** 192 kb/s stereo MP3 preview, cached under the OS temp folder. `semitones` shifts the pitch, not the length. */
export function preview(name: string, seconds: number, semitones = 0): string {
  const dir = join(tmpdir(), "stemlab-mock");
  mkdirSync(dir, { recursive: true });
  const version = createHash("sha1").update(readFileSync(import.meta.filename)).digest("hex").slice(0, 8);
  const file = join(dir, `${version}-${name}-${seconds}${semitones ? `-${semitones}` : ""}.mp3`);
  if (!existsSync(file)) {
    const pcm = samples(name, seconds);
    const speed = 2 ** (semitones / 12);
    const shift = ["-af", `asetrate=${Math.round(RATE * speed)},aresample=${RATE},atempo=${1 / speed},apad=whole_len=${pcm.length},atrim=end_sample=${pcm.length}`];
    encode(pcm, [...(semitones ? shift : []), "-ac", "2", "-b:a", "192k", "-f", "mp3", "-y", `${file}.part`]);
    renameSync(`${file}.part`, file);
  }
  return file;
}
