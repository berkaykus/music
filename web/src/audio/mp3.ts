/**
 * Minimal MPEG Layer III frame index. It lets us decode any stretch of a preview
 * file on its own and still know exactly which song sample every decoded sample is.
 */
export interface Mp3Index {
  sampleRate: number;
  samplesPerFrame: number;
  /** Byte offset of each audio frame, plus one final entry: the end of the last frame. */
  offsets: Uint32Array;
  /** Decoder output samples that come before the first sample of the song. */
  startSkip: number;
  /** Length of the song in samples, padding removed. */
  length: number;
}

const BITRATES = {
  v1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
  v2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
};
const RATES = [44100, 48000, 32000];
/** Fixed delay of a standard Layer III decoder. */
const DECODER_DELAY = 529;

interface Header {
  size: number;
  sampleRate: number;
  samples: number;
  /** Offset of the Xing/Info tag inside the frame, when there is one. */
  tagAt: number;
}

function header(b: Uint8Array, at: number): Header | null {
  if (at + 4 > b.length || b[at] !== 0xff || (b[at + 1]! & 0xe6) !== 0xe2) return null; // sync + layer III
  const version = (b[at + 1]! >> 3) & 3; // 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
  const bitrate = (version === 3 ? BITRATES.v1 : BITRATES.v2)[b[at + 2]! >> 4];
  const rate = RATES[(b[at + 2]! >> 2) & 3];
  if (version === 1 || !bitrate || !rate) return null;
  const sampleRate = version === 3 ? rate : version === 2 ? rate / 2 : rate / 4;
  const samples = version === 3 ? 1152 : 576;
  const padding = (b[at + 2]! >> 1) & 1;
  const mono = b[at + 3]! >> 6 === 3;
  const crc = b[at + 1]! & 1 ? 0 : 2;
  const sideInfo = version === 3 ? (mono ? 17 : 32) : mono ? 9 : 17;
  return {
    size: Math.floor((samples / 8) * ((bitrate * 1000) / sampleRate)) + padding,
    sampleRate,
    samples,
    tagAt: 4 + crc + sideInfo,
  };
}

export function indexMp3(b: Uint8Array): Mp3Index | null {
  let at = 0;
  if (b[0] === 0x49 && b[1] === 0x44 && b[2] === 0x33)
    at = 10 + ((b[6]! & 127) << 21) + ((b[7]! & 127) << 14) + ((b[8]! & 127) << 7) + (b[9]! & 127);

  // The first frame must be followed by a second one, otherwise it is a false sync.
  const limit = Math.min(b.length, at + 65536);
  let first: Header | null = null;
  for (; at < limit; at++) {
    first = header(b, at);
    if (first && header(b, at + first.size)) break;
    first = null;
  }
  if (!first) return null;

  let delay = 0;
  let padding = 0;
  let hasDelay = false;
  const tag = at + first.tagAt;
  const magic = String.fromCharCode(...b.subarray(tag, tag + 4));
  if (magic === "Xing" || magic === "Info") {
    const flags = b[tag + 7]!;
    const lame = tag + 8 + (flags & 1 ? 4 : 0) + (flags & 2 ? 4 : 0) + (flags & 4 ? 100 : 0) + (flags & 8 ? 4 : 0);
    if (b[lame] && lame + 24 <= at + first.size) {
      delay = (b[lame + 21]! << 4) | (b[lame + 22]! >> 4);
      padding = ((b[lame + 22]! & 15) << 8) | b[lame + 23]!;
      hasDelay = true;
    }
    at += first.size; // the tag frame carries no audio
  }

  const offsets: number[] = [];
  for (let h = header(b, at); h && at + h.size <= b.length; h = header(b, at)) {
    offsets.push(at);
    at += h.size;
  }
  if (offsets.length === 0) return null;
  const total = offsets.length * first.samples;
  offsets.push(at);
  return {
    sampleRate: first.sampleRate,
    samplesPerFrame: first.samples,
    offsets: Uint32Array.from(offsets),
    startSkip: hasDelay ? delay + DECODER_DELAY : 0,
    length: hasDelay ? total - delay - padding : total,
  };
}
