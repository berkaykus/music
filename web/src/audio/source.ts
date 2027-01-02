import { fetchOnline } from "../api/client";
import { indexMp3, type Mp3Index } from "./mp3";

/** Frames decoded before the wanted range, so the bit reservoir and filter bank have settled. */
const WARMUP = 6;
/** Frames decoded after it, to cover the decoder delay. */
const TAIL = 3;

const decoders = new Map<number, OfflineAudioContext>();
function decoder(sampleRate: number) {
  let ctx = decoders.get(sampleRate);
  if (!ctx) decoders.set(sampleRate, (ctx = new OfflineAudioContext(2, 1, sampleRate)));
  return ctx;
}

/** One preview file, readable in arbitrary sample ranges. */
export interface SampleSource {
  readonly sampleRate: number;
  readonly length: number;
  read(from: number, count: number): Promise<AudioBuffer>;
}

function cut(decoded: AudioBuffer, start: number, count: number): AudioBuffer {
  const out = new AudioBuffer({ length: count, numberOfChannels: decoded.numberOfChannels, sampleRate: decoded.sampleRate });
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const data = decoded.getChannelData(c);
    const at = Math.max(0, start);
    out.copyToChannel(data.subarray(at, Math.max(at, start + count)), c, at - start);
  }
  return out;
}

/** Keeps only the compressed file and decodes the requested range on demand. */
class Mp3Source implements SampleSource {
  readonly sampleRate: number;
  readonly length: number;

  constructor(
    private readonly blob: Blob,
    private readonly index: Mp3Index,
  ) {
    this.sampleRate = index.sampleRate;
    this.length = index.length;
  }

  async read(from: number, count: number): Promise<AudioBuffer> {
    const { offsets, samplesPerFrame: spf, startSkip } = this.index;
    const frames = offsets.length - 1;
    const wanted = from + startSkip; // position in the raw decoder output
    const first = Math.max(0, Math.floor(wanted / spf) - WARMUP);
    const last = Math.min(frames, Math.ceil((wanted + count) / spf) + TAIL);
    const bytes = await this.blob.slice(offsets[first], offsets[last]).arrayBuffer();
    const decoded = await decoder(this.sampleRate).decodeAudioData(bytes);
    // A decoder may drop leading frames whose bit reservoir is missing, so positions are
    // counted from the end of the decoded block, which always lands on a frame boundary.
    const dropped = (last - first) * spf - decoded.length;
    return cut(decoded, wanted - first * spf - dropped, count);
  }
}

/** Fallback for previews that are not plain MP3: decoded once, kept whole. */
class WholeSource implements SampleSource {
  readonly sampleRate: number;
  readonly length: number;

  constructor(private readonly buffer: AudioBuffer) {
    this.sampleRate = buffer.sampleRate;
    this.length = buffer.length;
  }

  read(from: number, count: number) {
    return Promise.resolve(cut(this.buffer, from, count));
  }
}

export async function openSource(url: string, signal: AbortSignal, fallbackRate = 44100): Promise<SampleSource> {
  const res = await (__ONLINE__ ? fetchOnline(url, { signal }) : fetch(url, { signal }));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const bytes = await res.arrayBuffer();
  const index = indexMp3(new Uint8Array(bytes));
  if (index) return new Mp3Source(new Blob([bytes]), index);
  return new WholeSource(await decoder(fallbackRate).decodeAudioData(bytes));
}
