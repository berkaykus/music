import { openSource, type SampleSource } from "./source";

const CHUNK_SECONDS = 4;
/** How far ahead of the playhead chunks are decoded and scheduled. */
const AHEAD_SECONDS = 10;
const TICK_MS = 200;
const START_DELAY = 0.05;
const RAMP = 0.008;

interface Track {
  id: string;
  source: SampleSource | null;
  gain: number;
  node: GainNode | null;
  meter: AnalyserNode | null;
  /** Chunk number → scheduled node, or null while it is being decoded. */
  chunks: Map<number, AudioBufferSourceNode | null>;
}

export type TrackState = "loading" | "ready" | "failed";

export interface EngineState {
  playing: boolean;
  /** Play was pressed and the first chunks are being decoded. */
  starting: boolean;
  tracks: Record<string, TrackState>;
}

/**
 * Plays any number of preview files on one sample clock.
 *
 * Files stay compressed in memory. Short chunks are decoded just ahead of the playhead and each
 * one is started at the exact context frame of its first song sample, so tracks cannot drift
 * against each other, and memory does not grow with the length of the song.
 */
export class MultitrackEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private transport: GainNode | null = null;
  /** Left and right output. */
  masterMeters: AnalyserNode[] = [];
  private tracks = new Map<string, Track>();
  /** The address each track should play; an older request that arrives later is dropped. */
  private wanted = new Map<string, string>();
  private rate = 0;
  private masterLevel = 1;
  /** Context frame at which song sample 0 would have played. */
  private anchor = 0;
  /** Song position in samples while stopped. */
  private stoppedAt = 0;
  private run = 0;
  private timer = 0;
  private readonly abort = new AbortController();
  private listeners = new Set<() => void>();
  private state: EngineState = { playing: false, starting: false, tracks: {} };

  constructor(private readonly songSeconds: number) {}

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };
  getState = () => this.state;

  private update(patch: Partial<EngineState>) {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }

  async load(id: string, url: string): Promise<void> {
    const track: Track = { id, source: null, gain: 0, node: null, meter: null, chunks: new Map() };
    this.tracks.set(id, track);
    this.wanted.set(id, url);
    this.update({ tracks: { ...this.state.tracks, [id]: "loading" } });
    let result: TrackState = "ready";
    try {
      const source = await this.open(url);
      if (this.wanted.get(id) !== url) return;
      track.source = source;
      if (this.ctx) this.connect(track);
    } catch (error) {
      if (this.abort.signal.aborted || this.wanted.get(id) !== url) return;
      console.warn(`preview "${id}" could not be loaded`, error);
      result = "failed";
    }
    this.update({ tracks: { ...this.state.tracks, [id]: result } });
  }

  private async open(url: string): Promise<SampleSource> {
    const source = await openSource(url, this.abort.signal);
    this.rate ||= source.sampleRate;
    if (source.sampleRate !== this.rate) throw new Error(`sample rate ${source.sampleRate} ≠ ${this.rate}`);
    return source;
  }

  /**
   * Gives tracks new audio of the same length. The old audio plays until every new file is here and
   * decoded around the playhead; then all of them change at once. Position and levels stay.
   */
  async swap(urls: Record<string, string>): Promise<void> {
    for (const [id, url] of Object.entries(urls)) this.wanted.set(id, url);
    const loaded = await Promise.all(
      Object.entries(urls).map(async ([id, url]) => {
        try {
          const source = await this.open(url);
          const next: Track = { id, source, gain: 0, node: null, meter: null, chunks: new Map() };
          const now = this.state.playing ? Math.floor((this.position * this.rate) / this.chunk) : -1;
          const buffers = now < 0 ? [] : await Promise.all([now, now + 1].map(async (n) => [n, await this.decode(next, n)] as const));
          return { id, url, source, buffers };
        } catch (error) {
          if (!this.abort.signal.aborted) console.warn(`preview "${id}" could not be loaded`, error);
          return { id, url, source: null, buffers: [] };
        }
      }),
    );
    if (this.abort.signal.aborted) return;
    const states = { ...this.state.tracks };
    for (const { id, url, source, buffers } of loaded) {
      const track = this.tracks.get(id);
      if (!track || this.wanted.get(id) !== url) continue;
      states[id] = source ? "ready" : "failed";
      this.retire(track);
      track.source = source;
      if (!source || !this.ctx) continue;
      this.connect(track, true);
      const current = this.state.playing ? Math.floor((this.position * this.rate) / this.chunk) : Infinity;
      for (const [n, buffer] of buffers) if (buffer && n >= current) this.schedule(track, n, buffer);
    }
    this.update({ tracks: states });
  }

  /** Fades a track's current audio out and forgets it. */
  private retire(track: Track) {
    const { node, meter } = track;
    if (node) {
      const now = this.ctx!.currentTime;
      node.gain.setTargetAtTime(0, now, RAMP);
      for (const chunk of track.chunks.values()) chunk?.stop(now + 8 * RAMP);
      setTimeout(() => {
        node.disconnect();
        meter?.disconnect();
      }, 250);
    }
    track.node = track.meter = null;
    track.chunks = new Map();
  }

  private connect(track: Track, fadeIn = false) {
    const ctx = this.ctx!;
    track.node = new GainNode(ctx, { gain: fadeIn ? 0 : track.gain });
    if (fadeIn) track.node.gain.setTargetAtTime(track.gain, ctx.currentTime, RAMP);
    track.meter = new AnalyserNode(ctx, { fftSize: 1024 });
    track.node.connect(track.meter);
    track.node.connect(this.transport!);
  }

  /** The context is created on the first play, inside the user's gesture, at the previews' own rate. */
  private context(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext({ sampleRate: this.rate || 44100, latencyHint: "playback" });
      this.transport = new GainNode(this.ctx, { gain: 0 });
      this.master = new GainNode(this.ctx, { gain: this.masterLevel, channelCount: 2, channelCountMode: "explicit" });
      this.transport.connect(this.master).connect(this.ctx.destination);
      const sides = new ChannelSplitterNode(this.ctx, { numberOfOutputs: 2 });
      this.master.connect(sides);
      this.masterMeters = [0, 1].map((side) => {
        const meter = new AnalyserNode(this.ctx!, { fftSize: 2048 });
        sides.connect(meter, side);
        return meter;
      });
      for (const track of this.tracks.values()) if (track.source) this.connect(track);
    }
    return this.ctx;
  }

  setGain(id: string, gain: number) {
    const track = this.tracks.get(id);
    if (!track || track.gain === gain) return;
    track.gain = gain;
    if (track.node) track.node.gain.setTargetAtTime(gain, this.ctx!.currentTime, RAMP);
  }

  setMaster(gain: number) {
    this.masterLevel = gain;
    this.master?.gain.setTargetAtTime(gain, this.ctx!.currentTime, RAMP);
  }

  meter(id: string): AnalyserNode | null {
    return this.tracks.get(id)?.meter ?? null;
  }

  /** Position currently leaving the speakers, in seconds. */
  get position(): number {
    if (!this.state.playing) return this.stoppedAt / (this.rate || 1);
    const heard = this.ctx!.currentTime - (this.ctx!.outputLatency || 0);
    const start = this.stoppedAt / this.rate;
    return Math.min(this.songSeconds, Math.max(start, heard - this.anchor / this.rate));
  }

  toggle() {
    if (this.state.playing || this.state.starting) this.pause();
    else void this.play();
  }

  async play() {
    if (!this.rate) return;
    const ctx = this.context();
    const run = ++this.run;
    this.update({ starting: true });
    if (this.stoppedAt / this.rate >= this.songSeconds - 0.05) this.stoppedAt = 0;
    const from = this.stoppedAt;
    const first = Math.floor(from / this.chunk);

    // Every loaded track has its first chunk decoded before the clock starts.
    const ready = [...this.tracks.values()].filter((t) => t.source);
    const [buffers] = await Promise.all([
      Promise.all(ready.map((t) => this.decode(t, first).catch(() => null))),
      ctx.resume(),
    ]);
    if (run !== this.run) return;

    this.anchor = Math.ceil((ctx.currentTime + START_DELAY) * this.rate) - from;
    ready.forEach((track, i) => buffers[i] && this.schedule(track, first, buffers[i]));
    const gain = this.transport!.gain;
    gain.cancelScheduledValues(0);
    gain.setValueAtTime(0, ctx.currentTime);
    gain.setValueAtTime(0, (this.anchor + from) / this.rate);
    gain.linearRampToValueAtTime(1, (this.anchor + from) / this.rate + RAMP);
    this.update({ playing: true, starting: false });
    this.pump();
    this.timer = window.setInterval(() => this.pump(), TICK_MS);
  }

  pause() {
    const at = this.position;
    this.halt();
    this.stoppedAt = Math.round(at * this.rate);
    this.update({ playing: false, starting: false });
  }

  seek(seconds: number) {
    const target = Math.min(Math.max(0, seconds), this.songSeconds);
    const resume = this.state.playing || this.state.starting;
    this.halt();
    this.stoppedAt = Math.round(target * this.rate);
    this.update({ playing: false, starting: false });
    if (resume) void this.play();
  }

  /** Stops all scheduled audio with a short fade. */
  private halt() {
    this.run++;
    clearInterval(this.timer);
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const gain = this.transport!.gain;
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(gain.value, now);
    gain.linearRampToValueAtTime(0, now + RAMP);
    for (const track of this.tracks.values()) {
      for (const node of track.chunks.values()) node?.stop(now + RAMP);
      track.chunks.clear();
    }
  }

  private get chunk() {
    return CHUNK_SECONDS * this.rate;
  }

  private async decode(track: Track, n: number): Promise<AudioBuffer | null> {
    const from = n * this.chunk;
    const count = Math.min(this.chunk, track.source!.length - from);
    return count > 0 ? track.source!.read(from, count) : null;
  }

  private schedule(track: Track, n: number, buffer: AudioBuffer) {
    const ctx = this.ctx!;
    const node = new AudioBufferSourceNode(ctx, { buffer });
    node.connect(track.node!);
    // All arithmetic is in whole frames; a chunk that is already due starts part-way in, still aligned.
    const due = this.anchor + n * this.chunk;
    const earliest = Math.max(this.anchor + this.stoppedAt, Math.ceil((ctx.currentTime + 0.02) * this.rate));
    const skip = Math.max(0, earliest - due);
    if (skip < buffer.length) node.start((due + skip) / this.rate, skip / this.rate);
    track.chunks.set(n, node);
  }

  private pump() {
    const now = this.ctx!.currentTime * this.rate - this.anchor;
    if (now / this.rate >= this.songSeconds) {
      this.halt();
      this.stoppedAt = 0;
      this.update({ playing: false });
      return;
    }
    const run = this.run;
    const current = Math.max(0, Math.floor(now / this.chunk));
    const last = Math.floor((now + AHEAD_SECONDS * this.rate) / this.chunk);
    for (const track of this.tracks.values()) {
      if (!track.source) continue;
      for (const n of track.chunks.keys()) if (n < current) track.chunks.delete(n);
      for (let n = current; n <= last && n * this.chunk < track.source.length; n++) {
        if (track.chunks.has(n)) continue;
        track.chunks.set(n, null);
        const { chunks } = track; // replaced when the track gets other audio
        this.decode(track, n).then(
          (buffer) => run === this.run && chunks === track.chunks && buffer && this.schedule(track, n, buffer),
          (error) => console.warn(`chunk ${n} of "${track.id}" could not be decoded`, error),
        );
      }
    }
  }

  dispose() {
    this.halt();
    this.abort.abort();
    this.listeners.clear();
    void this.ctx?.close();
  }
}
