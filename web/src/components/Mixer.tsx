import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ORIGINAL_PITCH, api } from "../api/client";
import type { Job, PitchState, Stem } from "../api/types";
import { MultitrackEngine, type EngineState } from "../audio/engine";
import { childrenOf, dbToGain, mixLevels, rootsOf, stripOf, treeRows, type StripState, type TreeRow } from "../audio/mix";
import { clock, khz, percent } from "../lib/format";
import { loadMix, saveMix } from "../lib/mix-storage";
import { describePitch, pitchText } from "../lib/pitch";
import { useSave } from "../lib/save";
import { t } from "../strings";
import { ExportDialog } from "./ExportDialog";
import { NotesPanel, useNotes } from "./Notes";
import { PitchPanel, StemPitch, usePitch } from "./Pitch";
import type { Playhead } from "./Score";
import { SaveNotice } from "./SaveNotice";
import { Fader } from "./Fader";
import { Icon, Segmented } from "./ui";
import { Waveform, scrubHandlers } from "./Waveform";

const PEAK_POINTS = 1600;
const SOURCE = "@source";
const METER_FLOOR = -48;
const IDLE: EngineState = { playing: false, starting: false, tracks: {} };

/** Stem → version of its audio; null while the server has not told yet. */
type Versions = PitchState["versions"] | null;

/** Peaks per stem and of the original; null = still loading, empty = failed. */
function usePeaks(job: Job, versions: Versions) {
  const [peaks, setPeaks] = useState<Record<string, number[]>>({});
  const asked = useRef<Record<string, string>>({});
  useEffect(() => {
    let closed = false;
    asked.current = {};
    api.sourcePeaks(job.id, PEAK_POINTS).catch(() => []).then((p) => {
      if (!closed) setPeaks((all) => ({ ...all, [SOURCE]: p }));
    });
    return () => void (closed = true);
  }, [job.id]);
  useEffect(() => {
    if (!versions) return;
    for (const { name, silent } of job.stems) {
      const version = versions[name] ?? ORIGINAL_PITCH;
      if (silent || asked.current[name] === version) continue;
      const answers = asked.current;
      answers[name] = version;
      api.peaks(job.id, name, PEAK_POINTS, version).catch(() => []).then((p) => {
        // The old drawing stays until the new one is here.
        if (asked.current === answers && answers[name] === version) setPeaks((all) => ({ ...all, [name]: p }));
      });
    }
  }, [job.id, job.stems, versions]);
  return peaks;
}

function useEngine(job: Job, duration: number, versions: Versions) {
  const ref = useRef<MultitrackEngine | null>(null);
  const [state, setState] = useState(IDLE);
  const playing = useRef<Record<string, string>>({});
  const known = versions !== null;
  const newest = useRef(versions);
  newest.current = versions;
  useEffect(() => {
    if (!known) return;
    const first = { ...newest.current };
    playing.current = first;
    const engine = new MultitrackEngine(duration);
    ref.current = engine;
    if (import.meta.env.MODE === "mock") Object.assign(window, { stemlabEngine: engine });
    const stop = engine.subscribe(() => setState(engine.getState()));
    // Main stems first: playback can start without the parts and the original.
    const audible = job.stems.filter((s) => !s.silent);
    const main = rootsOf(audible);
    const load = (s: Stem) => engine.load(s.name, api.stemAudioUrl(job.id, s.name, first[s.name]));
    void Promise.all(main.map(load)).then(() =>
      Promise.all([
        engine.load(SOURCE, api.sourceAudioUrl(job.id)),
        ...audible.filter((s) => !main.includes(s)).map(load),
      ]),
    );
    return () => {
      stop();
      engine.dispose();
      ref.current = null;
      setState(IDLE);
    };
  }, [job.id, job.stems, duration, known]);

  // Another pitch: only the stems whose audio changed are fetched, all others keep running.
  useEffect(() => {
    if (!versions) return;
    const old = playing.current;
    const changed = job.stems.filter((s) => !s.silent && old[s.name] !== versions[s.name]);
    playing.current = { ...versions };
    if (changed.length)
      void ref.current?.swap(Object.fromEntries(changed.map((s) => [s.name, api.stemAudioUrl(job.id, s.name, versions[s.name])])));
  }, [job.id, job.stems, versions]);
  return { ref, state };
}

function peakDb(meter: AnalyserNode, buffer: Float32Array<ArrayBuffer>): number {
  const view = buffer.subarray(0, meter.fftSize);
  meter.getFloatTimeDomainData(view);
  let peak = 0;
  for (const v of view) peak = Math.max(peak, Math.abs(v));
  return 20 * Math.log10(peak || 1e-9);
}

export function Mixer({ job, back }: { job: Job; back: ReactNode }) {
  const duration = job.source?.duration ?? 0;
  const { stems } = job;
  const [mix, setMix] = useState(() => loadMix(job.id));
  const [original, setOriginal] = useState(false);
  const [master, setMaster] = useState(0);
  const [clipped, setClipped] = useState(false);
  const [exporting, setExporting] = useState(false);
  const saver = useSave(job);
  const pitch = usePitch(job);
  // The poll brings a new object every time; the audio only follows real changes.
  const versionKey = pitch.state && JSON.stringify(pitch.state.versions);
  const versions = useMemo<Versions>(() => (versionKey === null ? null : (JSON.parse(versionKey) as Record<string, string>)), [versionKey]);
  const [pitchOpen, setPitchOpen] = useState<boolean | null>(null);
  const pitchNow = pitch.state ? describePitch(stems, pitch.state.applied) : "";
  // Open at first when there is something to show; from then on only the button decides.
  if (pitchOpen === null && pitch.state) setPitchOpen(!!pitchNow || pitch.state.state !== "idle");
  const showPitch = pitch.available && !!pitch.state && !!pitchOpen;
  const notes = useNotes(job);
  const [notesOpen, setNotesOpen] = useState(false);
  const showNotes = !!notes.state && notesOpen;
  const peaks = usePeaks(job, versions);
  const { ref: engine, state } = useEngine(job, duration, versions);

  const levels = useMemo(() => mixLevels(stems, mix), [stems, mix]);
  useEffect(() => saveMix(job.id, mix), [job.id, mix]);

  // Every loaded track keeps running; what is heard is decided by gains alone, so switches are instant.
  useEffect(() => {
    for (const stem of stems) engine.current?.setGain(stem.name, original ? 0 : dbToGain(levels[stem.name]!));
    engine.current?.setGain(SOURCE, original ? 1 : 0);
    engine.current?.setMaster(dbToGain(master));
  }, [engine, stems, levels, original, master, state.tracks]);

  const change = useCallback((name: string, patch: Partial<StripState>) => {
    setMix((all) => ({ ...all, [name]: { ...stripOf(all, name), ...patch } }));
  }, []);

  // ---- playhead and meters, outside React's render cycle ----
  const desk = useRef<HTMLDivElement>(null);
  const time = useRef<HTMLSpanElement>(null);
  const ruler = useRef<HTMLDivElement>(null);
  const meters = useRef(new Map<string, HTMLElement>());
  const scrubbing = useRef<number | null>(null);
  const followers = useRef(new Set<(seconds: number) => void>());

  const paint = useCallback(() => {
    const at = scrubbing.current ?? engine.current?.position ?? 0;
    desk.current?.style.setProperty("--pos", String(duration ? at / duration : 0));
    if (time.current) time.current.textContent = clock(at, true);
    ruler.current?.setAttribute("aria-valuenow", at.toFixed(1));
    ruler.current?.setAttribute("aria-valuetext", clock(at));
    for (const listener of followers.current) listener(at);
  }, [engine, duration]);

  useEffect(() => {
    paint();
    if (!state.playing) {
      for (const el of meters.current.values()) el.style.setProperty("--level", "0");
      return;
    }
    const buffer = new Float32Array(2048);
    const shown = new Map<string, number>();
    let frame = 0;
    const show = (id: string, level: number) => {
      const value = Math.max(0, Math.min(1, 1 - level / METER_FLOOR), (shown.get(id) ?? 0) - 0.02);
      shown.set(id, value);
      meters.current.get(id)?.style.setProperty("--level", value.toFixed(3));
    };
    const loop = () => {
      paint();
      const e = engine.current;
      if (e) {
        for (const id of meters.current.keys()) {
          const meter = e.meter(id);
          if (meter) show(id, peakDb(meter, buffer));
        }
        const out = Math.max(...e.masterMeters.map((m) => peakDb(m, buffer)));
        show("@master", out);
        if (out > 0) setClipped(true);
      }
      frame = requestAnimationFrame(loop);
    };
    frame = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frame);
  }, [state, paint, engine]);

  const onScrub = useCallback(
    (fraction: number, done: boolean) => {
      scrubbing.current = done ? null : fraction * duration;
      if (done) engine.current?.seek(fraction * duration);
      paint();
    },
    [duration, engine, paint],
  );

  const playhead = useMemo<Playhead>(
    () => ({
      follow: (listener) => {
        followers.current.add(listener);
        listener(engine.current?.position ?? 0);
        return () => void followers.current.delete(listener);
      },
      seek: (seconds) => engine.current?.seek(seconds),
    }),
    [engine],
  );

  const waiting = rootsOf(stems).some((s) => !s.silent && state.tracks[s.name] !== "ready" && state.tracks[s.name] !== "failed");
  const originalReady = state.tracks[SOURCE] === "ready";

  // ---- keyboard ----
  useEffect(() => {
    // Space belongs to a control reached with the keyboard, but one that was merely clicked must
    // not swallow play / pause. (:focus-visible cannot tell: it turns on at the key press itself.)
    let clicked: Element | null = null;
    let taken = false;
    const onPointer = (e: PointerEvent) => void (clicked = (e.target as Element).closest("button, a, label, input"));
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Tab") clicked = null;
      if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
      const target = e.target as HTMLElement;
      const player = engine.current;
      if (!player) return;
      if (e.code !== "Space" && target.matches(".tab-text")) return; // these keys scroll it
      if (e.code === "Space") {
        const own = target.matches("button, a, input:not([type=range]), summary");
        if (own && !clicked?.contains(target)) return;
        e.preventDefault();
        taken = true;
        if (!waiting && !e.repeat) player.toggle();
      } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !target.matches("input")) {
        e.preventDefault();
        player.seek(player.position + (e.key === "ArrowLeft" ? -5 : 5));
      } else if (e.key === "Home" && !target.matches("input")) {
        e.preventDefault();
        player.seek(0);
      } else if (e.key.toLowerCase() === "o" && originalReady) setOriginal((on) => !on);
    };
    // Buttons are activated when Space is released.
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space" && taken) e.preventDefault();
      taken = false;
    };
    addEventListener("pointerdown", onPointer);
    addEventListener("keydown", onKey);
    addEventListener("keyup", onKeyUp);
    return () => {
      removeEventListener("pointerdown", onPointer);
      removeEventListener("keydown", onKey);
      removeEventListener("keyup", onKeyUp);
    };
  }, [engine, waiting, originalReady]);

  const meterRef = (id: string) => (el: HTMLElement | null) => {
    if (el) meters.current.set(id, el);
    else meters.current.delete(id);
  };

  const isSplit = (s: Stem) => stripOf(mix, s.name).split;
  const row = ({ stem, depth }: TreeRow) => {
    const strip = stripOf(mix, stem.name);
    const children = childrenOf(stems, stem.name);
    const split = children.length > 0 && strip.split;
    const isHeard = (s: Stem): boolean => levels[s.name] !== -Infinity || childrenOf(stems, s.name).some(isHeard);
    const heard = isHeard(stem);
    const failed = state.tracks[stem.name] === "failed";
    const wave = peaks[stem.name];
    const shifted = stem.silent ? 0 : pitch.state?.applied.semitones[stem.name];
    return (
      <div
        key={stem.name}
        className="track"
        role="group"
        aria-label={stem.label}
        data-child={depth > 0 || undefined}
        data-silent={stem.silent || undefined}
        data-quiet={!heard || original || undefined}
        data-split={split || undefined}
        style={{ "--stem": stem.color, "--depth": depth } as CSSProperties}
      >
        <div className="strip">
          <div className="strip-head">
            <strong title={stem.label}>{stem.label}</strong>
            {!!shifted && (
              <span className="pitch-badge num" title={t.pitch.badge(pitchText(shifted))} aria-label={t.pitch.badge(pitchText(shifted))} role="img">
                {pitchText(shifted)}
              </span>
            )}
            {children.length > 0 && (
              <Segmented
                legend={t.mixer.splitOf(stem.label)}
                name={`split-${stem.name}`}
                value={split ? "split" : "whole"}
                options={[
                  { value: "whole", label: t.mixer.whole },
                  { value: "split", label: t.mixer.split(children.length) },
                ]}
                onChange={(v) => change(stem.name, { split: v === "split" })}
              />
            )}
            <button
              type="button"
              className="icon-button"
              disabled={saver.busy}
              onClick={() => void saver.saveStem(stem)}
              aria-label={t.mixer.download(stem.label)}
              title={t.mixer.download(stem.label)}
            >
              <Icon name="download" />
            </button>
          </div>
          {!stem.silent && (
            <div className="strip-controls">
              <button
                type="button"
                className="toggle mute"
                aria-pressed={strip.mute}
                aria-label={t.mixer.muteOf(stem.label)}
                title={t.mixer.mute}
                onClick={() => change(stem.name, { mute: !strip.mute })}
              >
                M
              </button>
              <button
                type="button"
                className="toggle solo"
                aria-pressed={strip.solo}
                aria-label={t.mixer.soloOf(stem.label)}
                title={t.mixer.solo}
                onClick={() => change(stem.name, { solo: !strip.solo })}
              >
                S
              </button>
              <Fader label={t.mixer.levelOf(stem.label)} level={strip.level} onChange={(level) => change(stem.name, { level })} />
              <i className="meter" data-off={split || undefined} ref={meterRef(stem.name)} aria-hidden="true" />
            </div>
          )}
          {showPitch && !stem.silent && <StemPitch stem={stem} stems={stems} pitch={pitch} />}
        </div>
        <div className="lane">
          <Waveform peaks={wave?.length ? wave : null} onScrub={onScrub} />
          {stem.silent && <span className="lane-note">{t.mixer.silent}</span>}
          {split && <span className="lane-note">{t.mixer.groupNote}</span>}
          {failed && !split && <span className="lane-note error-text">{t.mixer.failed}</span>}
          {wave?.length === 0 && !failed && <span className="lane-note">{t.mixer.noWave}</span>}
        </div>
      </div>
    );
  };

  const source = job.source;
  return (
    <main className="mixer" data-original={original || undefined}>
      <div className="mixer-head">
        {back}
        <h1>{job.title}</h1>
        {source && (
          <p className="mixer-meta">
            <span>{clock(source.duration)}</span>
            <span>{khz(source.sample_rate)}</span>
            <span>{source.channels === 1 ? t.mixer.meta.mono : t.mixer.meta.stereo}</span>
            {job.result && <span>{t.mixer.tookFor(clock(job.result.elapsed_seconds))}</span>}
          </p>
        )}
        <div className="mixer-actions">
          {pitch.available && pitch.state && (
            <button type="button" className="button pitch-open" title={pitchNow || undefined} aria-expanded={showPitch} onClick={() => setPitchOpen(!showPitch)}>
              {t.pitch.open(pitchNow)}
            </button>
          )}
          {notes.state && (
            <button type="button" className="button" aria-expanded={showNotes} onClick={() => setNotesOpen(!showNotes)}>
              {t.notes.open(notes.running ? percent(notes.state.progress) : "")}
            </button>
          )}
          <button type="button" className="button" onClick={() => setMix((all) => Object.fromEntries(
            Object.entries(all).map(([name, s]) => [name, { level: 0, mute: false, solo: false, split: s.split }]),
          ))}>
            {t.mixer.reset}
          </button>
          <button type="button" className="button primary" onClick={() => setExporting(true)}>{t.mixer.export}</button>
        </div>
      </div>
      {!!job.result?.warnings.length && (
        <details className="warnings">
          <summary>{t.mixer.warnings} ({job.result.warnings.length})</summary>
          <ul>{job.result.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </details>
      )}

      {showPitch && <PitchPanel job={job} pitch={pitch} />}
      {showNotes && <NotesPanel job={job} notes={notes} shifted={!!pitchNow} saving={saver.busy} playhead={playhead} onSave={(file) => void saver.saveNotes(file)} />}

      <div className="desk" ref={desk}>
        <div className="ruler-row">
          <span className="ruler-note" role="status">{original ? t.mixer.originalOn : waiting ? t.mixer.loadingAudio : ""}</span>
          <div
            ref={ruler}
            className="ruler"
            role="slider"
            tabIndex={0}
            aria-label={t.mixer.timeline}
            aria-valuemin={0}
            aria-valuemax={Math.round(duration)}
            aria-valuenow={0}
            {...scrubHandlers(onScrub)}
          >
            <Ticks duration={duration} />
          </div>
        </div>
        <div className="tracks">
          <div className="track original" role="group" aria-label={t.transport.original} data-quiet={!original || undefined}>
            <div className="strip">
              <div className="strip-head">
                <strong>{t.transport.original}</strong>
                <i className="meter" ref={meterRef(SOURCE)} aria-hidden="true" />
              </div>
            </div>
            <div className="lane">
              <Waveform peaks={peaks[SOURCE]?.length ? peaks[SOURCE] : null} onScrub={onScrub} />
              {state.tracks[SOURCE] === "failed" ? (
                <span className="lane-note error-text">{t.mixer.failed}</span>
              ) : (
                peaks[SOURCE]?.length === 0 && <span className="lane-note">{t.mixer.noWave}</span>
              )}
            </div>
          </div>
          {treeRows(stems, isSplit).map(row)}
        </div>
      </div>

      <div className="dock">
      {saver.state && <SaveNotice state={saver.state} onClose={saver.dismiss} />}
      <section className="transport" aria-label={t.transport.region}>
        <div className="transport-keys">
          <button type="button" className="icon-button" aria-label={t.transport.start} title={t.transport.start} onClick={() => engine.current?.seek(0)}>
            <Icon name="start" />
          </button>
          <button
            type="button"
            className="play"
            aria-label={state.playing || state.starting ? t.transport.pause : t.transport.play}
            title={t.transport.shortcuts}
            disabled={waiting}
            onClick={() => engine.current?.toggle()}
          >
            <Icon name={state.playing || state.starting ? "pause" : "play"} />
          </button>
          <span className="time num">
            <span ref={time}>0:00,0</span>
            <span className="time-total">{clock(duration)}</span>
          </span>
        </div>
        <Segmented
          legend={t.transport.listen}
          name="listen"
          value={original ? "original" : "stems"}
          options={[
            { value: "stems", label: t.transport.stems },
            { value: "original", label: t.transport.original, disabled: !originalReady },
          ]}
          onChange={(v) => setOriginal(v === "original")}
        />
        <span className="shortcuts">{t.transport.shortcuts}</span>
        <div className="master">
          <span>{t.transport.master}</span>
          <Fader label={t.transport.master} level={master} onChange={setMaster} />
          <i className="meter" ref={meterRef("@master")} aria-hidden="true" />
          <button
            type="button"
            className="clip"
            data-on={clipped || undefined}
            aria-label={t.transport.clip}
            title={t.transport.clip}
            disabled={!clipped}
            onClick={() => setClipped(false)}
          />
        </div>
      </section>
      </div>

      {exporting && <ExportDialog job={job} levels={levels} pitch={pitchNow} pitchPending={pitch.changed || pitch.rendering} onClose={() => setExporting(false)} />}
    </main>
  );
}

const STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

function Ticks({ duration }: { duration: number }) {
  const step = STEPS.find((s) => duration / s <= 10) ?? 1200;
  const marks: number[] = [];
  for (let at = 0; at < duration; at += step) marks.push(at);
  return marks.map((at) => (
    <span key={at} className="tick num" style={{ left: `${(at / duration) * 100}%` }}>
      {at / duration < 0.96 && clock(at)}
    </span>
  ));
}
