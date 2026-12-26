import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Job, PitchSettings, PitchState, Stem } from "../api/types";
import { errorText, percent } from "../lib/format";
import {
  MAX_CENTS,
  MAX_SEMITONES,
  NEUTRAL_PITCH,
  clampPitch,
  describePitch,
  formFrom,
  isUnchanged,
  pitchOf,
  pitchSettings,
  pitchText,
  samePitch,
  type PitchForm,
} from "../lib/pitch";
import { t } from "../strings";

const POLL_MS = 700;
const NONE: PitchSettings = { semitones: {}, preserve_voice: true };
/** A server without this feature: everything stays at its original pitch. */
const UNAVAILABLE: PitchState = { state: "idle", progress: 1, message: "", applied: NONE, requested: NONE, versions: {} };

export interface PitchControl {
  /** null until the server has told which audio is current. */
  state: PitchState | null;
  available: boolean;
  form: PitchForm;
  setForm: (patch: Partial<PitchForm>) => void;
  setOwn: (name: string, value: number | null) => void;
  /** The form differs from what is played now. */
  changed: boolean;
  rendering: boolean;
  /** An answer is awaited. */
  sending: boolean;
  error: string | null;
  apply: () => void;
  reset: () => void;
  cancel: () => void;
}

/** Pitch of one job: the server's state, followed while it renders, and the form being edited. */
export function usePitch(job: Job): PitchControl {
  const [state, setState] = useState<PitchState | null>(null);
  const [available, setAvailable] = useState(true);
  const [form, setFormState] = useState(NEUTRAL_PITCH);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { stems } = job;
  const latest = useRef(0); // answers to older requests are ignored

  useEffect(() => {
    let closed = false;
    api.pitch(job.id).then(
      (found) => {
        if (closed) return;
        setState(found);
        setFormState(formFrom(stems, found.requested));
      },
      () => {
        if (closed) return;
        setAvailable(false);
        setState(UNAVAILABLE);
      },
    );
    return () => void (closed = true);
  }, [job.id, stems]);

  const rendering = state?.state === "rendering";
  useEffect(() => {
    if (!rendering) return;
    const timer = setInterval(() => {
      const request = latest.current;
      api.pitch(job.id).then(
        (found) => request === latest.current && setState(found),
        () => undefined, // tried again at the next tick
      );
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [rendering, job.id]);

  async function send(request: Promise<PitchState>) {
    const turn = ++latest.current;
    setSending(true);
    setError(null);
    try {
      const found = await request;
      if (turn === latest.current) setState(found);
    } catch (e) {
      if (turn === latest.current) setError(errorText(e));
    } finally {
      if (turn === latest.current) setSending(false);
    }
  }

  const settings = pitchSettings(stems, form);
  const setForm = (patch: Partial<PitchForm>) => setFormState((f) => ({ ...f, ...patch }));
  return {
    state,
    available,
    form,
    setForm,
    setOwn: (name, value) =>
      setFormState((f) => {
        const { [name]: _, ...own } = f.own;
        return { ...f, own: value === null ? own : { ...own, [name]: value } };
      }),
    changed: !!state && !samePitch(settings, state.applied),
    rendering,
    sending,
    error: error ?? (state?.state === "error" ? state.message : null),
    apply: () => void send(api.setPitch(job.id, settings)),
    reset: () => {
      const neutral = { ...NEUTRAL_PITCH, voice: form.voice };
      setFormState(neutral);
      void send(api.setPitch(job.id, pitchSettings(stems, neutral)));
    },
    cancel: () => void send(api.cancelPitch(job.id)),
  };
}

function Stepper(props: { label: string; value: number; limit: number; whole?: boolean; onChange: (value: number) => void }) {
  const { label, value, limit, onChange } = props;
  const [typed, setTyped] = useState<string | null>(null);
  const change = (next: number) => {
    const inside = Math.max(-limit, Math.min(limit, next));
    onChange(props.whole ? Math.round(inside) + 0 : clampPitch(inside));
  };
  const step = (by: number) => {
    setTyped(null);
    change(value + by);
  };
  return (
    <span className="stepper">
      <button type="button" aria-label={t.pitch.down(label)} disabled={value <= -limit} onClick={() => step(-1)}>−</button>
      <input
        type="number"
        className="num"
        aria-label={label}
        min={-limit}
        max={limit}
        step={props.whole ? 1 : "any"}
        value={typed ?? value}
        onChange={(e) => {
          setTyped(e.target.value);
          if (Number.isFinite(e.target.valueAsNumber)) change(e.target.valueAsNumber);
        }}
        onKeyDown={(e) => {
          if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
          e.preventDefault();
          step(e.key === "ArrowUp" ? 1 : -1);
        }}
        onBlur={() => setTyped(null)}
      />
      <button type="button" aria-label={t.pitch.up(label)} disabled={value >= limit} onClick={() => step(1)}>+</button>
    </span>
  );
}

/** The song's value and the actions. */
export function PitchPanel({ job, pitch }: { job: Job; pitch: PitchControl }) {
  const { state, form, rendering, sending } = pitch;
  if (!state) return null;
  const current = describePitch(job.stems, state.applied);
  const wanted = rendering && describePitch(job.stems, state.requested);
  const pending = pitch.changed && !(rendering && samePitch(pitchSettings(job.stems, form), state.requested));
  const neutral = isUnchanged(state.applied) && isUnchanged(state.requested) && isUnchanged(pitchSettings(job.stems, form));
  return (
    <section className="pitch-panel" aria-label={t.pitch.heading}>
      <form
        className="pitch-form"
        onSubmit={(e) => {
          e.preventDefault();
          if (pending && !sending) pitch.apply();
        }}
      >
        <div className="pitch-field">
          <span>{t.pitch.song}</span>
          <Stepper label={t.pitch.songLabel} value={form.steps} limit={MAX_SEMITONES} whole onChange={(steps) => pitch.setForm({ steps })} />
          <span className="muted">{t.pitch.unit}</span>
        </div>
        <div className="pitch-field">
          <span>{t.pitch.fine}</span>
          <Stepper label={t.pitch.fineLabel} value={form.cents} limit={MAX_CENTS} whole onChange={(cents) => pitch.setForm({ cents })} />
          <span className="muted">{t.pitch.cents}</span>
        </div>
        <div className="pitch-checks">
          <label className="check">
            <input type="checkbox" checked={form.drums} onChange={(e) => pitch.setForm({ drums: e.target.checked })} />
            <span>{t.pitch.drums}</span>
          </label>
          <label className="check" title={t.pitch.voiceHint}>
            <input type="checkbox" checked={form.voice} onChange={(e) => pitch.setForm({ voice: e.target.checked })} />
            <span>{t.pitch.voice}</span>
          </label>
        </div>
        <div className="pitch-actions">
          <button type="button" className="button" disabled={neutral || sending} onClick={pitch.reset}>{t.pitch.reset}</button>
          <button type="submit" className="button primary" disabled={!pending || sending}>{t.pitch.apply}</button>
        </div>
      </form>
      <div className="pitch-state" role="status">
        <span>{t.pitch.current(current)}</span>
        {rendering ? (
          <>
            <span className="pitch-progress">
              {t.pitch.rendering(wanted || t.pitch.none, percent(state.progress))}
              <progress max={1} value={state.progress} aria-label={t.pitch.progress} />
            </span>
            <button type="button" className="button small" disabled={sending} onClick={pitch.cancel}>{t.pitch.cancel}</button>
          </>
        ) : (
          pending && <span className="muted">{t.pitch.notApplied}</span>
        )}
      </div>
      {pitch.error && <p className="error-box" role="alert">{pitch.error}</p>}
    </section>
  );
}

/** One stem's value: follows the song (or the stem above) until it is given a value of its own. */
export function StemPitch({ stem, stems, pitch }: { stem: Stem; stems: Stem[]; pitch: PitchControl }) {
  const { value, from } = pitchOf(stems, pitch.form, stem.name);
  const inherited = pitchOf(stems, pitch.form, stem.name, true);
  if (from === "own")
    return (
      <div className="stem-pitch" data-own>
        <span>{t.pitch.own}</span>
        <Stepper label={t.pitch.ownOf(stem.label)} value={value} limit={MAX_SEMITONES} onChange={(v) => pitch.setOwn(stem.name, v)} />
        <button
          type="button"
          className="link"
          title={t.pitch.backHint(t.pitch.from[inherited.from], pitchText(inherited.value))}
          aria-label={t.pitch.backOf(stem.label)}
          onClick={() => pitch.setOwn(stem.name, null)}
        >
          {t.pitch.back}
        </button>
      </div>
    );
  return (
    <div className="stem-pitch">
      <span>
        {t.pitch.heading} <span className="num">{pitchText(value)}</span> <small>({t.pitch.from[from]})</small>
      </span>
      <button type="button" className="link" aria-label={t.pitch.setOwnOf(stem.label)} onClick={() => pitch.setOwn(stem.name, value)}>
        {t.pitch.setOwn}
      </button>
    </div>
  );
}
