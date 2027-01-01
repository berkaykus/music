import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { ChordEdit, Job, NotePart, NotesOptions, NotesOverrides, NotesState, NotesSummary } from "../api/types";
import { loadChordView, saveChordView, type ChordView } from "../lib/chords";
import { decimal, errorText, percent } from "../lib/format";
import { AUTOMATIC, KEYS, extraTime, fileRows, keyValue, movesBeats, noteFacts, readKey, readTempo, sameOverrides, slowParts, tempoChoice, tempoOf } from "../lib/notes";
import { sheetParts, zoomStep } from "../lib/score";
import { t } from "../strings";
import { Chords } from "./Chords";
import { Score, type Playhead } from "./Score";
import { Segmented } from "./ui";

const POLL_MS = 700;

export interface NotesControl {
  /** null until the server has answered, and on a server without this feature. */
  state: NotesState | null;
  running: boolean;
  sending: boolean;
  error: string | null;
  options: NotesOptions;
  setOptions: (options: NotesOptions) => void;
  start: () => void;
  cancel: () => void;
  /** Makes the result again with values set by hand, from the notes already found. */
  correct: (overrides: NotesOverrides) => void;
  /** null: back to the chords that were found. Rejects when the server refuses. */
  editChords: (chords: ChordEdit[] | null) => Promise<void>;
}

/** Note transcription of one job, followed while it runs. */
export function useNotes(job: Job): NotesControl {
  const [state, setState] = useState<NotesState | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [options, setOptions] = useState<NotesOptions>({ guitar: true, piano: true });
  const latest = useRef(0); // answers to older requests are ignored

  const running = state?.state === "running";
  useEffect(() => {
    const read = () => {
      const request = latest.current;
      api.notes(job.id).then(
        (found) => request === latest.current && setState(found),
        () => undefined, // tried again at the next tick
      );
    };
    if (!running) return read();
    const timer = setInterval(read, POLL_MS);
    return () => clearInterval(timer);
  }, [running, job.id]);

  async function send(request: Promise<NotesState>) {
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

  return {
    state,
    running,
    sending,
    error: error ?? (state?.state === "error" ? state.message : null),
    options,
    setOptions,
    start: () => void send(api.startNotes(job.id, { ...options, overrides: state?.summary?.overrides })),
    cancel: () => void send(api.cancelNotes(job.id)),
    correct: (overrides) => {
      const written = (part: NotePart) => !!state?.summary?.parts.some((p) => p.name === part);
      void send(api.startNotes(job.id, { guitar: written("gitar"), piano: written("piyano"), overrides, reuse: true }));
    },
    editChords: async (chords) => {
      const turn = ++latest.current;
      const found = await api.editChords(job.id, chords);
      if (turn === latest.current) setState(found);
    },
  };
}

export function NotesPanel(props: {
  job: Job;
  notes: NotesControl;
  /** The stems are played at a changed pitch; the notes are not. */
  shifted: boolean;
  saving: boolean;
  playhead: Playhead;
  /** One file, or all of them (null). */
  onSave: (file: string | null) => void;
}) {
  const { job, notes, saving, onSave } = props;
  const { state, running, sending } = notes;
  if (!state) return null;
  const { summary } = state;
  return (
    <section className="notes-panel" aria-label={t.notes.heading}>
      <div className="notes-line">
        {running ? (
          <>
            <span className="pitch-progress" role="status">
              {t.notes.running(state.message, percent(state.progress))}
              <progress max={1} value={state.progress} aria-label={t.notes.progress} />
            </span>
            <button type="button" className="button small" disabled={sending} onClick={notes.cancel}>{t.notes.cancel}</button>
          </>
        ) : (
          <>
            <p className={summary ? "muted" : undefined}>{summary ? t.notes.draft : t.notes.intro}</p>
            <button type="button" className={summary ? "button" : "button primary"} disabled={sending} onClick={notes.start}>
              {notes.error ? t.notes.retry : summary ? t.notes.again : t.notes.start}
            </button>
            {summary && (
              <button type="button" className="button primary" disabled={saving} onClick={() => onSave(null)}>{t.notes.downloadAll}</button>
            )}
          </>
        )}
      </div>
      {!running && <Include job={job} notes={notes} />}
      {notes.error && <p className="error-box" role="alert">{notes.error}</p>}
      {props.shifted && <p className="muted">{t.notes.shifted}</p>}
      {summary && !running && <Result job={job} notes={notes} summary={summary} saving={saving} playhead={props.playhead} onSave={onSave} />}
    </section>
  );
}

/** Guitar and piano can be left out: they take several times as long as the rest. */
function Include({ job, notes: { options, setOptions } }: { job: Job; notes: NotesControl }) {
  const parts = slowParts(job.stems);
  if (!parts.length) return null;
  const extra = extraTime(job.source?.duration ?? 0, parts, options);
  return (
    <div className="notes-include" role="group" aria-label={t.notes.include}>
      {parts.map((name) => (
        <label key={name} className="check">
          <input type="checkbox" checked={options[name]} onChange={(e) => setOptions({ ...options, [name]: e.target.checked })} />
          <span>{t.notes.includes[name]}</span>
        </label>
      ))}
      {extra && <p className="muted">{t.notes.extra(extra)} {t.notes.models}</p>}
    </div>
  );
}

function Result(props: { job: Job; notes: NotesControl; summary: NotesSummary; saving: boolean; playhead: Playhead; onSave: (file: string) => void }) {
  const { job, notes, summary, saving, onSave } = props;
  const [view, setView] = useState(loadChordView);
  const changeView = (next: ChordView) => {
    setView(next);
    saveChordView(next);
  };
  return (
    <>
      <dl className="notes-facts">
        {noteFacts(summary).map(({ label, value, note }) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>
              {value}
              {note && <small>{note}</small>}
            </dd>
          </div>
        ))}
      </dl>
      <Fix summary={summary} busy={notes.sending} onApply={notes.correct} />
      {summary.chords.length > 0 ? (
        <Chords job={job} summary={summary} view={view} onView={changeView} playhead={props.playhead} saving={saving} onSave={onSave} onEdit={notes.editChords} />
      ) : (
        <p className="hint">{t.chords.missing}</p>
      )}
      <SheetView job={job} summary={summary} naming={view.naming === "en" ? "en" : "tr"} playhead={props.playhead} />
      <div className="notes-columns">
        <section>
          <h2>{t.notes.files}</h2>
          <ul className="note-files">
            {fileRows(summary).map(({ part, label, count, files }) => (
              <li key={label}>
                <span>
                  <strong>{label}</strong>{" "}
                  {count !== null && <span className="muted num">{t.notes.count(count, part === "davul")}</span>}
                </span>
                <span className="buttons">
                  {files.map((file) => (
                    <button
                      key={file.name}
                      type="button"
                      className="button small"
                      disabled={saving}
                      aria-label={t.notes.download(label, t.notes.kinds[file.kind])}
                      title={t.notes.download(label, t.notes.kinds[file.kind])}
                      onClick={() => onSave(file.name)}
                    >
                      {t.notes.kinds[file.kind]}
                    </button>
                  ))}
                </span>
              </li>
            ))}
          </ul>
        </section>
        {summary.warnings.length > 0 && (
          <section>
            <h2>{t.notes.caveats}</h2>
            <ul className="warning-list">{summary.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
          </section>
        )}
      </div>
    </>
  );
}

const METERS = [3, 4, 6] as const;

/** Tempo, meter, bar start and key set by hand, and the button that applies them. */
function Fix({ summary, busy, onApply }: { summary: NotesSummary; busy: boolean; onApply: (overrides: NotesOverrides) => void }) {
  const given = summary.overrides ?? AUTOMATIC;
  const detected = summary.detected ?? { key: summary.key.name, tempo: summary.tempo, meter: summary.meter };
  const [open, setOpen] = useState(!sameOverrides(given, AUTOMATIC));
  const [form, setForm] = useState(given);
  const [tempo, setTempo] = useState(decimal(tempoOf(given.tempo, detected.tempo)));
  const bpm = readTempo(tempo);
  const beats = form.beats_per_bar ?? Number.parseInt(detected.meter, 10);
  const wanted: NotesOverrides = { ...form, tempo: bpm === null ? null : tempoChoice(bpm, detected.tempo) };
  // A tempo kept from before is not rounded again by showing it.
  if (bpm !== null && tempo === decimal(tempoOf(given.tempo, detected.tempo))) wanted.tempo = given.tempo;
  const shiftBy = (step: number) => setForm({ ...form, bar_shift: form.bar_shift + step });
  const scale = (factor: number) => {
    const next = tempoOf(wanted.tempo, detected.tempo) * factor;
    setTempo(decimal(tempoOf(tempoChoice(next, detected.tempo), detected.tempo)));
  };
  const reset = () => {
    setForm(AUTOMATIC);
    setTempo(decimal(detected.tempo));
  };
  const scaled = (factor: number) => bpm === null || readTempo(String(bpm * factor)) === null;
  const edited = summary.chords.some((c) => c.edited);
  return (
    <details className="fix" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>{t.fix.heading}</summary>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onApply(wanted);
        }}
      >
        <div className="fix-fields">
          <div className="fix-field">
            <label htmlFor="fix-tempo">{t.fix.tempo}</label>
            <span className="fix-tempo">
              <button type="button" className="button small" title={t.fix.half} aria-label={t.fix.half} disabled={scaled(0.5)} onClick={() => scale(0.5)}>½×</button>
              <input id="fix-tempo" className="num" inputMode="decimal" autoComplete="off" value={tempo} aria-invalid={bpm === null} aria-describedby="fix-tempo-note" onChange={(e) => setTempo(e.target.value)} />
              <button type="button" className="button small" title={t.fix.double} aria-label={t.fix.double} disabled={scaled(2)} onClick={() => scale(2)}>2×</button>
            </span>
            <small id="fix-tempo-note" className={bpm === null ? "error-text" : undefined}>{bpm === null ? t.fix.badTempo : t.fix.found(decimal(detected.tempo))}</small>
          </div>
          <label className="fix-field">
            {t.fix.meter}
            <select
              value={form.beats_per_bar ?? ""}
              onChange={(e) => setForm({ ...form, beats_per_bar: (Number(e.target.value) || null) as NotesOverrides["beats_per_bar"], bar_shift: 0 })}
            >
              <option value="">{t.fix.auto(detected.meter)}</option>
              {METERS.map((n) => <option key={n} value={n}>{n}/4</option>)}
            </select>
          </label>
          <div className="fix-field">
            <span>{t.fix.shift}</span>
            <span className="stepper" role="group" aria-label={t.fix.shift}>
              <button type="button" aria-label={t.fix.shiftBack} title={t.fix.shiftBack} disabled={form.bar_shift <= 1 - beats} onClick={() => shiftBy(-1)}>−</button>
              <output>{t.fix.shifted(form.bar_shift)}</output>
              <button type="button" aria-label={t.fix.shiftOn} title={t.fix.shiftOn} disabled={form.bar_shift >= beats - 1} onClick={() => shiftBy(1)}>+</button>
            </span>
          </div>
          <label className="fix-field">
            {t.fix.key}
            <select value={keyValue(form.key)} onChange={(e) => setForm({ ...form, key: readKey(e.target.value) })}>
              <option value="">{t.fix.auto(detected.key)}</option>
              {KEYS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
        </div>
        <div className="fix-actions">
          <button type="submit" className="button small primary" disabled={busy || bpm === null || sameOverrides(wanted, given)}>{t.fix.apply}</button>
          {!sameOverrides(wanted, AUTOMATIC) && <button type="button" className="button small" onClick={reset}>{t.fix.reset}</button>}
          <p className="hint">{summary.detected && t.fix.intro}{edited && movesBeats(wanted, given) && <strong> {t.fix.losesEdits}</strong>}</p>
        </div>
      </form>
    </details>
  );
}

/** The score of one part with its controls; for bass and guitar also the tab as text. */
function SheetView({ job, summary, naming, playhead }: { job: Job; summary: NotesSummary; naming: "tr" | "en"; playhead: Playhead }) {
  const parts = sheetParts(summary);
  const [chosen, setChosen] = useState(parts[0]?.part);
  const [zoom, setZoom] = useState(100);
  const [following, setFollowing] = useState(true);
  const [asText, setAsText] = useState(false);
  const [ready, setReady] = useState(false);
  const [printing, setPrinting] = useState(false);
  const onPrinted = useCallback(() => setPrinting(false), []);
  const shown = parts.find((p) => p.part === chosen);
  if (!shown) return null;
  const synced = summary.measure_starts.length > 0;
  const hasText = summary.files.some((f) => f.kind === "tab" && f.part === shown.part);
  const text = hasText && asText;
  return (
    <section className="sheet">
      <div className="sheet-tools">
        <h2>{t.score.heading}</h2>
        <Segmented
          legend={t.score.part}
          name="score-part"
          value={shown.part}
          options={parts.map(({ part }) => ({ value: part, label: t.notes.parts[part] }))}
          onChange={setChosen}
        />
        {hasText && (
          <button type="button" className="button small" aria-pressed={text} onClick={() => setAsText(!text)}>{t.score.text}</button>
        )}
        {!text && (
          <>
            <span className="stepper" role="group" aria-label={t.score.zoom}>
              <button type="button" aria-label={t.score.zoomOut} title={t.score.zoomOut} disabled={zoomStep(zoom, -1) === zoom} onClick={() => setZoom(zoomStep(zoom, -1))}>−</button>
              <output className="num">%{zoom}</output>
              <button type="button" aria-label={t.score.zoomIn} title={t.score.zoomIn} disabled={zoomStep(zoom, 1) === zoom} onClick={() => setZoom(zoomStep(zoom, 1))}>+</button>
            </span>
            {synced && (
              <label className="check">
                <input type="checkbox" checked={following} onChange={(e) => setFollowing(e.target.checked)} />
                {t.score.follow}
              </label>
            )}
            <button type="button" className="button small sheet-print" title={t.score.printHint} disabled={!ready} onClick={() => setPrinting(true)}>{t.score.print}</button>
          </>
        )}
      </div>
      {text ? (
        <TabText key={shown.part} job={job} part={shown.part} />
      ) : (
        <>
          <Score
            key={shown.part}
            job={job}
            summary={summary}
            part={shown.part}
            file={shown.file.name}
            zoom={zoom}
            following={following}
            naming={naming}
            playhead={playhead}
            printing={printing}
            onPrinted={onPrinted}
            onReady={setReady}
          />
          <p className="hint">{synced ? t.score.seek : t.notes.outdated}</p>
        </>
      )}
    </section>
  );
}

function TabText({ job, part }: { job: Job; part: NotePart }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean | null>(null);

  useEffect(() => {
    let closed = false;
    api.notesTab(job.id, part).then(
      (found) => closed || setText(found),
      (e: unknown) => closed || setError(errorText(e)),
    );
    return () => void (closed = true);
  }, [job.id, part]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text!);
      setCopied(true);
      setTimeout(() => setCopied(null), 2500);
    } catch {
      setCopied(false);
    }
  }

  return (
    <section className="notes-tab">
      <div className="notes-tab-head">
        <h2>{t.notes.tab[part]}</h2>
        <button type="button" className="button small" disabled={text === null} onClick={() => void copy()}>{t.notes.copy}</button>
        <span className="muted" role="status">{copied === null ? "" : copied ? t.notes.copied : t.notes.copyFailed}</span>
      </div>
      {error ? (
        <p className="error-text" role="alert">{error}</p>
      ) : (
        <pre className="tab-text" tabIndex={0} role="region" aria-label={t.notes.tab[part]}>{text ?? t.notes.tabLoading}</pre>
      )}
    </section>
  );
}
