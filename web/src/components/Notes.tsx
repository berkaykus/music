import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Job, NotePart, NotesOptions, NotesState, NotesSummary } from "../api/types";
import { loadChordView, saveChordView, type ChordView } from "../lib/chords";
import { errorText, percent } from "../lib/format";
import { extraTime, fileRows, noteFacts, slowParts } from "../lib/notes";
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
    start: () => void send(api.startNotes(job.id, options)),
    cancel: () => void send(api.cancelNotes(job.id)),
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
      {summary && !running && <Result job={job} summary={summary} saving={saving} playhead={props.playhead} onSave={onSave} />}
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

function Result(props: { job: Job; summary: NotesSummary; saving: boolean; playhead: Playhead; onSave: (file: string) => void }) {
  const { job, summary, saving, onSave } = props;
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
      {summary.chords.length > 0 ? (
        <Chords job={job} summary={summary} view={view} onView={changeView} playhead={props.playhead} saving={saving} onSave={onSave} />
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
