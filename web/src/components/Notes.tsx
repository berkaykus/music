import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Job, NotesState, NotesSummary } from "../api/types";
import { errorText, percent } from "../lib/format";
import { fileRows, noteFacts } from "../lib/notes";
import { t } from "../strings";

const POLL_MS = 700;

export interface NotesControl {
  /** null until the server has answered, and on a server without this feature. */
  state: NotesState | null;
  running: boolean;
  sending: boolean;
  error: string | null;
  start: () => void;
  cancel: () => void;
}

/** Note transcription of one job, followed while it runs. */
export function useNotes(job: Job): NotesControl {
  const [state, setState] = useState<NotesState | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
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
    start: () => void send(api.startNotes(job.id)),
    cancel: () => void send(api.cancelNotes(job.id)),
  };
}

export function NotesPanel(props: {
  job: Job;
  notes: NotesControl;
  /** The stems are played at a changed pitch; the notes are not. */
  shifted: boolean;
  saving: boolean;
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
      {notes.error && <p className="error-box" role="alert">{notes.error}</p>}
      {props.shifted && <p className="muted">{t.notes.shifted}</p>}
      {summary && !running && <Result job={job} summary={summary} saving={saving} onSave={onSave} />}
    </section>
  );
}

function Result({ job, summary, saving, onSave }: { job: Job; summary: NotesSummary; saving: boolean; onSave: (file: string) => void }) {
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
      {summary.files.some((f) => f.kind === "tab") && <BassTab job={job} />}
    </>
  );
}

function BassTab({ job }: { job: Job }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean | null>(null);

  useEffect(() => {
    let closed = false;
    api.notesTab(job.id).then(
      (found) => closed || setText(found),
      (e: unknown) => closed || setError(errorText(e)),
    );
    return () => void (closed = true);
  }, [job.id]);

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
        <h2>{t.notes.tab}</h2>
        <button type="button" className="button small" disabled={text === null} onClick={() => void copy()}>{t.notes.copy}</button>
        <span className="muted" role="status">{copied === null ? "" : copied ? t.notes.copied : t.notes.copyFailed}</span>
      </div>
      {error ? (
        <p className="error-text" role="alert">{error}</p>
      ) : (
        <pre className="tab-text" tabIndex={0} role="region" aria-label={t.notes.tab}>{text ?? t.notes.tabLoading}</pre>
      )}
    </section>
  );
}
