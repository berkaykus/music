import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Job, Preset } from "../api/types";
import { partsOf } from "../audio/mix";
import { DeleteJob } from "../components/DeleteJob";
import { Icon } from "../components/ui";
import { bytes, clock, decimal, errorText, percent, when } from "../lib/format";
import { isActive, useJobs, useLeaveWarning } from "../lib/hooks";
import { Link, jobUrl, navigate } from "../lib/router";
import { canSplit, jobOptions, loadSplit, saveSplit, type SplitChoice } from "../lib/split-choice";
import { gpuState, lowSpace, useSystem } from "../lib/system";
import { t } from "../strings";

const DEFAULT_PRESET = "balanced";

export function HomePage({ device, onSettings }: { device: string | undefined; onSettings: () => void }) {
  return (
    <main className="page home">
      <Notice onSettings={onSettings} />
      <UploadForm device={device} />
      <History />
    </main>
  );
}

/** At most one line: what stands in the way of a job first, then what would speed it up. */
function Notice({ onSettings }: { onSettings: () => void }) {
  const system = useSystem();
  if (!system) return null;
  const state = gpuState(system);
  const text = lowSpace(system)
    ? t.storage.notice(bytes(system.disk.free_bytes))
    : __ONLINE__ || !system.gpu_pack.nvidia_detected
      ? null
      : state === "available" || state === "error"
        ? t.gpu.noticeAvailable
        : state === "installing"
          ? t.gpu.noticeInstalling(percent(system.gpu_pack.task.progress))
          : state === "broken"
            ? t.gpu.noticeBroken
            : state === "unusable"
              ? t.gpu.noticeUnusable
              : state === "restart"
                ? t.gpu.noticeRestart
                : null;
  if (!text) return null;
  return (
    <p className="notice-line">
      {text} <button type="button" className="link" onClick={onSettings}>{t.settings.open}</button>
    </p>
  );
}

function usePresets() {
  const [presets, setPresets] = useState<Preset[] | null>(null);
  const [error, setError] = useState(false);
  const load = useCallback(() => {
    setError(false);
    api.presets().then(setPresets, () => setError(true));
  }, []);
  useEffect(load, [load]);
  return { presets, error, load };
}

/** Accepts a file dropped anywhere on the page. */
function useFileDrop(onFiles: (files: FileList) => void) {
  const [over, setOver] = useState(false);
  const callback = useRef(onFiles);
  callback.current = onFiles;
  useEffect(() => {
    let depth = 0;
    const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes("Files") ?? false;
    const enter = (e: DragEvent) => {
      if (hasFiles(e) && ++depth === 1) setOver(true);
    };
    const leave = (e: DragEvent) => {
      if (hasFiles(e) && --depth <= 0) {
        depth = 0;
        setOver(false);
      }
    };
    const move = (e: DragEvent) => hasFiles(e) && e.preventDefault();
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setOver(false);
      if (e.dataTransfer!.files.length) callback.current(e.dataTransfer!.files);
    };
    addEventListener("dragenter", enter);
    addEventListener("dragleave", leave);
    addEventListener("dragover", move);
    addEventListener("drop", drop);
    return () => {
      removeEventListener("dragenter", enter);
      removeEventListener("dragleave", leave);
      removeEventListener("dragover", move);
      removeEventListener("drop", drop);
    };
  }, []);
  return over;
}

function UploadForm({ device }: { device: string | undefined }) {
  const { presets, error: presetsFailed, load } = usePresets();
  const [file, setFile] = useState<File | null>(null);
  const [several, setSeveral] = useState(false);
  const [presetId, setPresetId] = useState<string | null>(null);
  const [split, setSplit] = useState(loadSplit);
  const [sent, setSent] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const upload = useRef<AbortController | null>(null);
  const busy = sent !== null;

  const take = (files: FileList) => {
    if (busy) return;
    setFile(files[0]!);
    setSeveral(files.length > 1);
    setError(null);
  };
  const over = useFileDrop(take);
  useLeaveWarning(busy);
  useEffect(() => () => upload.current?.abort(), []);

  // "studio" gains very little over this one for about three times the processing time.
  const preset =
    presets?.find((p) => p.id === presetId) ?? presets?.find((p) => p.id === DEFAULT_PRESET) ?? presets?.[0] ?? null;

  const changeSplit = (patch: Partial<SplitChoice>) => {
    const next = { ...split, ...patch };
    setSplit(next);
    saveSplit(next);
  };

  const parts = [
    { key: "drums", available: preset?.supports_drum_split, label: t.upload.splitDrums, hint: t.upload.splitDrumsHint },
    { key: "vocals", available: preset?.supports_vocal_split, label: t.upload.splitVocals, hint: t.upload.splitVocalsHint },
    { key: "other", available: preset?.supports_other_split, label: t.upload.splitOther, hint: t.upload.splitOtherHint },
  ] as const;

  async function submit() {
    if (!file || !preset || busy) return;
    setError(null);
    setSent(0);
    upload.current = new AbortController();
    try {
      const job = await api.createJob(file, jobOptions(preset, split), setSent, upload.current.signal);
      navigate(jobUrl(job.id));
    } catch (e) {
      if (!(e instanceof DOMException)) setError(errorText(e));
      setSent(null);
    }
  }

  return (
    <form
      className="upload"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <h1>{t.upload.heading}</h1>
      <div className="drop" data-over={over || undefined} data-filled={file ? true : undefined}>
        <input
          ref={input}
          type="file"
          accept="audio/*,video/*,.flac,.aif,.aiff,.opus,.ogg,.m4a,.wav,.mp3"
          className="sr-only"
          tabIndex={-1}
          aria-hidden="true"
          onChange={(e) => {
            if (e.target.files?.length) take(e.target.files);
            e.target.value = "";
          }}
        />
        {file ? (
          <p className="drop-file">
            <strong>{file.name}</strong>
            <span>{over ? t.upload.dropNow : several ? t.upload.onlyOne : bytes(file.size)}</span>
          </p>
        ) : (
          <p className="drop-file">
            <strong>{over ? t.upload.dropNow : t.upload.drop}</strong>
            <span>{t.upload.formats}</span>
          </p>
        )}
        <button type="button" className="button" disabled={busy} onClick={() => input.current!.click()}>
          {file ? t.upload.change : t.upload.pick}
        </button>
      </div>

      <fieldset className="presets" disabled={busy}>
        <legend className="field-label">{t.upload.preset}</legend>
        {presets?.map((p) => (
          <label key={p.id} className="preset">
            <input type="radio" name="preset" checked={p === preset} onChange={() => setPresetId(p.id)} />
            <span className="preset-text">
              <strong>{p.label}</strong>
              <span>{p.description}</span>
            </span>
            {device === "cpu" && p.relative_speed > 0 && (
              <span className="preset-cost">{t.upload.cpuCost(decimal(p.relative_speed))}</span>
            )}
          </label>
        ))}
        {!presets && !presetsFailed && <p className="muted">{t.upload.presetsLoading}</p>}
        {presetsFailed && (
          <p className="error-text" role="alert">
            {t.upload.presetsFailed}{" "}
            <button type="button" className="link" onClick={load}>{t.upload.retry}</button>
          </p>
        )}
      </fieldset>

      {preset && (
        <fieldset className="splits" disabled={busy}>
          <legend className="field-label">{t.upload.splits}</legend>
          {canSplit(preset) ? (
            <div>
              {(["auto", "manual"] as const).map((mode) => (
                <label key={mode} className="preset">
                  <input type="radio" name="split" checked={split.mode === mode} onChange={() => changeSplit({ mode })} />
                  <span className="preset-text">
                    <strong>{mode === "auto" ? t.upload.splitAuto : t.upload.splitManual}</strong>
                    <span>{mode === "auto" ? t.upload.splitAutoHint : t.upload.splitManualHint}</span>
                  </span>
                </label>
              ))}
              {parts.some((part) => part.available && (split.mode === "manual" || part.key === "drums")) && (
                <div className="split-parts" role="group" aria-label={t.upload.splitManual}>
                  {parts.filter((part) => part.available && (split.mode === "manual" || part.key === "drums")).map((part) => (
                    <label key={part.key} className="check">
                      <input
                        type="checkbox"
                        checked={split[part.key]}
                        onChange={(e) => changeSplit({ [part.key]: e.target.checked })}
                      />
                      <span>
                        {part.label}
                        <small>{part.hint}</small>
                      </span>
                    </label>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <p className="muted">{t.upload.noSplits(preset.label)}</p>
          )}
        </fieldset>
      )}

      {error && <p className="error-box" role="alert">{error}</p>}
      <div className="submit-row">
        {busy ? (
          <>
            <div className="upload-state" role="status">
              <span>{sent < 1 ? t.upload.uploading(percent(sent)) : t.upload.checking}</span>
              <progress max={1} value={sent < 1 ? sent : undefined} aria-label={t.upload.uploading("")} />
            </div>
            <button type="button" className="button" onClick={() => upload.current?.abort()}>{t.upload.cancel}</button>
          </>
        ) : (
          <>
            <button type="submit" className="button primary large" disabled={!file || !preset}>{t.upload.start}</button>
            {!file && <span className="muted">{t.upload.startHint}</span>}
          </>
        )}
      </div>
    </form>
  );
}

function History() {
  const { jobs, failed, refresh } = useJobs();
  const [deleting, setDeleting] = useState<Job | null>(null);
  return (
    <section className="history" aria-labelledby="history-title">
      <h2 id="history-title">{t.history.heading}</h2>
      {failed && <p className="error-text">{t.history.failed}</p>}
      {!jobs && !failed && <p className="muted">{t.history.loading}</p>}
      {jobs?.length === 0 && <p className="muted">{t.history.empty}</p>}
      <ul>
        {jobs?.map((job) => (
          <li key={job.id}>
            <Link href={jobUrl(job.id)} className="history-link">
              <strong>{job.title}</strong>
              <span className="history-meta">
                <span className={`status ${job.status}`}>
                  {t.status[job.status]}
                  {job.status === "running" && ` ${percent(job.progress)}`}
                </span>
                {job.source && <span>{clock(job.source.duration)}</span>}
                {job.stems.length > 0 && <span>{t.history.channels(partsOf(job.stems).length)}</span>}
                <span>{when(job.created_at)}</span>
              </span>
              {isActive(job) && <progress max={1} value={job.progress} aria-hidden="true" />}
            </Link>
            <button
              type="button"
              className="icon-button"
              aria-label={t.history.remove(job.title)}
              title={t.history.confirm}
              onClick={() => setDeleting(job)}
            >
              <Icon name="trash" />
            </button>
          </li>
        ))}
      </ul>
      {deleting && (
        <DeleteJob
          job={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            setDeleting(null);
            void refresh();
          }}
        />
      )}
    </section>
  );
}
