import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { ExportFormat, ExportLayout, FolderExport, Job } from "../api/types";
import { partsOf, rootsOf, treeRows } from "../audio/mix";
import {
  BITRATES,
  FORMATS,
  LAYOUTS,
  SAMPLE_RATES,
  bitDepthsFor,
  buildRequest,
  formatAllowed,
  isLossy,
  normalize,
  sampleRateAllowed,
  toggleStem,
  withoutDoubles,
  type ExportChoice,
} from "../lib/export-rules";
import { bytes, clock, db, errorText, khz } from "../lib/format";
import { useLeaveWarning, useNow } from "../lib/hooks";
import { NO_DIALOG, exportToFolder, lastFolder, pickFolder, saveBlob } from "../lib/save";
import { useSystem } from "../lib/system";
import { t } from "../strings";
import { OpenFolderButton, Warnings } from "./SaveNotice";
import { Dialog, Segmented } from "./ui";

type Phase = { kind: "idle" } | { kind: "busy"; since: number; received: number | null } | { kind: "picking" }
  | { kind: "done"; name: string; warnings: string[] }
  | { kind: "written"; result: FolderExport };

interface Props {
  job: Job;
  levels: Record<string, number>;
  /** The pitch change now in use, as one line; empty when there is none. */
  pitch: string;
  /** A pitch change is set but not in the audio yet. */
  pitchPending: boolean;
  onClose: () => void;
}

export function ExportDialog({ job, levels, pitch, pitchPending, onClose }: Props) {
  const rows = treeRows(job.stems);
  const stems = rows.map((r) => r.stem); // every part right after its stem, in the list and in the request
  const desktop = useSystem()?.desktop ?? false;
  const [folder, setFolder] = useState(lastFolder);
  const main = rootsOf(stems).filter((s) => !s.silent).map((s) => s.name);
  const [picked, setPicked] = useState<string[]>(main);
  const [raw, setRaw] = useState<ExportChoice>({ layout: "separate", format: "wav", bitDepth: "24", sampleRate: null, bitrate: 320 });
  const [withPitch, setWithPitch] = useState(true);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const picking = phase.kind === "picking";
  const busy = phase.kind === "busy" || picking;
  const now = useNow(busy);
  useLeaveWarning(busy);
  useEffect(() => () => abort.current?.abort(), []);

  // On a low window the result would otherwise appear below the visible part of the dialog.
  const outcome = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (error || phase.kind === "written" || phase.kind === "done") outcome.current?.scrollIntoView({ block: "end" });
  }, [error, phase.kind]);

  const mixdown = raw.layout === "mixdown";
  const selected = withoutDoubles(stems, picked, raw.layout);
  const count = mixdown ? Object.values(levels).filter((l) => l !== -Infinity).length : selected.length;
  const choice = normalize(raw, count);
  const set = (patch: Partial<ExportChoice>) => {
    setRaw(normalize({ ...choice, ...patch }, count));
    setPhase({ kind: "idle" });
  };
  const lossy = isLossy(choice.format);
  const multi = choice.layout === "multichannel";
  const flacBlocked = multi && !formatAllowed("flac", "multichannel", count);

  const toggle = (name: string, on: boolean) => {
    setPicked(toggleStem(stems, selected, name, on, choice.layout));
    setPhase({ kind: "idle" });
  };
  const choose = (names: string[]) => {
    setPicked(names);
    setPhase({ kind: "idle" });
  };

  // The parts replace their whole stem. "All" holds both, which only separate files can.
  const parts = partsOf(stems).map((s) => s.name);
  const all = stems.filter((s) => !s.silent).map((s) => s.name);
  const nested = rows.some((r) => r.depth > 0);

  async function choosePath(): Promise<string | null | typeof NO_DIALOG> {
    setError(null);
    setPhase({ kind: "picking" });
    try {
      const path = await pickFolder();
      if (path && path !== NO_DIALOG) setFolder(path);
      return path;
    } catch (e) {
      setError(errorText(e));
      return null;
    } finally {
      setPhase({ kind: "idle" });
    }
  }

  async function submitToFolder() {
    const target = folder ?? (await choosePath());
    if (target === NO_DIALOG) return submit();
    if (!target) return;
    setError(null);
    setPhase({ kind: "busy", since: Date.now(), received: null });
    try {
      const result = await exportToFolder(job.id, buildRequest(choice, selected, levels, withPitch), target);
      setPhase({ kind: "written", result });
    } catch (e) {
      setPhase({ kind: "idle" });
      setFolder(lastFolder()); // forgotten when the server no longer accepts it
      setError(errorText(e));
    }
  }

  async function submit() {
    setError(null);
    setPhase({ kind: "busy", since: Date.now(), received: null });
    abort.current = new AbortController();
    try {
      const body = buildRequest(choice, selected, levels, withPitch);
      const { blob, filename, warnings } = await api.exportJob(
        job.id,
        body,
        (received) => setPhase((p) => (p.kind === "busy" ? { ...p, received } : p)),
        abort.current.signal,
      );
      const zip = choice.layout === "separate" && body.stems.length > 1;
      const name = filename ?? `${job.title}.${zip ? "zip" : choice.format}`;
      saveBlob(blob, name);
      setPhase({ kind: "done", name, warnings });
    } catch (e) {
      setPhase({ kind: "idle" });
      if (!abort.current.signal.aborted) setError(errorText(e));
    }
  }

  return (
    <Dialog title={t.export.heading} className="export" locked={busy} onClose={onClose}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void (desktop ? submitToFolder() : submit());
        }}
      >
        <fieldset className="plain" disabled={busy}>
          <fieldset className="layouts">
            <legend className="field-label">{t.export.layout}</legend>
            {LAYOUTS.map((layout: ExportLayout) => (
              <label key={layout} className="layout-option">
                <input type="radio" name="layout" checked={choice.layout === layout} onChange={() => set({ layout })} />
                <span>
                  <strong>{t.export.layouts[layout]![0]}</strong>
                  <small>{t.export.layouts[layout]![1]}</small>
                </span>
              </label>
            ))}
          </fieldset>

          <fieldset className="export-stems">
            <legend className="field-label">{t.export.stems}</legend>
            {mixdown ? (
              <p className="muted">{t.export.fromMixer}</p>
            ) : (
              <p className="select-links">
                <button type="button" className="link" onClick={() => choose(main)}>{t.export.selectMain}</button>
                {nested && <button type="button" className="link" onClick={() => choose(parts)}>{t.export.selectParts}</button>}
                {nested && !multi && <button type="button" className="link" onClick={() => choose(all)}>{t.export.selectAll}</button>}
                <button type="button" className="link" onClick={() => choose([])}>{t.export.selectNone}</button>
              </p>
            )}
            <ul>
              {rows.map(({ stem: s, depth }) => {
                const level = levels[s.name]!;
                const on = mixdown ? level !== -Infinity : selected.includes(s.name);
                return (
                  <li key={s.name} style={{ paddingLeft: depth * 26 }} data-off={(mixdown && !on) || undefined}>
                    <label className="check">
                      {!mixdown && <input type="checkbox" checked={on} onChange={(e) => toggle(s.name, e.target.checked)} />}
                      <i className="swatch" style={{ background: s.color }} />
                      <span>{s.label}</span>
                      {s.silent && <small>{t.export.empty}</small>}
                      {mixdown && !s.silent && <small className="num">{on ? `${db(level)} dB` : t.export.excluded}</small>}
                    </label>
                  </li>
                );
              })}
            </ul>
          </fieldset>

          {(pitch || pitchPending) && (
            <div className="export-pitch">
              {pitch && (
                <>
                  <span className="export-pitch-value">{t.export.pitch(withPitch ? pitch : t.pitch.none)}</span>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={withPitch}
                      onChange={(e) => {
                        setWithPitch(e.target.checked);
                        setPhase({ kind: "idle" });
                      }}
                    />
                    <span>{t.export.withPitch}</span>
                  </label>
                </>
              )}
              {pitchPending && <p className="hint">{t.export.pitchPending}</p>}
            </div>
          )}

          <div className="export-format">
            <Segmented
              legend={t.export.format}
              showLegend
              name="format"
              value={choice.format}
              options={FORMATS.map((f: ExportFormat) => ({
                value: f,
                label: f.toUpperCase(),
                disabled: !formatAllowed(f, choice.layout, count),
              }))}
              onChange={(format) => set({ format })}
            />
            {multi && nested && <p className="hint">{t.export.noDoubles}</p>}
            {multi && <p className="hint">{flacBlocked ? t.export.flacLimit : t.export.multiFormats}</p>}
            {lossy ? (
              <Segmented
                legend={t.export.bitrate}
                showLegend
                name="bitrate"
                value={String(choice.bitrate)}
                options={BITRATES.map((b) => ({ value: String(b), label: `${b} kb/sn` }))}
                onChange={(b) => set({ bitrate: Number(b) })}
              />
            ) : (
              <Segmented
                legend={t.export.depth}
                showLegend
                name="depth"
                value={choice.bitDepth}
                options={bitDepthsFor(choice.format).map((d) => ({ value: d, label: t.export.depths[d]! }))}
                onChange={(bitDepth) => set({ bitDepth })}
              />
            )}
            <label className="select-field">
              <span className="field-label">{t.export.rate}</span>
              <select
                value={choice.sampleRate ?? ""}
                onChange={(e) => set({ sampleRate: e.target.value ? Number(e.target.value) : null })}
              >
                <option value="">{t.export.rateSource(job.source ? khz(job.source.sample_rate) : "")}</option>
                {SAMPLE_RATES.map((r) => (
                  <option key={r} value={r} disabled={!sampleRateAllowed(choice.format, r)}>{khz(r)}</option>
                ))}
              </select>
            </label>
            {choice.format === "mp3" && <p className="hint">{t.export.mp3Rate}</p>}
            {mixdown && (lossy || choice.bitDepth !== "32f") && <p className="hint">{t.export.clipNote}</p>}
          </div>
        </fieldset>

        {desktop && (
          <div className="target">
            <span className="field-label">{t.export.folder}</span>
            <span className={folder ? "path" : "muted"}>{folder ?? t.export.noFolder}</span>
            <button type="button" className="button small" disabled={busy} onClick={async () => {
                if ((await choosePath()) === NO_DIALOG) setError(t.export.noDialog);
              }}>
              {folder ? t.export.changeFolder : t.export.pickFolder}
            </button>
          </div>
        )}
        <div className="outcome" ref={outcome}>
        {phase.kind === "written" && (
          <div className="written" role="status">
            <p>{t.export.written(phase.result.files.length)}</p>
            <ul className="files">{phase.result.files.map((f) => <li key={f}>{f}</li>)}</ul>
            <Warnings list={phase.result.warnings} />
            <div className="actions"><OpenFolderButton target={{ path: phase.result.folder }} /></div>
          </div>
        )}
        {phase.kind === "done" && phase.warnings.length > 0 && (
          <div className="written" role="status"><Warnings list={phase.warnings} /></div>
        )}
        {error && <p className="error-box" role="alert">{error}</p>}
        </div>
        <div className="dialog-actions">
          <div className="export-state" role="status">
            {phase.kind === "busy" && (
              <>
                <span>
                  {desktop ? t.export.writing : phase.received === null ? t.export.preparing : t.export.receiving(bytes(phase.received))}{" "}
                  <span className="num" aria-hidden="true">{clock((now - phase.since) / 1000)}</span>
                </span>
                <progress aria-label={t.export.preparing} />
                {phase.received === null && <small>{t.export.preparingHint}</small>}
              </>
            )}
            {picking && t.save.picking}
            {phase.kind === "done" && t.export.done(phase.name)}
            {phase.kind === "written" && t.export.written(phase.result.files.length)}
            {phase.kind === "idle" && (count ? t.export.summary(count) : mixdown ? t.export.noneAudible : t.export.noneSelected)}
          </div>
          {/* Writing to a folder cannot be stopped: the contract has no route for it. */}
          {busy ? !desktop && (
            <button type="button" className="button" onClick={() => abort.current?.abort()}>{t.export.abort}</button>
          ) : (
            <>
              <button type="button" className="button" onClick={onClose}>{t.export.close}</button>
              <button type="submit" className="button primary" disabled={count === 0}>{t.export.submit}</button>
            </>
          )}
        </div>
      </form>
    </Dialog>
  );
}
