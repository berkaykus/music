import { useState } from "react";
import { ApiError, api, type Download } from "../api/client";
import type { ExportRequest, FolderExport, Job, Stem } from "../api/types";
import { t } from "../strings";
import { errorText } from "./format";
import { leaveDesktopMode, useSystem } from "./system";

/** Hands a finished file to the browser's downloads. */
export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  // The browser reads the blob after click() returns; release it well after that.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

const KEY = "stemlab.folder";

// ---- target folder (desktop window only) ----
// Kept for the session: the server accepts only folders picked since it started.
export function lastFolder(): string | null {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function rememberFolder(path: string | null) {
  try {
    if (path) sessionStorage.setItem(KEY, path);
    else sessionStorage.removeItem(KEY);
  } catch {
    // the folder is then asked for again
  }
}

let picking: Promise<string | null | typeof NO_DIALOG> | null = null;

/** The server has no native window to show a folder dialog in: files are downloaded instead. */
export const NO_DIALOG = Symbol("no folder dialog");

/**
 * Opens the native dialog. It can stay open for minutes; a second call joins the first.
 * Resolves with null when the user cancels it, and rejects when it could not be shown.
 */
export function pickFolder(): Promise<string | null | typeof NO_DIALOG> {
  picking ??= api
    .pickFolder()
    .then((path) => {
      if (path) rememberFolder(path);
      return path;
    })
    .catch((e: unknown): typeof NO_DIALOG => {
      if (!(e instanceof ApiError && e.status === 404)) throw e;
      leaveDesktopMode();
      return NO_DIALOG;
    })
    .finally(() => (picking = null));
  return picking;
}

export const exportToFolder = (jobId: string, body: ExportRequest, folder: string): Promise<FolderExport> =>
  checkFolder(api.exportToFolder(jobId, body, folder));

async function checkFolder(writing: Promise<FolderExport>): Promise<FolderExport> {
  try {
    return await writing;
  } catch (e) {
    // Not picked in this server session, not writable, or gone: another one has to be picked.
    if (e instanceof ApiError && (e.status === 403 || e.status === 404)) rememberFolder(null);
    throw e;
  }
}

// ---- one-click saving of a stem or of note files ----
/** `label` names what is saved in the messages. */
export type SaveState =
  | { kind: "picking" | "busy"; label: string }
  | { kind: "done"; label: string; file: string; folder: string | null; warnings: string[] }
  | { kind: "error"; label: string; message: string };

interface Saving {
  label: string;
  download: () => Promise<Download>;
  /** Used when the server gives the download no name. */
  name: string;
  toFolder: (folder: string) => Promise<FolderExport>;
}

export function useSave(job: Job) {
  const desktop = useSystem()?.desktop ?? false;
  const [state, setState] = useState<SaveState | null>(null);
  const busy = state?.kind === "busy" || state?.kind === "picking";

  async function download({ label, download, name }: Saving) {
    setState({ kind: "busy", label });
    const { blob, filename, warnings } = await download();
    const file = filename ?? name;
    saveBlob(blob, file);
    setState({ kind: "done", label, file, folder: null, warnings });
  }

  async function save(what: Saving) {
    if (busy) return;
    const { label } = what;
    try {
      if (!desktop) return await download(what);
      let folder = lastFolder();
      if (!folder) {
        setState({ kind: "picking", label });
        const picked = await pickFolder();
        if (picked === NO_DIALOG) return await download(what);
        if (!picked) return setState(null);
        folder = picked;
      }
      setState({ kind: "busy", label });
      const result = await checkFolder(what.toFolder(folder));
      const file = result.files.length > 1 ? t.save.files(result.files.length) : result.files.join();
      setState({ kind: "done", label, file, folder: result.folder, warnings: result.warnings });
    } catch (e) {
      setState({ kind: "error", label, message: errorText(e) });
    }
  }

  return {
    state,
    busy,
    saveStem: (stem: Stem) =>
      save({
        label: stem.label,
        name: `${job.title} - ${stem.name}.wav`,
        download: () => api.downloadStem(job.id, stem.name),
        toFolder: (folder) =>
          api.exportToFolder(job.id, { stems: [stem.name], layout: "separate", format: "wav", bit_depth: "24", sample_rate: null }, folder),
      }),
    /** One note file, or all of them (null). */
    saveNotes: (file: string | null) =>
      save({
        label: file ?? t.notes.heading,
        name: file ?? `${job.title} - notalar.zip`,
        download: () => api.downloadNotes(job.id, file),
        toFolder: (folder) => api.notesToFolder(job.id, file, folder),
      }),
    dismiss: () => setState(null),
  };
}
