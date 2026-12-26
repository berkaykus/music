import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { ExportRequest, FolderExport, Job, Stem } from "../api/types";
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

export async function exportToFolder(jobId: string, body: ExportRequest, folder: string): Promise<FolderExport> {
  try {
    return await api.exportToFolder(jobId, body, folder);
  } catch (e) {
    // Not picked in this server session, not writable, or gone: another one has to be picked.
    if (e instanceof ApiError && (e.status === 403 || e.status === 404)) rememberFolder(null);
    throw e;
  }
}

// ---- one-click saving of a single stem ----
export type StemSave =
  | { kind: "picking" | "busy"; stem: Stem }
  | { kind: "done"; stem: Stem; file: string; folder: string | null; warnings: string[] }
  | { kind: "error"; stem: Stem; message: string };

export function useStemSave(job: Job) {
  const desktop = useSystem()?.desktop ?? false;
  const [state, setState] = useState<StemSave | null>(null);
  const busy = state?.kind === "busy" || state?.kind === "picking";

  async function download(stem: Stem) {
    setState({ kind: "busy", stem });
    const { blob, filename, warnings } = await api.downloadStem(job.id, stem.name);
    const file = filename ?? `${job.title} - ${stem.name}.wav`;
    saveBlob(blob, file);
    setState({ kind: "done", stem, file, folder: null, warnings });
  }

  async function save(stem: Stem) {
    if (busy) return;
    try {
      if (!desktop) return await download(stem);
      let folder = lastFolder();
      if (!folder) {
        setState({ kind: "picking", stem });
        const picked = await pickFolder();
        if (picked === NO_DIALOG) return await download(stem);
        if (!picked) return setState(null);
        folder = picked;
      }
      setState({ kind: "busy", stem });
      const body: ExportRequest = { stems: [stem.name], layout: "separate", format: "wav", bit_depth: "24", sample_rate: null };
      const result = await exportToFolder(job.id, body, folder);
      setState({ kind: "done", stem, file: result.files.join(", "), folder: result.folder, warnings: result.warnings });
    } catch (e) {
      setState({ kind: "error", stem, message: errorText(e) });
    }
  }

  return { state, busy, save, dismiss: () => setState(null) };
}
