import type { ChordEdit, ExportRequest, FolderExport, FolderName, Health, Job, JobOptions, NotePart, NotesRequest, NotesState, PitchSettings, PitchState, Preset, System } from "./types";

const BASE = "/api";

/** How the online build reaches the engine and proves the subscription; see `online/transport.ts`. */
export interface OnlineTransport {
  send(path: string, init?: RequestInit): Promise<Response>;
  signedUrl(path: string): Promise<string>;
  uploadTarget(preset: string): Promise<UploadTarget>;
}
export interface UploadTarget {
  base: string;
  authorization: string;
  /** Called with the status of the finished upload. */
  settled(status: number, code: string | undefined): void;
}
let online: OnlineTransport;
/** Called once before the app is shown; the local build has no such call. */
export const goOnline = (transport: OnlineTransport) => void (online = transport);

/** Server answered with an error; `message` is its `detail` text when there is one. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string | null,
  ) {
    super(detail ?? `HTTP ${status}`);
  }
}

/** `detail` is a string per the contract; FastAPI validation errors send a list instead. */
function detailOf(body: unknown): string | null {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => (d as { msg?: string }).msg ?? "").filter(Boolean).join("; ") || null;
  return null;
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  const res = __ONLINE__ ? await online.send(BASE + path, init) : await fetch(BASE + path, init);
  if (!res.ok) throw new ApiError(res.status, detailOf(await res.json().catch(() => null)));
  return res;
}

/** Online only: audio and the event stream are addressed by URL and do not pass through `request`. */
export const fetchOnline = (url: string, init: RequestInit) => online.send(url, init);
export const streamUrlOnline = (url: string) => online.signedUrl(url);

const get = async <T>(path: string, signal?: AbortSignal) => (await request(path, { signal })).json() as Promise<T>;

const post = (path: string, body?: unknown, signal?: AbortSignal) =>
  request(path, {
    method: "POST",
    ...(body === undefined ? {} : { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }),
    signal,
  });
const putJson = (path: string, body: unknown) =>
  request(path, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
const postForSystem = async (path: string) => (await post(path)).json() as Promise<System>;

export interface Download {
  blob: Blob;
  filename: string | null;
  warnings: string[];
}

const jobPath = (id: string) => `/jobs/${encodeURIComponent(id)}`;
/** The version of an unchanged stem. It is always sent, so an address never stands for two sounds. */
export const ORIGINAL_PITCH = "0";
const notesPath = (id: string) => `${jobPath(id)}/notes`;
const stemPath = (id: string, stem: string) => `${jobPath(id)}/stems/${encodeURIComponent(stem)}`;

export const api = {
  health: () => get<Health>("/health"),
  system: () => get<System>("/system"),
  gpuInstall: () => postForSystem("/system/gpu-pack/install"),
  gpuCancel: () => postForSystem("/system/gpu-pack/cancel"),
  gpuRemove: () => postForSystem("/system/gpu-pack/remove"),
  openFolder: async (target: { which: FolderName } | { path: string }) => void (await post("/system/open-folder", target)),
  pickFolder: async () => ((await (await post("/system/pick-folder")).json()) as { path: string | null }).path,
  exportToFolder: async (id: string, body: ExportRequest, folder: string) =>
    (await post(`${jobPath(id)}/export-to-folder`, { ...body, folder })).json() as Promise<FolderExport>,
  presets: () => get<Preset[]>("/presets"),
  jobs: () => get<Job[]>("/jobs"),
  job: (id: string) => get<Job>(jobPath(id)),
  cancel: async (id: string) => (await post(`${jobPath(id)}/cancel`)).json() as Promise<Job>,
  remove: async (id: string) => void (await request(jobPath(id), { method: "DELETE" })),
  pitch: (id: string) => get<PitchState>(`${jobPath(id)}/pitch`),
  setPitch: async (id: string, settings: PitchSettings) =>
    (await putJson(`${jobPath(id)}/pitch`, settings)).json() as Promise<PitchState>,
  cancelPitch: async (id: string) => (await post(`${jobPath(id)}/pitch/cancel`)).json() as Promise<PitchState>,
  notes: (id: string) => get<NotesState>(notesPath(id)),
  startNotes: async (id: string, options: NotesRequest) => (await post(notesPath(id), options)).json() as Promise<NotesState>,
  cancelNotes: async (id: string) => (await post(`${notesPath(id)}/cancel`)).json() as Promise<NotesState>,
  /** null: back to the chords that were found. */
  editChords: async (id: string, chords: ChordEdit[] | null) => (await putJson(`${notesPath(id)}/chords`, { chords })).json() as Promise<NotesState>,
  notesTab: async (id: string, part: NotePart) => (await request(`${notesPath(id)}/tab?part=${part}`)).text(),
  /** The text of a MusicXML file. */
  notesFile: async (id: string, file: string) => (await request(`${notesPath(id)}/files/${encodeURIComponent(file)}`)).text(),
  /** One file, or all of them as a ZIP. */
  downloadNotes: async (id: string, file: string | null): Promise<Download> => {
    const res = await request(`${notesPath(id)}/${file === null ? "zip" : `files/${encodeURIComponent(file)}`}`);
    return { ...describe(res), blob: await res.blob() };
  },
  notesToFolder: async (id: string, file: string | null, folder: string) =>
    (await post(`${notesPath(id)}/to-folder`, { folder, files: file === null ? null : [file] })).json() as Promise<FolderExport>,
  peaks: async (id: string, stem: string, points: number, version = ORIGINAL_PITCH) =>
    (await get<{ peaks: number[] }>(`${stemPath(id, stem)}/peaks?points=${points}&v=${version}`)).peaks,
  sourcePeaks: async (id: string, points: number) =>
    (await get<{ peaks: number[] }>(`${jobPath(id)}/source/peaks?points=${points}`)).peaks,
  eventsUrl: (id: string) => `${BASE}${jobPath(id)}/events`,
  sourceAudioUrl: (id: string) => `${BASE}${jobPath(id)}/source/audio`,
  stemAudioUrl: (id: string, stem: string, version = ORIGINAL_PITCH) => `${BASE}${stemPath(id, stem)}/audio?v=${version}`,
  downloadStem: async (id: string, stem: string): Promise<Download> => {
    const res = await request(`${stemPath(id, stem)}/download?format=wav&bit_depth=24`);
    return { ...describe(res), blob: await res.blob() };
  },

  /** XMLHttpRequest because fetch reports no upload progress. */
  createJob(file: File, options: JobOptions, onProgress: (fraction: number) => void, signal: AbortSignal): Promise<Job> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("options", JSON.stringify(options));
      form.append("file", file);
      const xhr = new XMLHttpRequest();
      if (!__ONLINE__) xhr.open("POST", `${BASE}/jobs`);
      xhr.responseType = "json";
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      xhr.onload = () =>
        xhr.status === 201 || xhr.status === 200
          ? resolve(xhr.response as Job)
          : reject(new ApiError(xhr.status, detailOf(xhr.response)));
      xhr.onerror = () => reject(new TypeError("network"));
      xhr.onabort = () => reject(new DOMException("aborted", "AbortError"));
      signal.addEventListener("abort", () => xhr.abort());
      if (!__ONLINE__) xhr.send(form);
      else
        online.uploadTarget(options.preset).then((target) => {
          signal.throwIfAborted();
          xhr.open("POST", `${target.base}${BASE}/jobs`);
          xhr.setRequestHeader("authorization", target.authorization);
          xhr.addEventListener("load", () => target.settled(xhr.status, (xhr.response as { code?: string } | null)?.code));
          xhr.addEventListener("error", () => target.settled(0, undefined));
          xhr.send(form);
        }).catch(reject);
    });
  },

  /** Resolves once the whole file has arrived. `onBytes` starts firing when the server has prepared it. */
  async exportJob(
    id: string,
    body: ExportRequest,
    onBytes: (received: number, total: number | null) => void,
    signal: AbortSignal,
  ): Promise<Download> {
    const res = await post(`${jobPath(id)}/export`, body, signal);
    const total = Number(res.headers.get("content-length")) || null;
    let received = 0;
    onBytes(0, total);
    // Counting on the way through lets the browser keep large bodies in blob storage, not on the JS heap.
    const counted = res.body!.pipeThrough(
      new TransformStream<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>({
        transform(chunk, controller) {
          received += chunk.byteLength;
          onBytes(received, total);
          controller.enqueue(chunk);
        },
      }),
    );
    const blob = await new Response(counted).blob();
    return { ...describe(res), blob };
  },
};

const describe = (res: Response) => ({
  filename: filenameFrom(res.headers.get("content-disposition")),
  warnings: warningsFrom(res.headers.get("x-stemlab-warnings")),
});

/** URL-encoded JSON list of messages. A malformed header must not cost the user the file. */
export function warningsFrom(header: string | null): string[] {
  if (!header) return [];
  try {
    const list: unknown = JSON.parse(decodeURIComponent(header));
    return Array.isArray(list) ? list.filter((w): w is string => typeof w === "string") : [];
  } catch {
    return [];
  }
}

export function filenameFrom(disposition: string | null): string | null {
  if (!disposition) return null;
  const extended = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(disposition)?.[1];
  if (extended) {
    try {
      return decodeURIComponent(extended.trim());
    } catch {
      // fall through to the plain parameter
    }
  }
  return /filename\s*=\s*"?([^";]+)"?/i.exec(disposition)?.[1] ?? null;
}
