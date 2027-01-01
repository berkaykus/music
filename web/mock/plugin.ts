/**
 * Development mock of the stemlab HTTP API (docs/ARCHITECTURE.md, "Sunucu").
 * Active only with `vite --mode mock`; never part of the production bundle.
 * Follows the finished server where the document is silent (409 before "done", delayed cancel…).
 *
 * File names steer the outcome: "*hata*" fails while separating, "*bozuk*" is rejected with 400.
 * "*ilk*" starts with a model download. `POST /api/__mock` merges its JSON body into the system
 * state (e.g. {"desktop":true,"gpu_pack":{"nvidia_detected":true}}); MOCK_DESKTOP=1 starts in desktop mode.
 * {"pick":"cancel"}, {"pick":404} or {"pick":500} sets the answer of the folder dialog.
 * {"install":"fail"} makes the next pack installation fail.
 * {"pitch":"fail"} makes the next pitch change fail.
 * {"notes":"fail"} makes the next note transcription fail; MOCK_NOTES_SECONDS sets its time.
 * MOCK_PITCH_SECONDS sets the time a pitch change takes.
 * MOCK_SECONDS sets the length of the generated song, MOCK_JOB_SECONDS the time a job takes.
 */
import { randomBytes } from "node:crypto";
import { createReadStream, statSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Connect, Plugin } from "vite";
import type { ChordEdit, ExportRequest, Job, JobOptions, NotePart, NotesRequest, NotesState, PitchSettings, PitchState, Preset, Stem, System } from "../src/api/types";
import { notesFiles, notesSummary, notesTab, notesXml } from "./notes.ts";
import { CHILDREN, MAIN, RATE, encode, preview, samples } from "./synth.ts";

const SECONDS = Number(process.env.MOCK_SECONDS ?? 64);
const JOB_SECONDS = Number(process.env.MOCK_JOB_SECONDS ?? 9);

const PITCH_SECONDS = Number(process.env.MOCK_PITCH_SECONDS ?? 4);

const NOTES_SECONDS = Number(process.env.MOCK_NOTES_SECONDS ?? 6);

const LABELS: Record<string, [string, string]> = {
  vocals: ["Vokal", "#e879f9"],
  drums: ["Davul", "#fb923c"],
  bass: ["Bas", "#60a5fa"],
  guitar: ["Gitar", "#4ade80"],
  piano: ["Piyano", "#facc15"],
  other: ["Diğer", "#94a3b8"],
  kick: ["Kick", "#f87171"],
  snare: ["Trampet", "#fdba74"],
  toms: ["Tomlar", "#d97706"],
  hihat: ["Hi-hat", "#fde68a"],
  ride: ["Ride", "#a3e635"],
  crash: ["Crash", "#2dd4bf"],
  lead_vocals: ["Ana vokal", "#f472b6"],
  backing_vocals: ["Geri vokal", "#a78bfa"],
  wind: ["Üflemeliler", "#22d3ee"],
  keys: ["Klavye / synth", "#c084fc"],
  other_rest: ["Diğer (kalan)", "#7c8ba1"],
  sax: ["Saksafon", "#f59e0b"],
  wind_rest: ["Üflemeliler (kalan)", "#5fa8b8"],
};

const PRESETS: Preset[] = [
  { id: "fast", label: "Hızlı", description: "Tek geçiş. Taslak dinleme ve hızlı deneme için.", stems: MAIN, models: ["htdemucs_6s.yaml"], supports_drum_split: false, supports_vocal_split: false, supports_other_split: false, relative_speed: 0.6 },
  { id: "balanced", label: "Dengeli", description: "Altı kanalı tek geçişte, yüksek ayrım kalitesiyle çıkarır.", stems: MAIN, models: ["BS-Roformer-SW.ckpt"], supports_drum_split: true, supports_vocal_split: true, supports_other_split: true, relative_speed: 3 },
  { id: "studio", label: "Stüdyo", description: "Önce vokali ayrı bir modelle çıkarır, sonra kalan enstrümanları ayırır.", stems: MAIN, models: ["vocals.ckpt", "BS-Roformer-SW.ckpt"], supports_drum_split: true, supports_vocal_split: true, supports_other_split: true, relative_speed: 5.5 },
];

const STAGES: [stage: string, message: string, weight: number][] = [
  ["decode", "Dosya okunuyor…", 0.08],
  ["separate", "Enstrümanlar ayrılıyor…", 0.6],
  ["split_drums", "Davul parçaları ayrılıyor…", 0.12],
  ["split_vocals", "Vokal, ana ve geri vokal olarak ayrılıyor…", 0.12],
  ["split_other", "Diğer enstrümanlar ayrılıyor…", 0.12],
  ["finalize", "Kanallar yazılıyor…", 0.08],
];

/** Splitting stage → the stem it divides. */
const SPLITS = { split_drums: "drums", split_vocals: "vocals", split_other: "other" } as const;
const splits = (options: JobOptions, stage: string) => (options.auto_split && stage !== "split_drums") || options[stage as keyof typeof SPLITS];

const CANCELLING = "İptal ediliyor…";
const system: System = {
  version: "0.1.0", desktop: process.env.MOCK_DESKTOP === "1", device: "cpu", device_name: "Mock CPU", backend: "mock",
  paths: {
    data: "C:\\Users\\Deniz\\AppData\\Local\\stemlab\\data",
    models: "C:\\Users\\Deniz\\AppData\\Local\\stemlab\\models",
    logs: "C:\\Users\\Deniz\\AppData\\Local\\stemlab\\logs",
  },
  disk: { jobs_bytes: 4_812_000_000, models_bytes: 1_730_000_000, free_bytes: 182_000_000_000 },
  gpu_pack: {
    supported: true, nvidia_detected: false, gpu_name: null, installed: false, active: false, needs_restart: false,
    cuda_unavailable: false, broken: false, version: null, download_mb: 2600, task: { state: "idle", progress: 0, message: "" },
  },
};
let pick: "ok" | "cancel" | number = "ok";
let failInstall = false;
let install: NodeJS.Timeout | undefined;
/** Folders handed out by pick-folder in this session, and the files written to each. */
const folders = new Map<string, Set<string>>();

function startInstall() {
  const { gpu_pack: pack } = system;
  pack.task = { state: "running", progress: 0, message: "NVIDIA hızlandırma paketi indiriliyor…" };
  install = setInterval(() => {
    pack.task.progress = Math.min(1, pack.task.progress + 0.05);
    pack.task.message = "NVIDIA hızlandırma paketi indiriliyor ve kuruluyor…";
    if (failInstall && pack.task.progress > 0.3) {
      failInstall = false;
      pack.task = { state: "error", progress: 0.3, message: "NVIDIA hızlandırma paketi kurulamadı. İnternet bağlantısını ve boş disk alanını denetleyip yeniden deneyin.\nERROR: Could not find a version that satisfies the requirement torch" };
      clearInterval(install);
    } else if (pack.task.progress >= 1) {
      pack.task = { state: "done", progress: 1, message: "Kuruldu." };
      Object.assign(pack, { installed: true, needs_restart: true, version: "2.11.0+cu128" });
      clearInterval(install);
    }
  }, 400);
}

async function systemApi(req: IncomingMessage, res: ServerResponse, path: string) {
  const { gpu_pack: pack } = system;
  if (path === "/system") return json(res, 200, system);
  if (path === "/system/gpu-pack/install") {
    if (pack.task.state === "running") return json(res, 409, { detail: "Kurulum zaten sürüyor." });
    startInstall();
    return json(res, 202, system);
  }
  if (path === "/system/gpu-pack/cancel") {
    clearInterval(install);
    pack.task.message = "İptal ediliyor…";
    install = setTimeout(() => {
      pack.task = { state: "cancelled", progress: 0, message: "Kurulum iptal edildi." };
    }, 1500);
    return json(res, 200, system);
  }
  if (path === "/system/gpu-pack/remove") {
    Object.assign(pack, { installed: false, needs_restart: false, cuda_unavailable: false, broken: false, version: null, task: { state: "idle", progress: 0, message: "" } });
    return json(res, 200, system);
  }
  if (!system.desktop) return json(res, 404, { detail: "Bu işlem yalnızca masaüstü uygulamasında kullanılabilir." });
  if (path === "/system/pick-folder") {
    if (typeof pick === "number") return json(res, pick, { detail: pick === 404 ? "Not Found" : "Klasör seçme penceresi açılamadı." });
    await new Promise((r) => setTimeout(r, 2500));
    if (pick === "cancel") return json(res, 200, { path: null });
    const folder = "D:\\Müzik\\Kanallar\\Yeni albüm çalışmaları";
    if (!folders.has(folder)) folders.set(folder, new Set());
    return json(res, 200, { path: folder });
  }
  if (path === "/system/open-folder") {
    const body = JSON.parse((await readBody(req)).toString()) as { which?: string; path?: string };
    if (body.path && !folders.has(body.path)) return json(res, 403, { detail: "Bu klasör açılamaz." });
    return res.writeHead(204).end();
  }
  return json(res, 404, { detail: "Not Found" });
}

const jobs = new Map<string, Job>();
/** Jobs asked to stop while running; the runner notices at its next step, like the real engine. */
const stopping = new Set<string>();
const listeners = new Map<string, Set<ServerResponse>>();
/** Stems whose preview is missing, as `<job>/<stem>`. */
const BROKEN = new Set<string>();
let running: string | null = null;

const finished = (job: Job) => ["done", "error", "cancelled"].includes(job.status);

function stem(name: string, parent: string | null): Stem {
  const pcm = samples(name, SECONDS);
  let peak = 0;
  let power = 0;
  for (const v of pcm) {
    peak = Math.max(peak, Math.abs(v));
    power += v * v;
  }
  const silent = peak < 1e-4;
  const [label, color] = LABELS[name]!;
  return { name, label, parent, peak, rms_db: silent ? -120 : 10 * Math.log10(power / pcm.length), silent, color };
}

function finish(job: Job, elapsed: number) {
  const parts = (name: string): Stem[] => (CHILDREN[name] ?? []).flatMap((child) => [stem(child, name), ...parts(child)]);
  const divided = Object.entries(SPLITS).filter(([stage]) => splits(job.options, stage)).map(([, name]) => name as string);
  // Like the engine: main stems first, parts after them.
  const stems = [...MAIN.map((name) => stem(name, null)), ...MAIN.filter((name) => divided.includes(name)).flatMap(parts)];
  Object.assign(job, {
    status: "done", progress: 1, stage: "finalize", message: "Tamamlandı", stems,
    finished_at: new Date().toISOString(),
    result: { device: "cpu", models: PRESETS.find((p) => p.id === job.options.preset)!.models, elapsed_seconds: elapsed, reconstruction_error_db: -138.4, warnings: [] },
  } satisfies Partial<Job>);
}

function publish(job: Job) {
  for (const res of listeners.get(job.id) ?? []) {
    res.write(`event: job\ndata: ${JSON.stringify(job)}\n\n`);
    if (finished(job)) res.end();
  }
  if (finished(job)) listeners.delete(job.id);
}

function queueChanged() {
  if (running === null) {
    const next = [...jobs.values()].find((j) => j.status === "queued");
    if (next) void run(next);
  }
  let position = 1;
  for (const job of jobs.values())
    if (job.status === "queued") {
      job.queue_position = position++;
      publish(job);
    }
}

async function run(job: Job) {
  running = job.id;
  Object.assign(job, { status: "running", queue_position: 0, started_at: new Date().toISOString() });
  const stages = STAGES.filter(([s]) => !s.startsWith("split_") || splits(job.options, s));
  const total = stages.reduce((a, s) => a + s[2], 0);
  const started = Date.now();
  while (job.status === "running") {
    if (stopping.delete(job.id)) {
      Object.assign(job, { status: "cancelled", message: "İptal edildi", finished_at: new Date().toISOString() });
      break;
    }
    const p = Math.min(1, (Date.now() - started) / 1000 / JOB_SECONDS);
    let acc = 0;
    const current = stages.find((s) => (acc += s[2] / total) > p) ?? stages.at(-1)!;
    Object.assign(job, { progress: Math.min(0.99, p), stage: current[0], message: job.message === CANCELLING ? CANCELLING : current[1] });
    if (job.filename.includes("ilk") && p > 0.1 && p < 0.6 && job.message !== CANCELLING) job.message = `Model indiriliyor (%${Math.round((p - 0.1) * 40) * 5}, 699 MB)…`;
    if (job.filename.includes("hata") && p > 0.4) {
      Object.assign(job, { status: "error", finished_at: new Date().toISOString(), error: "Ayırma yarıda kaldı: ekran kartı belleği yetersiz (gereken 7,2 GB, boş 3,9 GB). Hızlı ön ayarı deneyin ya da işlemci ile çalıştırın." });
      break;
    }
    if (p >= 1) {
      finish(job, (Date.now() - started) / 1000);
      break;
    }
    publish(job);
    await new Promise((r) => setTimeout(r, 250));
  }
  if (jobs.has(job.id)) publish(job);
  running = null;
  queueChanged();
}

function create(filename: string, options: JobOptions, created = new Date()): Job {
  const job: Job = {
    id: randomBytes(6).toString("hex"),
    filename, title: filename.replace(/\.[^.]+$/, ""),
    status: "queued", progress: 0, stage: "decode", message: "Sırada bekliyor", queue_position: 1,
    created_at: created.toISOString(), started_at: null, finished_at: null, options,
    source: { duration: SECONDS, sample_rate: RATE, channels: 2, codec: "mp3", bit_depth: null },
    stems: [], result: null, error: null,
  };
  jobs.set(job.id, job);
  return job;
}

function seed() {
  const day = 86400_000;
  const whole = { auto_split: false, split_drums: false, split_vocals: false, split_other: false };
  const split = { ...whole, preset: "studio", auto_split: true };
  const a = create("Gece Yolculuğu (demo).wav", split, new Date(Date.now() - 2 * day));
  finish(a, 812);
  const b = create("prova_kaydi_03.m4a", { ...whole, preset: "balanced" }, new Date(Date.now() - day));
  finish(b, 331);
  BROKEN.add(`${b.id}/guitar`);
  b.result!.warnings.push("Gitar kanalının önizlemesi hazırlanamadı; kanal dışa aktarılabilir.");
  const c = create("canli-kayit.flac", { ...whole, preset: "studio" }, new Date(Date.now() - day / 2));
  Object.assign(c, { status: "error", progress: 0.31, error: "Sunucu yeniden başlatıldı, iş yarıda kaldı.", finished_at: c.created_at });
}

interface PitchRun { applied: PitchSettings; requested: PitchSettings; started: number | null; error: string }
const pitches = new Map<string, PitchRun>();
let failPitch = false;

const versionsOf = (job: Job, { semitones, preserve_voice }: PitchSettings) =>
  Object.fromEntries(
    job.stems
      .filter((s) => !s.silent && semitones[s.name])
      .map((s) => {
        const cents = Math.round(semitones[s.name]! * 100);
        const voice = s.name === "vocals" || s.parent === "vocals";
        return [s.name, `${cents > 0 ? "p" : "m"}${Math.abs(cents)}${voice && preserve_voice ? "f" : ""}`];
      }),
  );

/** State of the pitch change; a run that has taken its time is finished here. */
function pitchOf(job: Job): { run: PitchRun; state: PitchState } {
  const none = { semitones: {}, preserve_voice: true };
  const run = pitches.get(job.id) ?? { applied: none, requested: none, started: null, error: "" };
  pitches.set(job.id, run);
  let progress = run.started === null ? 1 : (Date.now() - run.started) / 1000 / PITCH_SECONDS;
  if (run.started !== null && failPitch && progress > 0.4) {
    failPitch = false;
    Object.assign(run, { started: null, error: "Ton değiştirilemedi (Bas): Ses dosyası yazılamadı." });
  } else if (run.started !== null && progress >= 1) Object.assign(run, { started: null, applied: run.requested });
  progress = Math.min(1, progress);
  const rendering = run.started !== null;
  return {
    run,
    state: {
      state: rendering ? "rendering" : run.error ? "error" : "idle",
      progress, message: rendering ? "Ton değiştiriliyor" : run.error,
      applied: run.applied, requested: run.requested, versions: versionsOf(job, run.applied),
    },
  };
}

async function pitchApi(req: IncomingMessage, res: ServerResponse, job: Job, cancel: boolean) {
  const { run, state } = pitchOf(job);
  if (cancel) Object.assign(run, { requested: run.applied, started: null, error: "" });
  else if (req.method === "PUT") {
    const body = JSON.parse((await readBody(req)).toString()) as PitchSettings;
    const wrong = Object.entries(body.semitones).find(([name, v]) => !job.stems.some((s) => s.name === name) || Math.abs(v) > 12);
    if (wrong) return json(res, 422, { detail: `${LABELS[wrong[0]]?.[0] ?? wrong[0]}: ton değişikliği -12 ile +12 yarım ton arasında olmalı.` });
    const next = versionsOf(job, body);
    const work = Object.entries(next).some(([name, v]) => state.versions[name] !== v);
    Object.assign(run, { requested: body, error: "", ...(work ? { started: Date.now() } : { applied: body, started: null }) });
  } else return json(res, 200, state);
  return json(res, 200, pitchOf(job).state);
}

interface NotesRun { started: number | null; ready: boolean; error: string; options: NotesRequest; made: NotesRequest; edits: ChordEdit[] | null }
const noteRuns = new Map<string, NotesRun>();
let failNotes = false;

const NOTE_STAGES: [from: number, message: string][] = [
  [0.8, "Piyano notaları yazılıyor"], [0.45, "Gitar notaları yazılıyor"], [0.4, "Model indiriliyor (%40, 99 MB)…"],
  [0.35, "Davul notaları yazılıyor"], [0.25, "Vokal notaları yazılıyor"], [0.15, "Bas notaları yazılıyor"], [0, "Ton, tempo ve ölçü bulunuyor"],
];

function notesOf(job: Job): { run: NotesRun; state: NotesState } {
  const run = noteRuns.get(job.id) ?? { started: null, ready: false, error: "", options: { guitar: true, piano: true }, made: { guitar: true, piano: true }, edits: null };
  noteRuns.set(job.id, run);
  const progress = run.started === null ? 0 : (Date.now() - run.started) / 1000 / NOTES_SECONDS;
  if (run.started !== null && failNotes && progress > 0.6) {
    failNotes = false;
    Object.assign(run, { started: null, error: "Nota çıkarılamadı: Ses dosyası okunamadı." });
  } else if (progress >= 1) Object.assign(run, { started: null, ready: true, made: run.options, edits: null });
  const running = run.started !== null;
  return {
    run,
    state: {
      state: running ? "running" : run.error ? "error" : run.ready ? "ready" : "idle",
      progress: running ? progress : run.ready && !run.error ? 1 : 0,
      message: running ? NOTE_STAGES.find(([from]) => progress >= from)![1] : run.error,
      summary: run.ready ? notesSummary(job.title, run.made, run.made.overrides, run.edits) : null,
    },
  };
}

async function notesApi(req: IncomingMessage, res: ServerResponse, job: Job, rest: string) {
  const { run, state } = notesOf(job);
  if (rest === "" && req.method === "GET") return json(res, 200, state);
  if (rest === "" || rest === "cancel") {
    if (rest) Object.assign(run, { started: null, error: "" });
    else if (run.started === null) Object.assign(run, { started: Date.now(), error: "", options: JSON.parse((await readBody(req)).toString() || '{"guitar":true,"piano":true}') });
    return json(res, 200, notesOf(job).state);
  }
  if (rest === "to-folder" && !system.desktop) return json(res, 404, { detail: "Bu işlem yalnızca masaüstü uygulamasında kullanılabilir." });
  if (!run.ready) return json(res, 409, { detail: "Bu şarkının notaları henüz çıkarılmadı." });
  if (rest === "chords") {
    run.edits = (JSON.parse((await readBody(req)).toString()) as { chords: ChordEdit[] | null }).chords;
    return json(res, 200, notesOf(job).state);
  }
  if (rest === "tab") {
    const part = new URL(req.url!, "http://mock").searchParams.get("part") as NotePart | null;
    return res.writeHead(200, { "content-type": "text/plain; charset=utf-8" }).end(notesTab(job.title, part ?? "bas"));
  }
  if (rest === "zip") return attachment(res, `${job.title} - notalar.zip`, "application/zip", EMPTY_ZIP);
  const names = notesFiles(job.title, run.made).map((f) => f.name);
  if (rest === "to-folder") {
    const body = JSON.parse((await readBody(req)).toString()) as { folder: string; files: string[] | null };
    if (!folders.has(body.folder)) return json(res, 403, { detail: "Bu klasör bu oturumda seçilmedi. Önce klasörü seçin." });
    return json(res, 200, { folder: body.folder, files: body.files ?? names, warnings: [] });
  }
  const file = notesFiles(job.title, run.made).find((f) => f.name === decodeURIComponent(rest.replace(/^files\//, "")));
  if (!file) return json(res, 404, { detail: "Böyle bir nota dosyası yok." });
  const text = file.kind === "tab" ? notesTab(job.title, file.part!) : file.kind === "musicxml" ? notesXml(job.title, file.part!) : file.name;
  return attachment(res, file.name, "application/octet-stream", Buffer.from(text));
}

const EMPTY_ZIP = Buffer.concat([Buffer.from("PK\x05\x06"), Buffer.alloc(18)]);

const readBody = (req: IncomingMessage) =>
  new Promise<Buffer>((resolve, reject) => {
    const parts: Buffer[] = [];
    req.on("data", (c: Buffer) => parts.push(c)).on("end", () => resolve(Buffer.concat(parts))).on("error", reject);
  });

function json(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
}

function sendFile(req: IncomingMessage, res: ServerResponse, file: string) {
  const size = statSync(file).size;
  const range = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? "");
  const start = range ? Number(range[1]) : 0;
  const end = range?.[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
  res.writeHead(range ? 206 : 200, {
    "content-type": "audio/mpeg", "accept-ranges": "bytes", "content-length": end - start + 1,
    ...(range ? { "content-range": `bytes ${start}-${end}/${size}` } : {}),
  });
  createReadStream(file, { start, end }).pipe(res);
}

function attachment(res: ServerResponse, name: string, type: string, body: Buffer) {
  res.writeHead(200, {
    "content-type": type, "content-length": body.length,
    "content-disposition": `attachment; filename="export"; filename*=UTF-8''${encodeURIComponent(name)}`,
  }).end(body);
}

function peaksOf(name: string, points: number): number[] {
  const pcm = samples(name, SECONDS);
  const step = pcm.length / points;
  return Array.from({ length: points }, (_, i) => {
    let p = 0;
    for (let j = Math.floor(i * step); j < (i + 1) * step; j++) p = Math.max(p, Math.abs(pcm[j] ?? 0));
    return Number(Math.min(1, p).toFixed(4));
  });
}

async function api(req: IncomingMessage, res: ServerResponse, url: URL) {
  const path = url.pathname.replace(/^\/api/, "");
  const method = req.method ?? "GET";
  if (path === "/health") return json(res, 200, { status: "ok", version: "0.1.0", device: system.device, device_name: system.device_name, backend: "mock" });
  if (path === "/__mock") {
    const { gpu_pack, disk, install: next, pick: answer, pitch, notes, ...rest } = JSON.parse((await readBody(req)).toString());
    pick = answer ?? "ok";
    failInstall = next === "fail";
    failPitch = pitch === "fail";
    failNotes = notes === "fail";
    clearInterval(install);
    Object.assign(system, rest);
    Object.assign(system.disk, disk);
    Object.assign(system.gpu_pack, gpu_pack);
    return json(res, 200, system);
  }
  if (path === "/system" || path.startsWith("/system/")) return systemApi(req, res, path);
  if (path === "/presets") return json(res, 200, PRESETS);
  if (path === "/jobs" && method === "GET")
    return json(res, 200, [...jobs.values()].sort((a, b) => b.created_at.localeCompare(a.created_at)));
  if (path === "/jobs" && method === "POST") {
    const body = (await readBody(req)).toString("latin1");
    const utf8 = (s: string) => Buffer.from(s, "latin1").toString("utf8");
    const filename = utf8(/name="file"; filename="([^"]*)"/.exec(body)?.[1] ?? "");
    const options = /name="options"\r\n(?:[^\r]+\r\n)*\r\n([^\r]*)/.exec(body)?.[1];
    if (!filename || !options) return json(res, 422, { detail: "file ve options alanları gerekli" });
    if (filename.includes("bozuk")) return json(res, 400, { detail: "Bu dosya okunamadı: içinde ses akışı bulunamadı." });
    const job = create(filename, JSON.parse(options) as JobOptions);
    queueChanged();
    return json(res, 201, job);
  }

  const match = /^\/jobs\/(\w+)(?:\/(.*))?$/.exec(path);
  const job = match && jobs.get(match[1]!);
  if (!match || !job) return json(res, 404, { detail: "İş bulunamadı." });
  const rest = match[2] ?? "";

  if (!rest && method === "GET") return json(res, 200, job);
  if (!rest && method === "DELETE") {
    if (!finished(job)) Object.assign(job, { status: "cancelled" });
    publish(job);
    jobs.delete(job.id);
    return res.writeHead(204).end();
  }
  if (rest === "cancel" && method === "POST") {
    if (job.status === "running") {
      setTimeout(() => stopping.add(job.id), 1500);
      job.message = CANCELLING;
      publish(job);
    } else if (job.status === "queued") {
      Object.assign(job, { status: "cancelled", message: "İptal edildi", finished_at: new Date().toISOString() });
      publish(job);
      queueChanged();
    }
    return json(res, 200, job);
  }
  if (rest === "events") {
    res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
    res.write(`event: job\ndata: ${JSON.stringify(job)}\n\n`);
    if (finished(job)) return res.end();
    const set = listeners.get(job.id) ?? new Set();
    listeners.set(job.id, set.add(res));
    req.on("close", () => set.delete(res));
    return;
  }
  if (job.status !== "done") return json(res, 409, { detail: "İş henüz tamamlanmadı." });
  if (rest === "source/audio") return sendFile(req, res, preview("source", SECONDS));
  if (rest === "source/peaks") {
    const points = Number(url.searchParams.get("points") ?? 1200);
    return json(res, 200, { points, peaks: peaksOf("source", points) });
  }
  if (rest === "pitch" || rest === "pitch/cancel") return pitchApi(req, res, job, rest !== "pitch");
  if (rest === "notes" || rest.startsWith("notes/")) return notesApi(req, res, job, rest.slice("notes/".length));
  const part = /^stems\/(\w+)\/(audio|peaks|download)$/.exec(rest);
  if (part) {
    const [, name, kind] = part as unknown as [string, string, string];
    if (!job.stems.some((s) => s.name === name)) return json(res, 404, { detail: "Kanal bulunamadı." });
    if (kind === "audio" && BROKEN.has(`${job.id}/${name}`)) return json(res, 404, { detail: "Önizleme yok." });
    const { state } = pitchOf(job);
    const asked = url.searchParams.get("v") ?? state.versions[name] ?? "0";
    if (asked !== "0" && asked !== state.versions[name]) return json(res, 404, { detail: "Kanalın istenen ton sürümü artık yok." });
    if (kind === "audio") return sendFile(req, res, preview(name, SECONDS, asked === "0" ? 0 : state.applied.semitones[name]));
    if (kind === "peaks") {
      const points = Number(url.searchParams.get("points") ?? 1200);
      return json(res, 200, { points, peaks: peaksOf(name, points) });
    }
    return attachment(res, `${job.title} - ${LABELS[name]![0]}.wav`, "audio/wav", encode(samples(name, SECONDS), ["-ac", "2", "-c:a", "pcm_s24le", "-f", "wav", "-"]));
  }
  if ((rest === "export" || rest === "export-to-folder") && method === "POST") {
    const toFolder = rest === "export-to-folder";
    if (toFolder && !system.desktop) return json(res, 404, { detail: "Bu işlem yalnızca masaüstü uygulamasında kullanılabilir." });
    const body = JSON.parse((await readBody(req)).toString()) as ExportRequest & { folder?: string };
    const written = folders.get(body.folder ?? "");
    if (toFolder && !written) return json(res, 403, { detail: "Bu klasör bu oturumda seçilmedi. Klasörü yeniden seçin." });
    const parentOf = (name: string) => job.stems.find((s) => s.name === name)?.parent;
    for (const name of body.layout === "separate" ? [] : body.stems)
      for (let up = parentOf(name); up; up = parentOf(up))
        if (body.stems.includes(up)) return json(res, 422, { detail: `${LABELS[name]![0]}, ${LABELS[up]![0]} kanalının parçasıdır; ikisi aynı dosyaya birlikte konursa ses iki kez girer. Birini seçimden çıkarın.` });
    const known = body.stems.every((name) => job.stems.some((s) => s.name === name));
    if (!known) return json(res, 422, { detail: "Bilinmeyen kanal." });
    if (body.layout === "multichannel" && !["wav", "flac"].includes(body.format))
      return json(res, 422, { detail: "Çok kanallı dosya yalnızca WAV ya da FLAC olabilir." });
    if (body.layout === "multichannel" && body.format === "flac" && body.stems.length * 2 > 8)
      return json(res, 422, { detail: "FLAC en çok 8 ses kanalı taşır." });
    if (Object.values(body.gains_db ?? {}).some((g) => g === null || g < -120 || g > 24))
      return json(res, 422, { detail: "Kazanç -120 ile +24 dB arasında olmalı." });
    await new Promise((r) => setTimeout(r, 2500));
    const warnings = body.layout === "mixdown" && body.bit_depth !== "32f"
      ? ["Miks 0 dBFS'yi 2,1 dB aşıyordu; kırpılmaması için bütün miks -2,4 dB kısıldı."]
      : body.layout === "separate" && body.stems.includes("drums") && body.bit_depth !== "32f"
        ? ["drums: tepe düzeyi +0,8 dBFS, 0 dBFS üstü kırpıldı. Kayıpsız aktarım için WAV 32 bit kayan nokta seçin."]
        : [];
    if (toFolder) {
      const names = body.layout === "separate" ? body.stems : [body.layout === "mixdown" ? "mix" : "multitrack"];
      const files = names.map((n) => {
        let file = `${job.title} - ${n}.${body.format}`;
        for (let i = 2; written!.has(file); i++) file = `${job.title} - ${n} (${i}).${body.format}`;
        written!.add(file);
        return file;
      });
      return json(res, 200, { folder: body.folder, files, warnings });
    }
    if (warnings.length) res.setHeader("x-stemlab-warnings", encodeURIComponent(JSON.stringify(warnings)));
    if (body.layout === "separate" && body.stems.length !== 1)
      return attachment(res, `${job.title}.zip`, "application/zip", EMPTY_ZIP);
    return attachment(res, `${job.title}.${body.format}`, "application/octet-stream", Buffer.alloc(4096));
  }
  return json(res, 404, { detail: "Not Found" });
}

export function mockApi(): Plugin {
  seed();
  const middleware: Connect.NextHandleFunction = (req, res, next) => {
    const url = new URL(req.url ?? "/", "http://mock");
    if (!url.pathname.startsWith("/api/")) return next();
    api(req, res, url).catch((error: unknown) => json(res, 500, { detail: String(error) }));
  };
  return {
    name: "stemlab-mock-api",
    configureServer: (server) => void server.middlewares.use(middleware),
    configurePreviewServer: (server) => void server.middlewares.use(middleware),
  };
}
