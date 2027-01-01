/** Types of the HTTP API described in docs/ARCHITECTURE.md ("Sunucu"). */
export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";

export interface JobOptions {
  preset: string;
  /** The server splits every stem that is not empty; the three flags below are then ignored. */
  auto_split: boolean;
  split_drums: boolean;
  split_vocals: boolean;
  split_other: boolean;
}

export interface Stem {
  name: string;
  label: string;
  parent: string | null;
  peak: number;
  rms_db: number;
  silent: boolean;
  color: string;
}

export interface SourceInfo {
  duration: number;
  sample_rate: number;
  channels: number;
  codec: string;
  bit_depth: number | null;
}

export interface JobResult {
  device: string;
  models: string[];
  elapsed_seconds: number;
  reconstruction_error_db: number;
  warnings: string[];
}

export interface Job {
  id: string;
  filename: string;
  title: string;
  status: JobStatus;
  progress: number;
  stage: string;
  message: string;
  queue_position: number;
  created_at: string;
  /** null while the job waits in the queue. */
  started_at: string | null;
  finished_at: string | null;
  options: JobOptions;
  source: SourceInfo | null;
  stems: Stem[];
  result: JobResult | null;
  error: string | null;
}

export interface Preset {
  id: string;
  label: string;
  description: string;
  stems: string[];
  models: string[];
  supports_drum_split: boolean;
  supports_vocal_split: boolean;
  supports_other_split: boolean;
  /** Rough processing time divided by song length, on a CPU. */
  relative_speed: number;
}

export interface Health {
  status: string;
  version: string;
  device: string;
  device_name: string;
  backend: string;
  /** false while the device is still being detected (older servers omit it) */
  ready?: boolean;
}

export type ExportFormat = "wav" | "flac" | "aiff" | "mp3" | "m4a" | "ogg";
export type BitDepth = "16" | "24" | "32f";
export type ExportLayout = "separate" | "multichannel" | "mixdown";

export interface ExportRequest {
  stems: string[];
  format: ExportFormat;
  bit_depth?: BitDepth;
  sample_rate: number | null;
  bitrate_kbps?: number;
  layout: ExportLayout;
  gains_db?: Record<string, number>;
  /** false: without the pitch change. */
  pitch?: boolean;
}

export interface PitchSettings {
  /** Stem name → semitones; a stem that is absent keeps its pitch. */
  semitones: Record<string, number>;
  /** Keeps the voice colour of the vocal stems. */
  preserve_voice: boolean;
}

/** `GET /api/jobs/{id}/pitch` */
export interface PitchState {
  state: "idle" | "rendering" | "error";
  progress: number;
  message: string;
  /** What is played and exported now. */
  applied: PitchSettings;
  /** The last request; differs from `applied` while it is rendered or after it failed. */
  requested: PitchSettings;
  /** Stems whose audio is changed → version to put in their URLs. */
  versions: Record<string, string>;
}

export type NotePart = "bas" | "vokal" | "davul" | "gitar" | "piyano";

/** Body of `POST /api/jobs/{id}/notes`: the parts that take long. Without effect when the stem is missing. */
export interface NotesOptions {
  guitar: boolean;
  piano: boolean;
}

/** Values set by hand; null = found in the recording. */
export interface NotesOverrides {
  /** Beats per minute; "half" and "double" refer to the detected tempo. */
  tempo: number | "half" | "double" | null;
  beats_per_bar: 3 | 4 | 6 | null;
  /** The bar lines move this many beats later. */
  bar_shift: number;
  /** tonic: 0 = C … 11 = B. */
  key: { tonic: number; mode: "major" | "minor" } | null;
}

export interface NotesRequest extends NotesOptions {
  overrides?: NotesOverrides;
  /** Take the notes of the previous result instead of listening again; they do not depend on tempo, meter or key. */
  reuse?: boolean;
}

/** One entry of `PUT /api/jobs/{id}/notes/chords`; the place follows from the lengths before it. */
export interface ChordEdit {
  beats: number;
  /** 0 = C … 11 = B; null = no chord. */
  root: number | null;
  quality: string;
  bass: number | null;
}

export interface NoteFile {
  name: string;
  /** null: covers the whole song. */
  part: NotePart | null;
  kind: "midi" | "musicxml" | "tab" | "chords" | "info";
  bytes: number;
}

/** Names come twice: as heard, and reduced to major, minor or "5". "N": no clear chord. */
export interface Chord {
  start: number;
  end: number;
  /** Position in `measure_starts`. */
  measure: number;
  /** Inside the measure, from 0. */
  beat: number;
  /** Can reach into the next measures. */
  beats: number;
  name_tr: string;
  name_en: string;
  /** Roman numeral; ends with "*" when the chord has a tone outside the key. */
  degree: string;
  simple_tr: string;
  simple_en: string;
  simple_degree: string;
  /** 0..1, of the reduced and of the full name. */
  confidence: number;
  detail_confidence: number;
  /** false: the full name is doubtful. */
  sure: boolean;
  root: number | null;
  /** "min", "sus4", "maj7" …; "N" without a chord. */
  quality: string;
  bass: number | null;
  /** Changed by hand. */
  edited: boolean;
}

export interface NotesSummary {
  key: { name: string; score: number };
  /** 0..1, distance to the runner-up. */
  key_confidence: number;
  /** Runner-up keys, best first. */
  alternatives: { name: string; score: number }[];
  tempo: number;
  /** The half or double reading that also fits. */
  tempo_alternative: number | null;
  tempo_steady: boolean;
  meter: string;
  meter_is_guess: boolean;
  /** Start of every measure of the MusicXML files, in seconds; empty in results of an older version. */
  measure_starts: number[];
  /** Beats of an incomplete first measure, which then has the number 0; 0 = none. */
  pickup_beats: number;
  /** Without gaps; empty in results of an older version. */
  chords: Chord[];
  tuning_hz: number;
  tuning_cents: number;
  overrides: NotesOverrides;
  /** What was found in the recording, whatever was set by hand; null in results of an older version. */
  detected: { key: string; tempo: number; meter: string } | null;
  /** The chords can be edited; not in results of an older version. */
  correctable: boolean;
  /** Chords edited by hand were given up because the tempo or meter changed. */
  edits_dropped: boolean;
  /** Bass, vocals and drums always (0 = nothing was written); guitar and piano only when written. */
  parts: { name: NotePart; count: number }[];
  warnings: string[];
  files: NoteFile[];
}

/** `GET /api/jobs/{id}/notes` */
export interface NotesState {
  state: "idle" | "running" | "ready" | "error";
  progress: number;
  message: string;
  /** The finished result; the previous one stays while it is made again. */
  summary: NotesSummary | null;
}

/** `GET /api/system` */
export interface System {
  version: string;
  /** Running inside the desktop window: files are written to a folder instead of downloaded. */
  desktop: boolean;
  device: string;
  device_name: string;
  backend: string;
  paths: { data: string; models: string; logs: string };
  disk: { jobs_bytes: number; models_bytes: number; free_bytes: number };
  gpu_pack: {
    supported: boolean;
    nvidia_detected: boolean;
    gpu_name: string | null;
    installed: boolean;
    active: boolean;
    needs_restart: boolean;
    /** Installed and loaded, but CUDA does not work, e.g. because of an old driver. Absent on older servers. */
    cuda_unavailable?: boolean;
    /** Installed, but could not be loaded when the program started. Absent on older servers. */
    broken?: boolean;
    version: string | null;
    download_mb: number;
    task: { state: "idle" | "running" | "done" | "error" | "cancelled"; progress: number; message: string };
  };
}

export type FolderName = keyof System["paths"];

export interface FolderExport {
  folder: string;
  files: string[];
  warnings: string[];
}
