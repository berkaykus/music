/** Types of the HTTP API described in docs/ARCHITECTURE.md ("Sunucu"). */
export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";

export interface JobOptions {
  preset: string;
  split_drums: boolean;
  split_vocals: boolean;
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
  /** Rough processing time divided by song length, on a CPU. */
  relative_speed: number;
}

export interface Health {
  status: string;
  version: string;
  device: string;
  device_name: string;
  backend: string;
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
}
