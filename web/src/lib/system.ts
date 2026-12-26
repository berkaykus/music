import { useSyncExternalStore } from "react";
import { api } from "../api/client";
import type { System } from "../api/types";

/** One shared copy of `GET /api/system`; null until known, or when the server does not offer it. */
let current: System | null = null;
let timer = 0;
let asking: Promise<void> | null = null;
const listeners = new Set<() => void>();
const POLL_MS = 1000;

export function setSystem(system: System) {
  current = system;
  for (const listener of listeners) listener();
  // Follow a running installation wherever the user is, also after a reload.
  clearTimeout(timer);
  if (system.gpu_pack.task.state === "running") timer = window.setTimeout(() => void refreshSystem(), POLL_MS);
}

export function refreshSystem(): Promise<void> {
  asking ??= api
    .system()
    .then(setSystem, () => {
      if (current?.gpu_pack.task.state === "running") timer = window.setTimeout(() => void refreshSystem(), POLL_MS * 3);
    })
    .finally(() => (asking = null));
  return asking;
}

/** The folder routes are gone, so this is an ordinary browser page after all. */
export function leaveDesktopMode() {
  if (current?.desktop) setSystem({ ...current, desktop: false });
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export const useSystem = () => useSyncExternalStore(subscribe, () => current);

export type GpuState = "installing" | "broken" | "unusable" | "active" | "restart" | "unsupported" | "error" | "no-card" | "available";

/** The one thing to tell the user about the pack, from the flags the server reports. */
export function gpuState({ gpu_pack: g }: System): GpuState {
  if (g.task.state === "running") return "installing";
  if (g.broken) return "broken";
  if (g.cuda_unavailable) return "unusable";
  if (g.active) return "active";
  if (g.needs_restart) return "restart";
  if (!g.supported) return "unsupported";
  if (g.task.state === "error") return "error";
  if (!g.nvidia_detected) return "no-card";
  return g.installed ? "restart" : "available";
}

/** The downloaded pack unpacks to about 1.6 times its size, next to the download itself. */
export const packSpace = (s: System) => s.gpu_pack.download_mb * 1e6 * 2.6;

/** A long song needs several GB of temporary files on top of its stems. */
export const LOW_SPACE_BYTES = 10e9;
export const lowSpace = (s: System) => s.disk.free_bytes < LOW_SPACE_BYTES;
