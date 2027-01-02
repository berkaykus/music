/** Finding the engine that runs on this computer. */

/** Same number as `API_LEVEL` in `src/stemlab/server/online.py`; raise both on a breaking change. */
export const REQUIRED_API = 1;

export type EngineState =
  | { kind: "searching" }
  | { kind: "missing" }
  /** The browser does not let this site reach the computer. */
  | { kind: "denied" }
  | { kind: "outdated"; version: string }
  | { kind: "ready"; base: string; id: string; version: string };

interface EngineInfo {
  name: string;
  version: string;
  api: number;
  installation_id: string;
}

/** Long enough for the user to answer the browser's question; a closed port fails at once. */
const ANSWER_MS = 60_000;

async function ask(base: string): Promise<EngineInfo | null> {
  try {
    const response = await fetch(`${base}/api/engine`, { signal: AbortSignal.timeout(ANSWER_MS), cache: "no-store" });
    if (!response.ok) return null;
    const info = (await response.json()) as Partial<EngineInfo> | null;
    return info?.name === "stemlab" && typeof info.api === "number" && info.installation_id ? (info as EngineInfo) : null;
  } catch {
    return null;
  }
}

/** Chrome's names for the permission; other browsers reject the question. */
export async function localAccessDenied(): Promise<boolean> {
  for (const name of ["loopback-network", "local-network-access"]) {
    try {
      const status = await navigator.permissions.query({ name: name as PermissionName });
      if (status.state === "denied") return true;
    } catch {
      // unknown name
    }
  }
  return false;
}

export async function findEngine(ports: readonly number[], denied: () => Promise<boolean> = localAccessDenied): Promise<EngineState> {
  for (const port of ports) {
    const base = `http://127.0.0.1:${port}`;
    const info = await ask(base);
    if (!info) continue;
    if (info.api < REQUIRED_API) return { kind: "outdated", version: info.version };
    return { kind: "ready", base, id: info.installation_id, version: info.version };
  }
  return { kind: (await denied()) ? "denied" : "missing" };
}
