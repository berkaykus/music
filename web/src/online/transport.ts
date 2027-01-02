/**
 * The online counterpart of a plain `fetch("/api/…")`: every request goes to the engine on this
 * computer and carries a permit from the site. `api/client.ts` is the only caller;
 * it is handed over in `Shell.tsx`, so the local build contains none of this.
 */
import { ApiError, type UploadTarget } from "../api/client";
import { online as o } from "../strings";
import { FakeAuth, SupabaseAuth, type Auth } from "./auth";
import { findEngine, type EngineState } from "./engine";
import { PermitManager, type Feature, type IssuedPermit } from "./permits";
import { Store } from "./store";

const ports = () => String(import.meta.env.VITE_STEMLAB_ENGINE_PORTS ?? "47615").split(",").map(Number).filter(Boolean);

export interface Plan {
  id: string;
  label: string;
  features: Feature[];
}
export interface Upgrade {
  reason: "plan" | "limit";
  feature: Feature;
  limit?: number;
}

let auth: Auth | null = null;
/** Created on first use, so merely loading the module touches nothing. */
export const getAuth = (): Auth =>
  (auth ??=
    import.meta.env.VITE_STEMLAB_AUTH === "fake"
      ? new FakeAuth(sessionStorage)
      : new SupabaseAuth(String(import.meta.env.VITE_SUPABASE_URL ?? ""), String(import.meta.env.VITE_SUPABASE_ANON_KEY ?? ""), localStorage));

export const engine = /* @__PURE__ */ new Store<EngineState>({ kind: "searching" });
export const plan = /* @__PURE__ */ new Store<Plan | null>(null);
export const upgrade = /* @__PURE__ */ new Store<Upgrade | null>(null);
const permits = /* @__PURE__ */ new PermitManager(requestPermit);

let searching: Promise<void> | null = null;
/** Looks for the engine again. The current state stays until the answer is known. */
export function searchEngine(): Promise<void> {
  return (searching ??= findEngine(ports())
    .then((found) => {
      const before = engine.get();
      if (found.kind === "ready" && before.kind === "ready" && found.id === before.id && found.base === before.base) return;
      permits.clear();
      engine.set(found);
    })
    .finally(() => (searching = null)));
}

export function forgetAccount() {
  permits.clear();
  plan.set(null);
  upgrade.set(null);
}

/** An empty text: the upgrade window already says it, no error is shown next to the button. */
const SAID = "";

function refuse(status: number, feature: Feature, limit?: number): never {
  upgrade.set({ reason: status === 429 ? "limit" : "plan", feature, ...(limit === undefined ? {} : { limit }) });
  throw new ApiError(status, SAID);
}

async function askSite(engineId: string, feature: Feature | null, renew: boolean): Promise<Response> {
  const token = await getAuth().token(renew).catch((e: Error) => {
    throw new ApiError(0, e.message);
  });
  if (!token) throw new ApiError(401, o.errors.signedOut);
  try {
    return await fetch("/api/permit", {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify({ engineId, feature }),
    });
  } catch {
    throw new ApiError(0, o.errors.site);
  }
}

async function requestPermit(feature: Feature | null): Promise<IssuedPermit> {
  const current = engine.get();
  if (current.kind !== "ready") throw new ApiError(0, o.errors.engine);
  let response = await askSite(current.id, feature, false);
  if (response.status === 401) response = await askSite(current.id, feature, true);
  const body = (await response.json().catch(() => null)) as
    | (IssuedPermit & { plan: Plan })
    | { code?: string; detail?: string; limit?: number }
    | null;
  if (response.ok && body && "permit" in body) {
    plan.set(body.plan);
    return body;
  }
  const failure = body as { code?: string; detail?: string; limit?: number } | null;
  if (response.status === 401) await getAuth().signOut();
  if (feature && (failure?.code === "feature_not_in_plan" || failure?.code === "daily_limit_reached"))
    refuse(response.status, feature, failure.limit);
  throw new ApiError(response.status, failure?.detail ?? o.errors.site);
}

const engineBase = () => {
  const current = engine.get();
  if (current.kind !== "ready") throw new ApiError(0, o.errors.engine);
  return current.base;
};

/** Requests that start work; the same list as `ROUTES` in `online.py`, without the upload. */
function featureOf(path: string, method: string): Feature | null {
  if (method === "POST" && /^\/api\/jobs\/[^/]+\/notes$/.test(path)) return "notes";
  if (method === "PUT" && /^\/api\/jobs\/[^/]+\/pitch$/.test(path)) return "pitch";
  return null;
}

const codeOf = async (response: Response) =>
  ((await response.clone().json().catch(() => null)) as { code?: string } | null)?.code;

export async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const feature = featureOf(path, init.method ?? "GET");
  for (let attempt = 0; ; attempt++) {
    const permit = await permits.get(feature);
    init.signal?.throwIfAborted();
    let response: Response;
    try {
      const headers = { ...(init.headers as Record<string, string> | undefined), authorization: `Bearer ${permit}` };
      response = await fetch(engineBase() + path, { ...init, headers });
    } catch (error) {
      if (error instanceof TypeError) void searchEngine();
      throw error;
    }
    if (response.ok) {
      if (feature) permits.drop(feature);
      return response;
    }
    const code = await codeOf(response);
    if (attempt === 0 && (code === "permit_expired" || code === "permit_used")) {
      permits.drop(feature);
      continue;
    }
    if (code === "permit_wrong_engine") void searchEngine(); // reinstalled while the page was open
    if (code === "feature_not_in_plan" && feature) refuse(403, feature);
    return response;
  }
}

/** `EventSource` and links cannot carry the permit: the engine signs their address for a few minutes. */
export async function signedUrl(path: string): Promise<string> {
  const response = await send("/api/media-url", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!response.ok) throw new ApiError(response.status, null);
  return engineBase() + ((await response.json()) as { url: string }).url;
}

/** Asked before the file is sent: a refusal must not come after minutes of copying. */
export async function uploadTarget(preset: string): Promise<UploadTarget> {
  const feature: Feature = preset === "studio" ? "studio" : "separate";
  const permit = await permits.get(feature);
  return {
    base: engineBase(),
    authorization: `Bearer ${permit}`,
    settled(status, code) {
      if (status === 0) void searchEngine();
      if (status === 201 || status === 401) permits.drop(feature);
      if (code === "feature_not_in_plan") upgrade.set({ reason: "plan", feature });
    },
  };
}
