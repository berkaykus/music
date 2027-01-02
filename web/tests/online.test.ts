import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../src/api/client";
import { AuthError, FakeAuth, SupabaseAuth } from "../src/online/auth";
import { findEngine } from "../src/online/engine";
import { PermitManager, type Feature } from "../src/online/permits";

function memory(): Storage {
  const values = new Map<string, string>();
  return {
    getItem: (k: string) => values.get(k) ?? null,
    setItem: (k: string, v: string) => void values.set(k, v),
    removeItem: (k: string) => void values.delete(k),
  } as Storage;
}
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.resetModules();
});

describe("permits", () => {
  const setup = () => {
    let now = 0;
    let n = 0;
    const issue = vi.fn(async (feature: Feature | null) => ({ permit: `${feature}-${++n}`, expiresIn: 600 }));
    return { issue, permits: new PermitManager(issue, () => now), wait: (ms: number) => (now += ms) };
  };
  it("keeps one until shortly before it ends, and asks once for simultaneous requests", async () => {
    const { issue, permits, wait } = setup();
    expect(await Promise.all([permits.get(null), permits.get(null)])).toEqual(["null-1", "null-1"]);
    wait(539_000);
    expect(await permits.get(null)).toBe("null-1");
    wait(2_000);
    expect(await permits.get(null)).toBe("null-2");
    expect(issue).toHaveBeenCalledTimes(2);
  });
  it("keeps the permits of features apart and renews a dropped one", async () => {
    const { permits } = setup();
    expect(await permits.get("notes")).toBe("notes-1");
    expect(await permits.get(null)).toBe("null-2");
    permits.drop("notes");
    expect(await permits.get("notes")).toBe("notes-3");
  });
  it("does not keep an answer meant for the previous account", async () => {
    const { permits } = setup();
    const late = permits.get(null);
    permits.clear();
    await late;
    expect(await permits.get(null)).toBe("null-2");
  });
  it("asks again after a failure", async () => {
    const { issue, permits } = setup();
    issue.mockRejectedValueOnce(new Error("x"));
    await expect(permits.get(null)).rejects.toThrow("x");
    expect(await permits.get(null)).toBe("null-1");
  });
});

describe("engine discovery", () => {
  const info = { name: "stemlab", version: "0.1.0", api: 1, installation_id: "k" };
  const serve = (answers: Record<string, unknown>) =>
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const port = new URL(url).port;
      if (!(port in answers)) throw new TypeError("refused");
      return reply(answers[port]);
    }));
  const allowed = async () => false;

  it("finds the engine on one of the ports", async () => {
    serve({ "2": info });
    expect(await findEngine([1, 2], allowed)).toEqual({ kind: "ready", base: "http://127.0.0.1:2", id: "k", version: "0.1.0" });
  });
  it("tells missing, blocked by the browser and outdated apart", async () => {
    serve({});
    expect(await findEngine([1], allowed)).toEqual({ kind: "missing" });
    expect(await findEngine([1], async () => true)).toEqual({ kind: "denied" });
    serve({ "1": { ...info, api: 0 } });
    expect(await findEngine([1], allowed)).toEqual({ kind: "outdated", version: "0.1.0" });
  });
  it("ignores other programs on the port", async () => {
    serve({ "1": { hello: 1 }, "2": null });
    expect(await findEngine([1, 2], allowed)).toEqual({ kind: "missing" });
  });
});

describe("Supabase sign-in", () => {
  const answer = (token: string) => ({ access_token: token, refresh_token: `r-${token}`, expires_in: 3600, user: { email: "a@b.c" } });
  const setup = (...answers: Response[]) => {
    let now = 0;
    const fetch = vi.fn(async (_url: string, _init: RequestInit) => answers.shift()!);
    vi.stubGlobal("fetch", fetch);
    const storage = memory();
    return { fetch, storage, auth: new SupabaseAuth("https://p.example/", "anon", storage, () => now), wait: (ms: number) => (now += ms) };
  };
  it("signs in, survives a reload and renews once for simultaneous requests", async () => {
    const { auth, fetch, storage, wait } = setup(reply(answer("t1")), reply(answer("t2")));
    await auth.signIn("a@b.c", "x");
    expect(fetch.mock.calls[0]![0]).toBe("https://p.example/auth/v1/token?grant_type=password");
    expect(await auth.token()).toBe("t1");
    expect(new SupabaseAuth("https://p.example", "anon", storage).session.get()?.email).toBe("a@b.c");
    wait(3_590_000);
    expect(await Promise.all([auth.token(), auth.token()])).toEqual(["t2", "t2"]);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(JSON.parse(fetch.mock.calls[1]![1].body as string)).toEqual({ refresh_token: "r-t1" });
  });
  it("explains a wrong password", async () => {
    const { auth } = setup(reply({ error_code: "invalid_credentials" }, 400));
    await expect(auth.signIn("a@b.c", "x")).rejects.toThrow("E-posta ya da parola yanlış.");
  });
  it("signs out when the session was ended, but not when there is no connection", async () => {
    const { auth, fetch } = setup(reply(answer("t1")), reply({ error_code: "refresh_token_not_found" }, 400));
    await auth.signIn("a@b.c", "x");
    fetch.mockRejectedValueOnce(new TypeError("offline"));
    await expect(auth.token(true)).rejects.toBeInstanceOf(AuthError);
    expect(auth.session.get()).not.toBeNull();
    expect(await auth.token(true)).toBeNull();
    expect(auth.session.get()).toBeNull();
  });
  it("completes an e-mail link only in the browser that asked for it", async () => {
    const { auth, fetch } = setup(reply({}), reply(answer("t1")));
    vi.stubGlobal("location", { origin: "https://s.example", pathname: "/", search: "" });
    vi.stubGlobal("history", { replaceState: vi.fn() });
    await auth.sendLink("a@b.c");
    const sent = JSON.parse(fetch.mock.calls[0]![1].body as string) as { code_challenge: string };
    location.search = "?code=abc";
    await auth.resume();
    const used = JSON.parse(fetch.mock.calls[1]![1].body as string) as { auth_code: string; code_verifier: string };
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(used.code_verifier));
    expect(Buffer.from(digest).toString("base64url")).toBe(sent.code_challenge);
    expect(auth.session.get()?.token).toBe("t1");
    await expect(auth.resume()).rejects.toThrow("başka bir tarayıcıda");
  });
});

describe("requests to the engine", () => {
  const calls: { url: string; permit: string | undefined; feature?: unknown }[] = [];
  let site: (feature: string | null) => Response;
  let local: (path: string, permit: string) => Response;

  beforeEach(() => {
    calls.length = 0;
    let n = 0;
    site = (feature) => reply({ permit: `${feature}-${++n}`, expiresIn: 600, plan: { id: "paid", label: "Abonelik", features: [] } });
    local = () => reply({});
    vi.stubEnv("VITE_STEMLAB_AUTH", "fake");
    vi.stubEnv("VITE_STEMLAB_ENGINE_PORTS", "9");
    vi.stubGlobal("sessionStorage", memory());
    vi.stubGlobal("fetch", async (url: string, init: RequestInit = {}) => {
      if (url.endsWith("/api/engine")) return reply({ name: "stemlab", version: "1", api: 1, installation_id: "kimlik" });
      const headers = init.headers as Record<string, string>;
      if (url === "/api/permit") {
        const body = JSON.parse(init.body as string) as { engineId: string; feature: string | null };
        calls.push({ url, permit: headers.authorization, feature: body.feature });
        return site(body.feature);
      }
      calls.push({ url, permit: headers.authorization });
      return local(new URL(url).pathname, headers.authorization!);
    });
  });
  const start = async () => {
    const transport = await import("../src/online/transport");
    await transport.getAuth().signIn("a@b.c", "x");
    await transport.searchEngine();
    return transport;
  };
  const asked = () => calls.filter((c) => c.url === "/api/permit").map((c) => c.feature);

  it("sends every request to this computer with a permit, and asks for a feature only to start work", async () => {
    const { send } = await start();
    await send("/api/jobs");
    await send("/api/jobs/1/notes");
    await send("/api/jobs/1/notes", { method: "POST" });
    await send("/api/jobs/1/notes/cancel", { method: "POST" });
    await send("/api/jobs/1/pitch", { method: "PUT" });
    await send("/api/jobs/1/notes", { method: "POST" });
    expect(asked()).toEqual([null, "notes", "pitch", "notes"]); // a used permit is not sent twice
    expect(calls.filter((c) => c.url !== "/api/permit").every((c) => c.url.startsWith("http://127.0.0.1:9/") && c.permit?.startsWith("Bearer "))).toBe(true);
  });
  it("renews an expired permit once, then gives up", async () => {
    const { send } = await start();
    local = (_path, permit) => (permit === "Bearer null-1" ? reply({ code: "permit_expired" }, 401) : reply({ ok: 1 }));
    expect((await send("/api/jobs")).ok).toBe(true);
    local = () => reply({ code: "permit_expired" }, 401);
    calls.length = 0;
    expect((await send("/api/jobs")).status).toBe(401);
    expect(asked()).toEqual([null]);
  });
  it.each([
    ["feature_not_in_plan", 403, "plan"],
    ["daily_limit_reached", 429, "limit"],
  ])("turns %s of the site into an upgrade prompt without an error text", async (code, status, reason) => {
    const { send, upgrade } = await start();
    site = () => reply({ code, detail: "x", limit: 3 }, status);
    const error = await send("/api/jobs/1/notes", { method: "POST" }).catch((e: unknown) => e);
    expect((error as Error).message).toBe("");
    expect(upgrade.get()).toMatchObject({ reason, feature: "notes" });
    expect(calls.some((c) => c.url.startsWith("http"))).toBe(false);
  });
  it("turns a refusal of the engine into the same prompt", async () => {
    const { send, upgrade } = await start();
    local = () => reply({ code: "feature_not_in_plan" }, 403);
    await expect(send("/api/jobs/1/pitch", { method: "PUT" })).rejects.toThrow();
    expect(upgrade.get()).toMatchObject({ reason: "plan", feature: "pitch" });
  });
  it("signs out when the site no longer accepts the session", async () => {
    const { send, getAuth } = await start();
    site = () => reply({ code: "session_invalid", detail: "Oturum bitti" }, 401);
    await expect(send("/api/jobs")).rejects.toThrow("Oturum bitti");
    expect(getAuth().session.get()).toBeNull();
  });
  it("asks for the studio feature before the file is sent, and keeps an unused permit", async () => {
    const { uploadTarget } = await start();
    const first = await uploadTarget("studio");
    expect(first).toMatchObject({ base: "http://127.0.0.1:9", authorization: "Bearer studio-1" });
    first.settled(400, undefined); // not an audio file: nothing was started
    expect((await uploadTarget("studio")).authorization).toBe("Bearer studio-1");
    first.settled(201, undefined);
    expect((await uploadTarget("studio")).authorization).toBe("Bearer studio-2");
    await uploadTarget("fast");
    expect(asked()).toEqual(["studio", "studio", "separate"]);
  });
});

it("the fake account service refuses one password", async () => {
  await expect(new FakeAuth(memory()).signIn("a@b.c", "yanlis")).rejects.toBeInstanceOf(AuthError);
  expect(new ApiError(403, "").message).toBe("");
});
