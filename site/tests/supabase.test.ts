import { SignJWT } from "jose";
import { afterEach, describe, expect, it, vi } from "vitest";
import { effectivePlan, supabasePlan, supabaseSession, supabaseStore, supabaseUsage } from "../src/supabase.ts";

const SECRET = "sinama-icin-en-az-otuz-iki-karakterlik-metin";
const env = { SUPABASE_URL: "https://proje.supabase.example/", SUPABASE_JWT_SECRET: SECRET, SUPABASE_SERVICE_ROLE_KEY: "hizmet" };
const ISSUER = "https://proje.supabase.example/auth/v1";

const token = (change: (jwt: SignJWT) => SignJWT = (jwt) => jwt, secret = SECRET) =>
  change(new SignJWT({}).setProtectedHeader({ alg: "HS256" }).setSubject("u1").setIssuer(ISSUER).setAudience("authenticated").setExpirationTime("5m"))
    .sign(new TextEncoder().encode(secret));

afterEach(() => vi.unstubAllGlobals());

describe("Supabase oturumu", () => {
  const verify = supabaseSession(env);
  it("geçerli belirteçten hesabı okur", async () => expect(await verify(await token())).toEqual({ userId: "u1" }));
  it("süresi dolmuş, başka projenin, başka anahtarın ya da bozuk belirteci reddeder", async () => {
    const bad = [
      await token((j) => j.setExpirationTime(1)),
      await token((j) => j.setIssuer("https://baska.example/auth/v1")),
      await token((j) => j.setAudience("anon")),
      await token((j) => j, "baska-bir-gizli-metin-otuz-iki-karakter!"),
      "a.b.c",
      "",
      `${Buffer.from('{"alg":"none"}').toString("base64url")}.${Buffer.from('{"sub":"u1"}').toString("base64url")}.`,
    ];
    for (const value of bad) expect(await verify(value), value).toBeNull();
  });
});

describe("abonelik satırı", () => {
  const now = Date.parse("2027-01-02T10:00:00Z");
  const row = { plan: "paid", status: "active", current_period_end: "2027-02-01T00:00:00Z" };
  it.each([
    [row, "paid"],
    [{ ...row, status: "trialing" }, "paid"],
    [{ ...row, status: "past_due" }, "free"],
    [{ ...row, status: "canceled" }, "free"],
    [{ ...row, current_period_end: "2027-01-01T00:00:00Z" }, "free"],
    [{ ...row, current_period_end: null }, "free"],
    [{ ...row, plan: "bilinmeyen" }, "free"],
    [undefined, "free"],
  ])("%o → %s", (value, plan) => expect(effectivePlan(value, now)).toBe(plan));
});

describe("Supabase çağrıları", () => {
  const stub = (body: unknown, status = 200) => {
    const fetch = vi.fn(async (_url: string, _init: RequestInit) => new Response(body === null ? null : JSON.stringify(body), { status }));
    vi.stubGlobal("fetch", fetch);
    return fetch;
  };
  it("aboneliği yalnızca o hesap için sorar", async () => {
    const fetch = stub([]);
    expect(await supabasePlan(env)("u1&x=1")).toBe("free");
    expect(fetch.mock.calls[0]![0]).toBe("https://proje.supabase.example/rest/v1/subscriptions?user_id=eq.u1%26x%3D1&select=plan,status,current_period_end");
  });
  it("hakkı yalnızca kesin true yanıtında verir, hatada vermez", async () => {
    stub(true);
    expect(await supabaseUsage(env)("u1", "separate", "2027-01-02", 3)).toBe(true);
    stub(false);
    expect(await supabaseUsage(env)("u1", "separate", "2027-01-02", 3)).toBe(false);
    stub({ message: "x" }, 500);
    await expect(supabaseUsage(env)("u1", "separate", "2027-01-02", 3)).rejects.toThrow("500");
  });
  it("aboneliği işlev üzerinden yazar", async () => {
    const fetch = stub(null);
    await supabaseStore(env).save({ userId: "u1", plan: "paid", status: "active", currentPeriodEnd: "2027-02-01T00:00:00Z", occurredAt: "2027-01-02T00:00:00Z" });
    expect(fetch.mock.calls[0]![0]).toContain("/rest/v1/rpc/save_subscription");
    expect(JSON.parse(fetch.mock.calls[0]![1].body as string)).toMatchObject({ p_user: "u1", p_plan: "paid" });
  });
});
