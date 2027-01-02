import { createPublicKey, generateKeyPairSync, verify } from "node:crypto";
import { describe, expect, it } from "vitest";
import { fakeServices } from "../src/fakes.ts";
import { issuePermit, type PermitServices } from "../src/issue.ts";
import { loadPrivateKey, PERMIT_SECONDS, publicKeyText } from "../src/permit.ts";
import { PLANS } from "../src/plans.ts";

const { privateKey } = generateKeyPairSync("ed25519");
const ENGINE = "0123456789abcdef0123456789abcdef";
const NOW = Date.parse("2027-01-02T10:00:00Z");
const LIMIT = PLANS.free.daily.separate;

const ask = (services: PermitServices, body: unknown, token: string | null = "fake:ucretli@ornek.com") =>
  issuePermit(
    new Request("https://site.example/api/permit", {
      method: "POST",
      headers: token === null ? {} : { authorization: `Bearer ${token}` },
      body: typeof body === "string" ? body : JSON.stringify(body),
    }),
    services,
  );

async function refused(response: Response, status: number, code: string) {
  const body = (await response.json()) as { code: string; detail: string; permit?: string };
  expect([response.status, body.code]).toEqual([status, code]);
  expect(body.detail).toBeTruthy();
  expect(body.permit).toBeUndefined();
  return body;
}

/** İzni motorun yaptığı gibi açar. */
function open(permit: string) {
  const [version, body, signature] = permit.split(".") as [string, string, string];
  expect(version).toBe("v1");
  const signed = Buffer.from(`stemlab-permit.v1.${body}`);
  expect(verify(null, signed, createPublicKey(privateKey), Buffer.from(signature, "base64url"))).toBe(true);
  return JSON.parse(Buffer.from(body, "base64url").toString()) as Record<string, unknown>;
}

describe("izin verme", () => {
  it("imzalı, kısa ömürlü ve kuruluma özel izin verir", async () => {
    const services = fakeServices(privateKey, () => NOW);
    const response = await ask(services, { engineId: ENGINE, feature: "studio" });
    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("no-store");
    const body = (await response.json()) as { permit: string; expiresIn: number; plan: { id: string } };
    const claims = open(body.permit);
    expect(claims).toMatchObject({ sub: "ucretli@ornek.com", plan: "paid", aud: ENGINE, features: ["separate", "studio"] });
    expect(claims.iat).toBe(NOW / 1000);
    expect((claims.exp as number) - (claims.iat as number)).toBe(PERMIT_SECONDS);
    expect(PERMIT_SECONDS).toBeLessThanOrEqual(900);
    expect(body).toMatchObject({ expiresIn: PERMIT_SECONDS, plan: { id: "paid" } });
    const again = (await (await ask(services, { engineId: ENGINE, feature: "studio" })).json()) as { permit: string };
    expect(open(again.permit).jti).not.toBe(claims.jti);
  });

  it("özellik istenmezse yalnızca okumaya yeten, hak düşmeyen izin verir", async () => {
    const services = fakeServices(privateKey);
    const response = await ask(services, { engineId: ENGINE }, "fake:ali@ornek.com");
    expect(open(((await response.json()) as { permit: string }).permit).features).toEqual([]);
    expect(services.used.size).toBe(0);
  });

  it("oturumsuz ve geçersiz oturumlu isteği reddeder", async () => {
    const services = fakeServices(privateKey);
    await refused(await ask(services, { engineId: ENGINE }, null), 401, "session_missing");
    await refused(await ask(services, { engineId: ENGINE }, "baska"), 401, "session_invalid");
  });

  it("bozuk isteği reddeder", async () => {
    const services = fakeServices(privateKey);
    for (const body of ["{", "null", "[]", {}, { engineId: "x" }, { engineId: 5 }, { engineId: ENGINE, feature: "toString" }, { engineId: ENGINE, feature: 1 }])
      await refused(await ask(services, body), 400, "bad_request");
    await refused(await ask(services, "x".repeat(20_000)), 413, "bad_request");
  });
});

describe("paket ve günlük hak", () => {
  it("pakette olmayan özelliği reddeder ve hak düşmez", async () => {
    const services = fakeServices(privateKey);
    for (const feature of ["studio", "notes", "pitch"])
      expect(await refused(await ask(services, { engineId: ENGINE, feature }, "fake:ali@ornek.com"), 403, "feature_not_in_plan")).toMatchObject({ feature, plan: "free" });
    expect(services.used.size).toBe(0);
  });

  it("günlük hak bitince reddeder, ertesi gün yeniden verir; hesaplar ayrı sayılır", async () => {
    let now = NOW;
    const services = fakeServices(privateKey, () => now);
    const body = { engineId: ENGINE, feature: "separate" };
    const answers = await Promise.all(Array.from({ length: LIMIT + 2 }, () => ask(services, body, "fake:ali@ornek.com")));
    expect(answers.filter((r) => r.status === 200)).toHaveLength(LIMIT);
    await refused(answers.find((r) => r.status !== 200)!, 429, "daily_limit_reached");
    expect((await ask(services, body, "fake:veli@ornek.com")).status).toBe(200);
    now += 24 * 3600 * 1000;
    expect((await ask(services, body, "fake:ali@ornek.com")).status).toBe(200);
  });

  it("ücretli pakette sınır yoktur", async () => {
    const services = fakeServices(privateKey);
    for (let i = 0; i < LIMIT + 3; i++) expect((await ask(services, { engineId: ENGINE, feature: "separate" })).status).toBe(200);
  });
});

describe("sunucu hataları", () => {
  it("anahtar yoksa hak düşmeden durur, nedeni kullanıcıya sızdırmaz", async () => {
    const services = fakeServices(privateKey);
    const body = await refused(
      await ask({ ...services, privateKey: () => loadPrivateKey(undefined) }, { engineId: ENGINE, feature: "separate" }, "fake:ali@ornek.com"),
      500, "internal_error",
    );
    expect(body.detail).not.toContain("PERMIT");
    expect(services.used.size).toBe(0);
  });

  it("paket okunamıyorsa izin vermez", async () => {
    const services = { ...fakeServices(privateKey), getPlan: () => Promise.reject(new Error("bağlantı yok")) };
    await refused(await ask(services, { engineId: ENGINE }), 500, "internal_error");
  });

  it("anahtar metni gidip gelir, başka tür anahtar reddedilir", () => {
    const text = privateKey.export({ format: "der", type: "pkcs8" }).toString("base64url");
    expect(publicKeyText(loadPrivateKey(text))).toBe(publicKeyText(privateKey));
    const other = generateKeyPairSync("x25519").privateKey.export({ format: "der", type: "pkcs8" }).toString("base64url");
    expect(() => loadPrivateKey(other)).toThrow("Ed25519");
  });
});
