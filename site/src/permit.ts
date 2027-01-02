import { createPrivateKey, createPublicKey, randomUUID, sign, type KeyObject } from "node:crypto";
import type { PlanId } from "./plans.ts";

/** Motor en çok 15 dakikalık izni kabul eder; 10 dakika, saat farkına pay bırakır. */
export const PERMIT_SECONDS = 600;

export interface PermitClaims {
  sub: string;
  plan: PlanId;
  features: readonly string[];
  /** Motorun kurulum kimliği; izin başka bilgisayarda geçmez. */
  aud: string;
}

/** `PERMIT_PRIVATE_KEY`: PKCS#8 DER, base64url. `npm run keys` üretir. */
export function loadPrivateKey(value: string | undefined): KeyObject {
  if (!value) throw new Error("PERMIT_PRIVATE_KEY tanımlı değil.");
  const key = createPrivateKey({ key: Buffer.from(value.trim(), "base64url"), format: "der", type: "pkcs8" });
  if (key.asymmetricKeyType !== "ed25519") throw new Error("PERMIT_PRIVATE_KEY bir Ed25519 anahtarı olmalı.");
  return key;
}

/** Motorun `STEMLAB_PERMIT_PUBLIC_KEY` ayarına yazılan metin: ham 32 bayt, base64url. */
export const publicKeyText = (key: KeyObject) => createPublicKey(key).export({ format: "jwk" }).x!;

/** Biçim `src/stemlab/server/permits.py` ile aynıdır: `v1.<içerik>.<imza>`. */
export function signPermit(key: KeyObject, claims: PermitClaims, now: number): string {
  const iat = Math.floor(now / 1000);
  const payload = { ...claims, iat, exp: iat + PERMIT_SECONDS, jti: randomUUID() };
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
  const signature = sign(null, Buffer.from(`stemlab-permit.v1.${body}`), key).toString("base64url");
  return `v1.${body}.${signature}`;
}
