import type { KeyObject } from "node:crypto";
import { answer, json, readText, Refusal } from "./http.ts";
import { PERMIT_SECONDS, signPermit } from "./permit.ts";
import { FEATURES, isFeature, PLANS, type Plan, type PlanId } from "./plans.ts";

export interface PermitServices {
  /** Oturum belirtecini denetler; geçersizse null. */
  verifySession(token: string): Promise<{ userId: string } | null>;
  /** Hesabın şu an geçerli paketi; aboneliği yoksa ya da bitmişse ücretsiz paket. */
  getPlan(userId: string): Promise<PlanId>;
  /** Günlük haktan bir tane düşer. Hak kalmadıysa saymadan false döner; tek adımda yapılmalıdır. */
  consume(userId: string, counter: string, day: string, limit: number): Promise<boolean>;
  privateKey(): KeyObject;
  now?(): number;
}

const ENGINE_ID = /^[0-9a-f]{32}$/;

function bearer(request: Request): string {
  const token = /^Bearer\s+(\S+)$/i.exec(request.headers.get("authorization") ?? "")?.[1];
  if (!token) throw new Refusal(401, "session_missing", "Oturum açmanız gerekir.");
  return token;
}

async function readRequest(request: Request): Promise<{ engineId: string; feature: unknown }> {
  let body: unknown;
  try {
    body = JSON.parse(await readText(request));
  } catch (error) {
    if (error instanceof Refusal) throw error;
    body = null;
  }
  const { engineId, feature = null } = (body ?? {}) as { engineId?: unknown; feature?: unknown };
  if (typeof engineId !== "string" || !ENGINE_ID.test(engineId))
    throw new Refusal(400, "bad_request", "Motorun kurulum kimliği eksik ya da geçersiz.");
  return { engineId, feature };
}

/**
 * `POST /api/permit` — gövde `{"engineId", "feature"}`.
 * `feature` boşsa yalnızca okumaya yeten bir izin verilir. Doluysa pakete ve günlük hakka
 * bakılır; motor bu izinle tek bir iş başlatır, böylece her iş burada sayılmış olur.
 */
export const issuePermit = (request: Request, services: PermitServices): Promise<Response> =>
  answer(async () => {
    const session = await services.verifySession(bearer(request));
    if (!session) throw new Refusal(401, "session_invalid", "Oturumunuzun süresi dolmuş. Yeniden oturum açın.");
    const { engineId, feature } = await readRequest(request);
    if (feature !== null && !isFeature(feature)) throw new Refusal(400, "bad_request", "Bilinmeyen özellik.");

    const key = services.privateKey(); // anahtar yoksa hak düşmeden dursun
    const planId = await services.getPlan(session.userId);
    const plan: Plan = PLANS[planId];
    const now = services.now?.() ?? Date.now();
    if (feature !== null) {
      if (!plan.features.includes(feature))
        throw new Refusal(403, "feature_not_in_plan", "Bu işlem paketinizde yok.", { feature, plan: planId });
      const counter = FEATURES[feature].counts;
      const limit = plan.daily[counter];
      const day = new Date(now).toISOString().slice(0, 10);
      if (limit !== undefined && !(await services.consume(session.userId, counter, day, limit)))
        throw new Refusal(429, "daily_limit_reached", `Bugünkü ${limit} hakkınızı kullandınız.`, { feature, limit, plan: planId });
    }
    const features = feature === null ? [] : FEATURES[feature].grants;
    return json({
      permit: signPermit(key, { sub: session.userId, plan: planId, features, aud: engineId }, now),
      expiresIn: PERMIT_SECONDS,
      plan: { id: planId, label: plan.label, features: plan.features },
    });
  });
