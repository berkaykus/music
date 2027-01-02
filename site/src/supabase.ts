import { createRemoteJWKSet, jwtVerify } from "jose";
import { DEFAULT_PLAN, isPlan, type PlanId } from "./plans.ts";
import type { PermitServices } from "./issue.ts";
import type { WebhookServices } from "./webhook.ts";

type Env = Record<string, string | undefined>;

function required(env: Env, name: string): string {
  const value = env[name];
  if (!value) throw new Error(`${name} tanımlı değil.`);
  return value;
}

const baseUrl = (env: Env) => required(env, "SUPABASE_URL").replace(/\/+$/, "");

/** Supabase oturum belirteci. `SUPABASE_JWT_SECRET` varsa HS256, yoksa projenin açık anahtarları. */
export function supabaseSession(env: Env): PermitServices["verifySession"] {
  const issuer = `${baseUrl(env)}/auth/v1`;
  const secret = env.SUPABASE_JWT_SECRET;
  const keys = secret ? null : createRemoteJWKSet(new URL(`${issuer}/.well-known/jwks.json`));
  return async (token) => {
    try {
      const rules = { issuer, audience: "authenticated", requiredClaims: ["exp", "sub"] };
      const { payload } = keys
        ? await jwtVerify(token, keys, { ...rules, algorithms: ["ES256", "RS256", "EdDSA"] })
        : await jwtVerify(token, new TextEncoder().encode(secret), { ...rules, algorithms: ["HS256"] });
      return payload.sub ? { userId: payload.sub } : null;
    } catch (error) {
      // Belirteç geçersizse oturum yok demektir; anahtarlara ulaşılamaması ise sunucu hatasıdır.
      const code = (error as { code?: string }).code ?? "";
      if (/^ERR_(JWT|JWS|JOSE_ALG|JWKS_NO_MATCHING_KEY)/.test(code)) return null;
      throw error;
    }
  };
}

/** PostgREST çağrısı; hizmet anahtarı satır güvenliğini aşar, yalnızca sunucuda kullanılır. */
async function rest(env: Env, path: string, body?: unknown): Promise<unknown> {
  const key = required(env, "SUPABASE_SERVICE_ROLE_KEY");
  const response = await fetch(`${baseUrl(env)}/rest/v1/${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { apikey: key, authorization: `Bearer ${key}`, "content-type": "application/json" },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  if (!response.ok) throw new Error(`Supabase ${path.split("?")[0]}: HTTP ${response.status}`);
  const text = await response.text();
  return text ? JSON.parse(text) : null;
}

export interface SubscriptionRow {
  plan: string;
  status: string;
  current_period_end: string | null;
}

/** Süresi geçmiş, iptal edilmiş ya da bitiş tarihi olmayan abonelik ücretsiz pakettir. */
export function effectivePlan(row: SubscriptionRow | undefined, now: number): PlanId {
  if (!row || !isPlan(row.plan) || !["active", "trialing"].includes(row.status)) return DEFAULT_PLAN;
  return row.current_period_end && Date.parse(row.current_period_end) > now ? row.plan : DEFAULT_PLAN;
}

export const supabasePlan = (env: Env): PermitServices["getPlan"] => async (userId) => {
  const query = `subscriptions?user_id=eq.${encodeURIComponent(userId)}&select=plan,status,current_period_end`;
  const rows = (await rest(env, query)) as SubscriptionRow[];
  return effectivePlan(rows[0], Date.now());
};

export const supabaseUsage = (env: Env): PermitServices["consume"] => async (userId, counter, day, limit) =>
  (await rest(env, "rpc/consume_usage", { p_user: userId, p_counter: counter, p_day: day, p_limit: limit })) === true;

export const supabaseStore = (env: Env): WebhookServices["store"] => ({
  save: async (event) => {
    await rest(env, "rpc/save_subscription", {
      p_user: event.userId,
      p_plan: event.plan,
      p_status: event.status,
      p_period_end: event.currentPeriodEnd,
      p_event_at: event.occurredAt,
    });
  },
});
