import { answer, json, readText, Refusal } from "./http.ts";
import { isPlan, type PlanId } from "./plans.ts";

/** Ödeme sağlayıcısından bağımsız abonelik olayı. */
export interface SubscriptionEvent {
  userId: string;
  plan: PlanId;
  status: "active" | "trialing" | "past_due" | "canceled";
  /** ISO 8601 */
  currentPeriodEnd: string;
  /** Olayın sağlayıcıdaki zamanı; geç gelen eski olay yeniyi ezmesin diye saklanır. */
  occurredAt: string;
}

export interface WebhookServices {
  verifySignature(body: string, headers: Headers): Promise<boolean>;
  /** Sağlayıcının gövdesini çevirir; aboneliği ilgilendirmeyen olayda null. */
  parse(body: string): SubscriptionEvent | null;
  store: { save(event: SubscriptionEvent): Promise<void> };
}

/**
 * YAPILMADI — ödeme sağlayıcısı seçilmedi. Sağlayıcının imza yöntemi buraya yazılana kadar
 * her bildirim reddedilir; aksi hâlde herkes kendi hesabını "ücretli" yapabilirdi.
 */
export const signatureNotImplemented: WebhookServices["verifySignature"] = async () => false;

const STATUSES = ["active", "trialing", "past_due", "canceled"];
const isDate = (value: unknown) => typeof value === "string" && !Number.isNaN(Date.parse(value));

/** Sağlayıcıya özgü çeviri yazılana kadar gövde doğrudan `SubscriptionEvent` sayılır. */
export function parseNeutral(body: string): SubscriptionEvent | null {
  let event: Partial<SubscriptionEvent> | null;
  try {
    event = JSON.parse(body) as Partial<SubscriptionEvent> | null;
  } catch {
    event = null;
  }
  const valid =
    event && typeof event.userId === "string" && event.userId && isPlan(event.plan) && STATUSES.includes(event.status ?? "") &&
    isDate(event.currentPeriodEnd) && isDate(event.occurredAt);
  if (!valid) throw new Refusal(400, "bad_request", "Bildirim okunamadı.");
  return event as SubscriptionEvent;
}

export const handleWebhook = (request: Request, services: WebhookServices): Promise<Response> =>
  answer(async () => {
    const body = await readText(request);
    if (!(await services.verifySignature(body, request.headers)))
      throw new Refusal(401, "signature_invalid", "Bildirimin imzası doğrulanamadı.");
    const event = services.parse(body);
    if (event) await services.store.save(event);
    return json({ received: true });
  });
