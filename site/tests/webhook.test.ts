import { expect, it, vi } from "vitest";
import { POST } from "../api/payment-webhook.ts";
import { handleWebhook, parseNeutral } from "../src/webhook.ts";

const event = { userId: "u1", plan: "paid", status: "active", currentPeriodEnd: "2027-02-01T00:00:00Z", occurredAt: "2027-01-02T00:00:00Z" };
const request = (body: unknown) => new Request("https://site.example/api/payment-webhook", { method: "POST", body: JSON.stringify(body) });

it("yayındaki uç nokta sağlayıcı seçilene kadar her bildirimi reddeder", async () => {
  const response = await POST(request(event));
  expect(response.status).toBe(401);
});

it("imza geçmezse depoya dokunmaz, geçerse aboneliği yazar", async () => {
  const save = vi.fn(async () => {});
  const services = (valid: boolean) => ({ verifySignature: async () => valid, parse: parseNeutral, store: { save } });
  expect((await handleWebhook(request(event), services(false))).status).toBe(401);
  expect(save).not.toHaveBeenCalled();
  expect((await handleWebhook(request(event), services(true))).status).toBe(200);
  expect(save).toHaveBeenCalledWith(event);
});

it("okunamayan bildirimi reddeder", async () => {
  const save = vi.fn(async () => {});
  for (const body of [null, {}, { ...event, plan: "baska" }, { ...event, status: "x" }, { ...event, currentPeriodEnd: "yarın" }])
    expect((await handleWebhook(request(body), { verifySignature: async () => true, parse: parseNeutral, store: { save } })).status).toBe(400);
  expect(save).not.toHaveBeenCalled();
});
