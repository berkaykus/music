/** Geliştirme ve sınama için bellekte çalışan karşılıklar. Yayındaki uç noktalar bunları kullanmaz. */
import type { KeyObject } from "node:crypto";
import type { PermitServices } from "./issue.ts";
import type { PlanId } from "./plans.ts";

/** Arayüzün sahte oturumu `fake:<e-posta>` belirtecini üretir; "ucretli" ile başlayan hesap ücretlidir. */
export function fakeServices(key: KeyObject, now?: () => number): PermitServices & { used: Map<string, number> } {
  const used = new Map<string, number>();
  return {
    used,
    verifySession: async (token) => (token.startsWith("fake:") && token.length > 5 ? { userId: token.slice(5) } : null),
    getPlan: async (userId): Promise<PlanId> => (userId.startsWith("ucretli") ? "paid" : "free"),
    consume: async (userId, counter, day, limit) => {
      const name = `${userId}|${counter}|${day}`;
      const count = used.get(name) ?? 0;
      if (count >= limit) return false;
      used.set(name, count + 1);
      return true;
    },
    privateKey: () => key,
    ...(now ? { now } : {}),
  };
}
