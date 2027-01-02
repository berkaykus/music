/**
 * Paketler ve özellikler. Fiyat ve sınırlar burada değişir, kodda değil.
 * KARAR VERİLECEK: aşağıdaki bütün sayılar ve hangi özelliğin hangi pakette olduğu yer tutucudur.
 */

/** Arayüzün isteyebildiği işler. `grants`: izne yazılan özellikler, `counts`: sayılan kullanım. */
export const FEATURES = {
  separate: { grants: ["separate"], counts: "separate" },
  /** Stüdyo ön ayarı da bir ayırmadır, aynı günlük haktan düşer. */
  studio: { grants: ["separate", "studio"], counts: "separate" },
  notes: { grants: ["notes"], counts: "notes" },
  pitch: { grants: ["pitch"], counts: "pitch" },
} as const;

export type Feature = keyof typeof FEATURES;

export interface Plan {
  label: string;
  features: readonly Feature[];
  /** Günde (UTC) kaç kez; yazılmayan sınırsızdır. */
  daily: Partial<Record<string, number>>;
}

export const PLANS = {
  free: { label: "Ücretsiz", features: ["separate"], daily: { separate: 3 } }, // karar verilecek
  paid: { label: "Abonelik", features: ["separate", "studio", "notes", "pitch"], daily: {} }, // karar verilecek
} as const satisfies Record<string, Plan>;

/**
 * Abonelik fiyatı (ABD doları). 2 Ocak 2027'de bakılan benzer ürünlerin aylık fiyatı çoğunlukla
 * 9,99–10 dolar, yıllığı 90–100 dolardı; fiyat bunun yarısı olarak seçildi. Ödeme sağlayıcısı
 * seçilince oradaki ürün kaydı bu değerlerle açılır.
 */
export const PRICES = { currency: "USD", monthly: 4.99, yearly: 44.99 } as const;

export type PlanId = keyof typeof PLANS;
export const DEFAULT_PLAN: PlanId = "free";

export const isFeature = (value: unknown): value is Feature => typeof value === "string" && Object.hasOwn(FEATURES, value);
export const isPlan = (value: unknown): value is PlanId => typeof value === "string" && Object.hasOwn(PLANS, value);
