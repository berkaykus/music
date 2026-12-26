import { ApiError } from "../api/client";
import { LOCALE, t } from "../strings";

const pad = (n: number) => String(n).padStart(2, "0");

/** 65.4 → "1:05"; hours appear only when needed. */
export function clock(seconds: number, tenths = false): string {
  const s = Math.max(0, tenths ? Math.floor(seconds * 10 + 1e-6) / 10 : Math.floor(seconds + 1e-6));
  const h = Math.floor(s / 3600);
  const m = Math.floor(s / 60) % 60;
  const rest = pad(Math.floor(s % 60)) + (tenths ? `,${Math.round((s % 1) * 10) % 10}` : "");
  return h ? `${h}:${pad(m)}:${rest}` : `${m}:${rest}`;
}

const number = (digits: number) =>
  new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits });
const one = number(1);
const upToOne = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 1 });

export const decimal = (n: number) => upToOne.format(n);
export const percent = (fraction: number) => `%${Math.floor(fraction * 100 + 1e-6)}`;
export const khz = (rate: number) => `${upToOne.format(rate / 1000)} kHz`;

export const db = (level: number) =>
  level === -Infinity ? "−∞" : (level > 0 ? "+" : "") + one.format(level).replace("-", "−");

export function bytes(n: number): string {
  if (n < 1e6) return `${Math.max(1, Math.round(n / 1e3))} KB`;
  return n < 1e9 ? `${upToOne.format(n / 1e6)} MB` : `${number(2).format(n / 1e9)} GB`;
}

export const when = (iso: string) =>
  new Date(iso).toLocaleString(LOCALE, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export function errorText(error: unknown): string {
  if (error instanceof ApiError)
    return error.detail ?? (error.status === 413 ? t.errors.tooLarge : t.errors.http(error.status));
  return t.errors.network;
}
