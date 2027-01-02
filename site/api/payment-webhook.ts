import { supabaseStore } from "../src/supabase.ts";
import { handleWebhook, parseNeutral, signatureNotImplemented } from "../src/webhook.ts";

/** Ödeme sağlayıcısı seçilene kadar her bildirimi reddeder (bkz. src/webhook.ts). */
export const POST = (request: Request) =>
  handleWebhook(request, {
    verifySignature: signatureNotImplemented,
    parse: parseNeutral,
    store: supabaseStore(process.env),
  });
