import { issuePermit, type PermitServices } from "../src/issue.ts";
import { loadPrivateKey } from "../src/permit.ts";
import { supabasePlan, supabaseSession, supabaseUsage } from "../src/supabase.ts";

let verify: PermitServices["verifySession"] | undefined;

const services: PermitServices = {
  // İlk istekte kurulur: indirilen açık anahtarlar sonraki isteklerde yeniden kullanılır.
  verifySession: (token) => (verify ??= supabaseSession(process.env))(token),
  getPlan: supabasePlan(process.env),
  consume: supabaseUsage(process.env),
  privateKey: () => loadPrivateKey(process.env.PERMIT_PRIVATE_KEY),
};

export const POST = (request: Request) => issuePermit(request, services);
