/** Arayüzün okuduğu hata: `code` sabittir, `detail` kullanıcıya gösterilir. */
export class Refusal extends Error {
  readonly status: number;
  readonly code: string;
  readonly extra: Record<string, unknown>;

  constructor(status: number, code: string, detail: string, extra: Record<string, unknown> = {}) {
    super(detail);
    this.status = status;
    this.code = code;
    this.extra = extra;
  }
}

export const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
  });

/** İşi çalıştırır; hatanın ayrıntısı günlüğe, kullanıcıya yalnızca genel bir ileti gider. */
export async function answer(work: () => Promise<Response>): Promise<Response> {
  try {
    return await work();
  } catch (error) {
    if (error instanceof Refusal) return json({ detail: error.message, code: error.code, ...error.extra }, error.status);
    console.error(error);
    return json({ detail: "Sunucuda bir hata oluştu. Biraz sonra yeniden deneyin.", code: "internal_error" }, 500);
  }
}

const MAX_BODY = 16_384;

export async function readText(request: Request): Promise<string> {
  const text = await request.text();
  if (text.length > MAX_BODY) throw new Refusal(413, "bad_request", "İstek çok büyük.");
  return text;
}
