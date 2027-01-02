/**
 * Yalnızca geliştirme: çevrimiçi arayüzü (web/dist-online) ve izin uç noktasını sahte hesaplarla
 * tek adresten sunar. `npm run dev -- --key <generate-keys dosyası> [--port 5180]`
 */
import { readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, resolve, sep } from "node:path";
import { parseArgs } from "node:util";
import { fakeServices } from "../src/fakes.ts";
import { issuePermit } from "../src/issue.ts";
import { loadPrivateKey, publicKeyText } from "../src/permit.ts";
import { handleWebhook, parseNeutral, signatureNotImplemented } from "../src/webhook.ts";

const { values } = parseArgs({
  options: { key: { type: "string" }, port: { type: "string", default: "5180" }, dist: { type: "string" } },
});
const base = process.env.INIT_CWD ?? process.cwd();
const stored = values.key ? /PERMIT_PRIVATE_KEY=(\S+)/.exec(readFileSync(resolve(base, values.key), "utf8"))?.[1] : undefined;
const key = loadPrivateKey(stored ?? process.env.PERMIT_PRIVATE_KEY);
const services = fakeServices(key);
const dist = resolve(base, values.dist ?? join(import.meta.dirname, "../../web/dist-online"));
const origin = `http://localhost:${values.port}`;

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
  ".woff2": "font/woff2", ".json": "application/json",
};

function staticFile(pathname: string): Response {
  const file = resolve(dist, `.${decodeURIComponent(pathname)}`);
  const found = file.startsWith(dist + sep) && statSync(file, { throwIfNoEntry: false })?.isFile();
  if (!found && pathname.startsWith("/assets/")) return new Response(null, { status: 404 });
  const shown = found ? file : join(dist, "index.html");
  return new Response(readFileSync(shown), { headers: { "content-type": TYPES[extname(shown)] ?? "application/octet-stream" } });
}

async function route(request: Request): Promise<Response> {
  const { pathname } = new URL(request.url);
  if (pathname.startsWith("/api/")) {
    if (request.method !== "POST") return new Response(null, { status: 405 });
    if (pathname === "/api/permit") return issuePermit(request, services);
    if (pathname === "/api/payment-webhook")
      return handleWebhook(request, { verifySignature: signatureNotImplemented, parse: parseNeutral, store: { save: async () => {} } });
    return new Response(null, { status: 404 });
  }
  return staticFile(pathname);
}

createServer(async (incoming, outgoing) => {
  try {
    const chunks: Buffer[] = [];
    for await (const chunk of incoming) chunks.push(chunk as Buffer);
    const response = await route(
      new Request(origin + incoming.url, {
        method: incoming.method!,
        headers: incoming.headers as Record<string, string>,
        ...(chunks.length ? { body: Buffer.concat(chunks) } : {}),
      }),
    );
    outgoing.writeHead(response.status, Object.fromEntries(response.headers));
    outgoing.end(Buffer.from(await response.arrayBuffer()));
  } catch (error) {
    console.error(error);
    outgoing.writeHead(500).end();
  }
}).listen(Number(values.port), "127.0.0.1", () => {
  console.log(`Site (sahte hesaplarla): ${origin}`);
  console.log(`Motor için: STEMLAB_MODE=online STEMLAB_SITE_ORIGINS=${origin} STEMLAB_PERMIT_PUBLIC_KEY=${publicKeyText(key)}`);
});
