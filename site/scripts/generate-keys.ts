/**
 * İzin imzalama anahtarı üretir: `npm run keys -- <dosya>`.
 * Özel anahtar yalnızca verilen dosyaya yazılır; ekrana açık anahtar basılır.
 */
import { generateKeyPairSync } from "node:crypto";
import { writeFileSync } from "node:fs";
import { resolve, sep } from "node:path";
import { publicKeyText } from "../src/permit.ts";

const target = process.argv[2];
if (!target) {
  console.error("Kullanım: npm run keys -- <özel anahtarın yazılacağı dosya, depo klasörünün dışında>");
  process.exit(2);
}
const file = resolve(process.env.INIT_CWD ?? process.cwd(), target);
const repository = resolve(import.meta.dirname, "../..");
if (file.startsWith(repository + sep)) {
  console.error("Özel anahtar depo klasörüne yazılmaz: depo herkese açıktır. Başka bir yer verin.");
  process.exit(2);
}
const { privateKey } = generateKeyPairSync("ed25519");
const text = privateKey.export({ format: "der", type: "pkcs8" }).toString("base64url");
writeFileSync(file, `PERMIT_PRIVATE_KEY=${text}\n`, { mode: 0o600, flag: "wx" });
console.log(`Özel anahtar yazıldı (yalnızca sitenin ortam değişkenine girilir): ${file}`);
console.log(`Motorun ayarı: STEMLAB_PERMIT_PUBLIC_KEY=${publicKeyText(privateKey)}`);
