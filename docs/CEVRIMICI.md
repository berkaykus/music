# Çevrimiçi kip

Arayüz bir web sitesinden açılır; ayırma ve nota çıkarma kullanıcının bilgisayarındaki motorda
yapılır. Motor yalnızca oturum açmış hesabın paketi izin verdiği sürece çalışır. Ses dosyaları
bilgisayardan çıkmaz.

Varsayılan kip yereldir (`STEMLAB_MODE` tanımsız ya da `local`). Yerel programda oturum, izin ve
internet gerekmez; buradaki denetimlerin hiçbiri devreye girmez.

## Bileşenler

| Bileşen | Konum | Görev |
|---|---|---|
| Motor | `src/stemlab/server/online.py`, `permits.py` | Yalnızca 127.0.0.1'i dinler; isteğin geldiği siteyi ve izni denetler |
| Site sunucusu | `site/` (`api/permit.ts`, `api/payment-webhook.ts`) | Oturumu ve paketi denetler, kullanımı sayar, izni imzalar |
| Arayüz | `web/` → `web/dist-online` (`npm run build:online`) | Yerel arayüzle aynı kaynak; farkı `web/src/online/` içindedir |
| Hesaplar | Supabase (henüz kurulmadı) | Oturum; `subscriptions` ve `usage` tabloları |

## İstek akışı

1. Arayüz `http://127.0.0.1:47615/api/engine` adresinden motoru bulur: sürüm, kurulum kimliği.
2. Oturum belirteci, kurulum kimliği ve istenen özellikle siteden izin ister (`POST /api/permit`).
3. Site oturumu, paketi ve günlük hakkı denetler; 10 dakikalık imzalı izni verir.
4. Arayüz izni her istekte `Authorization: Bearer` ile motora gönderir.
5. Motor imzayı açık anahtarla, ayrıca süreyi, kurulum kimliğini ve özelliği denetler.

İki tür izin vardır. Özelliksiz izin hazır işleri okumaya, dışa aktarmaya ve akor düzeltmeye yeter.
Özellikli izin (`separate`, `studio`, `notes`, `pitch`) tek bir iş başlatır; böylece her iş sitede
sayılmış olur. İş başlamadıysa (ör. dosya okunamadı) aynı izin yeniden kullanılabilir.

Başlık taşıyamayan adresler (olay akışı, `<audio>`, bağlantı) için `POST /api/media-url` motorun
kendi imzaladığı, 5 dakika geçerli ve yalnızca o yola ait bir adres verir. `Origin` taşımayan istek
yalnızca bu imzayla kabul edilir.

Çevrimiçi kipte açık yollar `online.py` içindeki `ROUTES` listesidir; listede olmayan her yol
kapalıdır. Klasör seçme/açma, klasöre yazma ve ekran kartı paketi kurma bilerek kapalıdır. Yeni bir
uç nokta eklenince bir test, listeye alınmasını ya da bilerek kapatılmasını ister.

| Kod | Anlamı |
|---|---|
| `origin_not_allowed` | İstek izin verilen siteden gelmiyor |
| `permit_missing`, `permit_invalid`, `permit_wrong_engine` | İzin yok, bozuk ya da başka kuruluma ait |
| `permit_expired`, `permit_not_yet_valid` | Süresi dolmuş; ya da bilgisayarın saati geri (2 dakikalık fark hoş görülür) |
| `permit_used` | Bu izinle zaten bir iş başlatıldı |
| `feature_not_in_plan`, `daily_limit_reached` | Paket yetmiyor; arayüz abonelik penceresini açar |
| `not_available_online` | Yol bu kipte kapalı |

## Yayına alırken ayarlanacaklar

**Anahtar:** `cd site && npm run keys -- <depo dışında bir dosya>`. Özel anahtar yalnızca sitenin
`PERMIT_PRIVATE_KEY` değişkenine girilir, depoya konmaz. Ekrana basılan açık anahtar motora gider.
Değiştirirken motora önce iki açık anahtar birlikte verilir, site sonra yeni anahtara geçer.

| Yer | Değişken | Açıklama |
|---|---|---|
| Motor | `STEMLAB_MODE` | `online` |
| | `STEMLAB_SITE_ORIGINS` | Sitenin tam adresi, ör. `https://ornek.com`; virgülle birden çok. `www` ayrı adrestir |
| | `STEMLAB_PERMIT_PUBLIC_KEY` | Açık anahtar; virgülle birden çok |
| Site | `PERMIT_PRIVATE_KEY` | Gizli |
| | `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | İkincisi gizli |
| | `SUPABASE_JWT_SECRET` | Gizli; yalnızca proje eski HS256 yöntemini kullanıyorsa. Boşsa açık anahtarlar okunur |
| Arayüz derlemesi | `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` | Herkese açık değerler |
| | `VITE_STEMLAB_ENGINE_DOWNLOAD`, `VITE_STEMLAB_ENGINE_PORTS` | Kurulum dosyasının adresi; motorun kapısı |

Supabase'de `site/supabase/migrations/0001_abonelik.sql` çalıştırılır ve site adresi yönlendirme
adreslerine eklenir. Sitede bilinmeyen yollar `index.html` dosyasına yönlendirilmeli; `web/dist-online`
ile `site/api` aynı alan adından sunulmalıdır. Ayar eksik ya da hatalıysa motor açılmaz.

## Bilgisayarda deneme (sahte hesaplarla)

```
cd web && VITE_STEMLAB_AUTH=fake npm run build:online
cd ../site && npm install && npm run keys -- /guvenli/yer/anahtar.env
npm run dev -- --key /guvenli/yer/anahtar.env      # http://localhost:5180, motorun ayarlarını yazar
STEMLAB_BACKEND=fake STEMLAB_MODE=online STEMLAB_SITE_ORIGINS=http://localhost:5180 \
  STEMLAB_PERMIT_PUBLIC_KEY=<ekrandaki anahtar> uv run stemlab serve
```

`ucretli` ile başlayan e-posta abonelikli, diğerleri ücretsiz hesaptır; `yanlis` dışında her parola
geçer. Sahte oturum yalnızca geliştirme sunucusunda geçerlidir.

## Ne korur, ne korumaz

Korur: başka sitelerin motoru kullanmasını, oturumsuz ve paketi yetmeyen kullanımı, iznin başka
bilgisayara taşınmasını, izin içeriğinin değiştirilmesini, motorun ağdan erişilmesini. Abonelik
bitince çalışma en geç izin süresi sonunda durur; başlamış iş tamamlanır.

Korumaz:

- **Modeller ve program kullanıcının bilgisayarındadır. Kararlı biri denetimi koddan çıkarabilir ya
  da yerel kipi açabilir.** Bu düzen dürüst kullanıcıyı yönlendirir, kopya koruması değildir. Kesin
  koruma ancak ayırma sunucuda yapılırsa olur; o da ekran kartlı sunucu gideri demektir.
- İşler hesaba değil bilgisayara aittir: aynı bilgisayardaki ikinci hesap öncekinin işlerini görür.
- Aynı bilgisayardaki başka bir program `Origin` başlığını taklit edebilir; yine de izin gerekir.
- Kullanılmış izin listesi bellektedir; motor yeniden açılırsa süresi dolmamış bir izin bir kez daha
  iş başlatabilir.
- Alınıp kullanılmayan izin de günlük haktan düşer.

## Tarayıcılar

Yalnızca Chromium 159'da (Linux, penceresiz) denendi. Site genel ağdaymış gibi işaretlendiğinde
tarayıcı motora erişim için izin istedi; izin yokken istek engellendi, izin verilince çalıştı. Motor
`Access-Control-Allow-Private-Network` başlığını da gönderir, ancak bu Chromium o ön isteği göndermedi.

**Yayından önce gerçek bir HTTPS alan adından denenmeli.** Aşağıdakiler bellekten yazıldı, denenmedi:

- Chrome ve Edge: yerel ağ izni penceresinin görünümü ve iznin Türkçe adı.
- Safari: HTTPS sayfadan `http://127.0.0.1` adresine isteği karışık içerik sayıp engelleyebilir.
- Firefox: 127.0.0.1'e izin vermesi beklenir; kendi yerel ağ izni sorusu çıkabilir. İzin durumu
  okunamazsa arayüz "motor çalışmıyor" ekranını gösterir.

## Açık kararlar

- Ödeme sağlayıcısı. Seçilene kadar `api/payment-webhook.ts` her bildirimi reddeder.
- Paketler, fiyatlar, günlük haklar: `site/src/plans.ts` içindeki sayılar yer tutucudur.
- Alan adı.
- Motorun paketlenmesi: ayrı ve daha küçük bir kurulum mu, yoksa bugünkü kurulum ikinci bir kısayolla
  mı. Masaüstü penceresi çevrimiçi kipte açılmaz; motoru arka planda başlatan, Başlat menüsünden açılan
  ve ayarları (`STEMLAB_*`) taşıyan bir başlatıcı henüz yoktur. "Motoru indir" adresi yer tutucudur.
