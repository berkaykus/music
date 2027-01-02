# Mimari

Amaç: kullanıcı bir müzik dosyası yükler; sistem şarkıyı enstrüman kanallarına
(vokal, davul, bas, gitar, piyano/klavye, diğer; istenirse davul ve vokal alt
kanalları) ayırır; kullanıcı kanalları dinler ve WAV/FLAC/MP3 vb. olarak dışarı alır.

## Bileşenler

| Bileşen | Konum | Görev |
|---|---|---|
| Motor | `src/stemlab/` (`engine.py`, `audio.py`, `presets.py`, `backends/`, `pipeline.py`, `export.py`, `cli.py`) | Ses okuma, model çalıştırma, kanal üretimi, dışa aktarma, komut satırı |
| Sunucu | `src/stemlab/server/` | HTTP API, iş kuyruğu, dosya saklama, web arayüzünü sunma |
| Web arayüzü | `web/` (Vite + React + TypeScript) | Yükleme, ilerleme, kanal mikseri, dışa aktarma |

Arayüzün bir siteden açıldığı, aboneliğe bağlı ikinci çalışma biçimi: [CEVRIMICI.md](CEVRIMICI.md).

Motor ile sunucu arasındaki arayüz `src/stemlab/types.py` dosyasında sabittir.
Sunucu ile web arayüzü arasındaki arayüz aşağıdaki HTTP API'dir.

## Motor

### Ses işleme kuralları

1. Kaynak dosya ffmpeg ile okunur (mp3, wav, flac, m4a, ogg, aiff, opus, video içi ses…).
2. Çalışma biçimi 32 bit kayan nokta. Ara adımlarda 16 bit'e inilmez, tepe
   normalizasyonu uygulanmaz, kazanç değiştirilmez.
3. Modeller 44,1 kHz stereo çalışır. Kaynak farklıysa giriş yüksek kaliteli
   (soxr VHQ) yeniden örneklenir, çıkan kanallar kaynak örnek hızına geri çevrilir.
   Mono kaynak çift mono olarak işlenir, çıktı yeniden monoya indirilir.
4. Her kanal kaynakla aynı örnek hızında, aynı kanal sayısında ve aynı örnek
   sayısındadır; kanallar örnek hassasiyetinde hizalıdır.
5. `other` kanalı artık kanaldır: `other = miks − (vocals + drums + bass + guitar + piano)`.
   Böylece ana kanalların toplamı özgün miksi verir (toplam hatası < −100 dBFS).
   Alt kanallarda da aynı kural: son alt kanal üst kanaldan kalanı taşır.
6. Pratikte boş kanallar (`silent=True`) yine yazılır ama işaretlenir.

### Ön ayarlar

| Kimlik | Ad | Yöntem |
|---|---|---|
| `fast` | Hızlı | `htdemucs_6s` tek geçiş |
| `balanced` | Dengeli | `BS-Roformer-SW` 6 kanal tek geçiş |
| `studio` | Stüdyo | Önce özel vokal modeli ile vokal/enstrümantal, sonra enstrümantal üzerinde `BS-Roformer-SW` |

Alt ayırma (`presets.SPLITS`): davul → kick/snare/toms/hihat/cymbals
(`drumsep_5stems_mdx23c_jarredou`), vokal → ana/geri vokal (karaoke modeli), diğer →
wind/strings/organ/other_rest (`BS-Roformer MVSep Mega 53`: ortak gövde bir kez çalışır,
üç küçük çıkış katmanı ayrı dosyalardan yüklenir; `backends/direct.py`). Girdi her zaman üst
kanaldır, son alt kanal artıktır. Çıkışları örtüşen modelde zaman-frekans hücreleri alt
kanallar arasında paylaştırılır (`backends/sharing.py`), böylece toplam üst kanalı aşmaz.
Düzeyi eşiğin altında kalan alt kanal üretilmez. `auto_split` açıkken `split_*` seçenekleri
yok sayılır: boş çıkan üst kanal için model çalıştırılmaz, bölünecek bir yanı olmayan üst
kanal (ör. geri vokali olmayan vokal) alt kanal üretmez.

Model dosyaları ilk kullanımda indirilir ve `STEMLAB_MODELS` klasöründe saklanır.
Varsayılan klasörler `src/stemlab/paths.py` içinde tanımlıdır: kök klasör
Windows'ta `%LOCALAPPDATA%\stemlab`, macOS'ta `~/Library/Application Support/stemlab`,
Linux'ta `~/.local/share/stemlab`; modeller `models/`, işler `data/`, ffmpeg `bin/` altında.

### Test motoru

`STEMLAB_BACKEND=fake` ortam değişkeni ile model indirmeyen, süzgeç tabanlı,
hızlı ve deterministik bir ayırıcı devreye girer. Sunucu ve arayüz testleri bunu
kullanır. Kurallar (hizalama, toplam = miks) bu ayırıcıda da geçerlidir.

### Komut satırı

```
stemlab separate sarki.mp3 -o cikti/ --preset studio --split-drums --format wav --bit-depth 24
stemlab separate sarki.mp3 -o cikti/ --auto --pitch -2      # otomatik bölme, 2 yarım ton pes
stemlab transcribe cikti/ -o notalar/ --no-piano --fewer-notes   # ayrılmış kanallardan nota
stemlab serve --host 127.0.0.1 --port 8000
stemlab presets
```

## Sunucu (HTTP API)

Taban yol `/api`. JSON alan adları snake_case. Hata gövdesi: `{"detail": "..."}`.
Veri klasörü `STEMLAB_DATA` (varsayılan: kullanıcı kök klasöründe `data/`):
`data/jobs/<id>/` altında `job.json`, `source.<uzantı>`, `stems/<ad>.wav`,
`preview/<ad>.mp3`, `peaks.json`. İşler yeniden
başlatmada diskten geri yüklenir (yarıda kalan iş `error` olur). Aynı anda tek iş
çalışır, diğerleri sırada bekler.

### Tipler

```jsonc
// Job
{
  "id": "a1b2c3d4e5f6",
  "filename": "sarki.mp3",
  "title": "sarki",                    // dosya adından ya da etiketten
  "status": "queued|running|done|error|cancelled",
  "progress": 0.42,                    // 0..1
  "stage": "separate",                 // decode|separate|split_drums|split_vocals|finalize
  "message": "Enstrümanlar ayrılıyor…",
  "queue_position": 0,                 // running/done için 0
  "created_at": "2026-12-26T10:00:00Z",
  "started_at": null,                  // iş çalışmaya başlayınca dolar; sıradayken null
  "finished_at": null,
  "options": {"preset": "studio", "split_drums": false, "split_vocals": false},
  "source": {"duration": 215.3, "sample_rate": 44100, "channels": 2, "codec": "mp3", "bit_depth": null},
  "stems": [                           // yalnızca status=done iken dolu
    {"name": "vocals", "label": "Vokal", "parent": null, "peak": 0.91, "rms_db": -18.2, "silent": false,
     "color": "#e879f9"}
  ],
  "result": {"device": "cpu", "models": ["..."], "elapsed_seconds": 512.0, "reconstruction_error_db": -140.0, "warnings": []},
  "error": null
}
```

Kanal etiketleri: vocals=Vokal, drums=Davul, bass=Bas, guitar=Gitar,
piano=Piyano, other=Diğer, kick=Kick, snare=Trampet, toms=Tomlar,
hihat=Hi-hat, cymbals=Ziller, ride=Ride, crash=Crash (son ikisi yalnızca eski işlerde),
lead_vocals=Ana vokal, backing_vocals=Geri vokal, wind=Üflemeliler, strings=Yaylılar,
organ=Org, other_rest=Diğer (kalan). Tam liste `server/schemas.py` içindedir.

### Uç noktalar

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/health` | `{"status":"ok","version":"0.1.0","device":"cpu","device_name":"…","backend":"…"}` |
| GET | `/api/presets` | `[{"id","label","description","stems":[…],"models":[…],"supports_drum_split","supports_vocal_split","supports_other_split","relative_speed"}]` |
| POST | `/api/jobs` | `multipart/form-data`: `file` (ses dosyası), `options` (JSON metni: `{"preset","auto_split","split_drums","split_vocals","split_other"}`; hiçbir bölme alanı verilmezse `auto_split` açık sayılır, yalnızca `split_*` verilirse elle seçim geçerlidir; ön ayarın desteklemediği `split_other` → `422`) → `201` + Job. Geçersiz ses dosyası → `400`. |
| GET | `/api/jobs` | Job listesi, yeniden eskiye |
| GET | `/api/jobs/{id}` | Job |
| DELETE | `/api/jobs/{id}` | Çalışıyorsa iptal eder, sonra işi ve dosyalarını siler → `204` |
| POST | `/api/jobs/{id}/cancel` | Çalışan/sıradaki işi iptal eder, kaydı tutar → Job |
| GET | `/api/jobs/{id}/events` | `text/event-stream`. Her olay `event: job` + `data: <Job JSON>`; iş bitince son olay gönderilir ve akış kapanır. 15 sn'de bir `: ping` yorumu. |
| GET | `/api/jobs/{id}/source/audio` | Özgün dosyanın önizlemesi (MP3 192 kb/sn, `Range` destekli) |
| GET | `/api/jobs/{id}/source/peaks?points=1200` | Özgün dosyanın dalga biçimi verisi (kanal uç noktasıyla aynı biçim) |
| GET | `/api/jobs/{id}/stems/{name}/audio` | Kanal önizlemesi (MP3 192 kb/sn, `Range` destekli). Önizlemeler iş biterken hazırlanır; tüm kanallarda örnek hizası aynıdır. |
| GET | `/api/jobs/{id}/stems/{name}/peaks?points=1200` | `{"points":1200,"peaks":[0..1,…]}` dalga biçimi verisi |
| GET | `/api/jobs/{id}/stems/{name}/download?format=wav&bit_depth=24` | Tek kanalı dosya olarak indirir |
| POST | `/api/jobs/{id}/export` | Aşağıdaki gövde → dosya (`Content-Disposition: attachment`) |
| GET | `/api/jobs/{id}/pitch` | Ton ayarının durumu (aşağıda) |
| PUT | `/api/jobs/{id}/pitch` | `{"semitones":{"vocals":2.0,…},"preserve_voice":true}` → durum. Bilinmeyen kanal ya da −12…+12 dışı değer → `422`. Üretim arka planda yürür; yeni ayar, süren üretimi iptal eder ama hâlâ gereken kanalları yeniden kullanır. |
| POST | `/api/jobs/{id}/pitch/cancel` | Süren üretimi bırakır; çalınan ses eski ayarda kalır |
| GET | `/api/jobs/{id}/notes` | Nota çıkarmanın durumu ve özeti (aşağıda) |
| POST | `/api/jobs/{id}/notes` | Nota çıkarmayı başlatır → durum. İsteğe bağlı gövde: `{"guitar":true,"piano":true}`. Sürerken yeniden çağrılırsa bir şey değişmez; hazırken yeniden çıkarır. `librosa` yoksa `503`. |
| POST | `/api/jobs/{id}/notes/cancel` | Süren üretimi bırakır; varsa önceki sonuç kalır |
| GET | `/api/jobs/{id}/notes/tab?part=bas` | `bas` ya da `gitar` tabı, düz metin (tab yazılmadıysa `404`) |
| GET | `/api/jobs/{id}/notes/files/{ad}` | Özetteki dosyalardan biri |
| GET | `/api/jobs/{id}/notes/zip` | Nota dosyalarının tümü |
| POST | `/api/jobs/{id}/notes/to-folder` | Yalnızca masaüstü: `{"folder","files":["…"]\|null}` → `export-to-folder` ile aynı yanıt; `null` = tümü |

```jsonc
// POST /api/jobs/{id}/export gövdesi
{
  "stems": ["vocals", "drums"],        // boş/eksik = tüm kanallar (alt kanallar dahil değil)
  "format": "wav",                     // wav|flac|aiff|mp3|m4a|ogg
  "bit_depth": "24",                   // "16"|"24"|"32f" (wav/flac/aiff)
  "sample_rate": null,                 // null = kaynak; 44100|48000|88200|96000
  "bitrate_kbps": 320,                 // mp3/m4a/ogg
  "layout": "separate",                // separate → ZIP (tek kanal seçiliyse doğrudan dosya)
                                       // multichannel → tek çok kanallı WAV/FLAC
                                       // mixdown → gains_db uygulanmış tek stereo dosya
  "gains_db": {"vocals": -3.0},        // yalnızca mixdown; listede olmayan kanal 0 dB
  "pitch": true                        // false = ton değişikliği olmadan
}
```

Bir kanal ile onun alt kanalı aynı miks ya da çok kanallı dosyada istenirse `422` döner
(ses iki kez sayılırdı).

### Ton değiştirme

`stemlab.pitch.shift(ses, örnek_hızı, yarım_ton, preserve_formants)` süreyi, örnek sayısını ve
zaman eksenini korur. Rubber Band R3 (`pedalboard`) kullanılır; kitaplığın sabit oranlı
çağrısı uzun seste zamanı kaydırdığı için (150 sn'de 40–60 ms ölçüldü) ses önce esnetilir,
sonra `soxr` ile özgün boyuna getirilir ve başlangıç gecikmesi ölçülerek geri alınır. Vokal
ailesinde ses rengi, kısa süreli tayf zarfı özgün sesinkine getirilerek korunur.

Durum yanıtı: `{"state":"idle|rendering|error","progress","message","applied","requested","versions"}`.
`applied` çalınan ve dışa aktarılan ayardır; yeni ayar ancak bütün kanalları hazır olunca
`applied` olur. `versions` sesi değişmiş kanal → sürüm adıdır (`p200` = +2,00 yarım ton,
`m350` = −3,50, sondaki `f` = ses rengi korunmuş). Kanal ses ve dalga biçimi adresleri
`?v=<sürüm>` alır; geçerliliğini yitirmiş sürüm `404` döner, böylece tarayıcı eski sesi çalmaz.

Ayar `jobs/<id>/pitch.json`, ses `jobs/<id>/pitch/<kanal>.<sürüm>.{wav,mp3,json}` içinde
durur; dosyalar geçici adla yazılıp bitince yeniden adlandırılır. Yalnızca geçerli ayarın
(üretim sürerken istenen ayarın da) dosyaları tutulur. Aynı anda en çok `min(8, çekirdek−1)`
kanal, 4 GB bellek payı içinde işlenir; ayırma sürerken bu sayı `max(1, çekirdek/4)` olur.
Kitaplık çağrısı yarıda kesilemez: iptal edilen kanal arka planda biter ve atılır. Sunucu
üretim sırasında kapanırsa eski ses geçerli kalır, durum `error` olur ve ayarın yeniden
uygulanması istenir.

### Nota çıkarma

`stemlab.transcribe` işin özgün kanallarından (ton değişikliği yansımaz) bas, ana vokal ve davul
notalarını, şarkının akorlarını, tonunu, temposunu, ölçüsünü ve akordunu çıkarır. Durum yanıtı:
`{"state":"idle|running|ready|error","progress","message","summary"}`. `summary` hazır sonuçtur;
yeniden çıkarma sürerken eskisi kalır: `key` ve `alternatives` (`{"name","score"}`),
`key_confidence`, `tempo`, `tempo_alternative`, `tempo_steady`, `meter`, `meter_is_guess`,
`measure_starts` (MusicXML'deki ölçülerin kayıttaki başları, saniye; önceki sürümün sonuçlarında boş),
`pickup_beats` (eksik ilk ölçünün vuruşu; 0'dan büyükse ilk ölçü 0 numaradır), `chords`,
`tuning_hz`, `tuning_cents`, `parts` (`{"name","count"}`; `bas`, `vokal`, `davul` her zaman, `gitar` ve `piyano` yalnız yazıldıysa), `warnings`,
`files` (`{"name","part","kind":"midi|musicxml|tab|chords|info","bytes"}`).

`chords` aralıksız akor listesidir (önceki sürümün sonuçlarında boş): `start`, `end`, `measure`
(`measure_starts` içindeki sıra), `beat`, `beats`, `name_tr`, `name_en`, `degree`, aynı üçünün
sade hâli `simple_*`, `confidence`, `detail_confidence`, `sure`. Arayüz ayrıntılı ile sade
arasında yeniden çıkarmadan geçer. Akorlar vuruşlara oturtulur (`chords.py`): gitar, piyano ve
diğer kanalının tayf tepelerinden ses sınıfları, bas notalarından kök ve çevrim okunur; vokal
katılmaz. Ayrıntısı kuşkulu akor (`sure: false`) çizelgede "?" ile, MusicXML ve MIDI'de sade
adıyla yazılır. MusicXML'de bas ve vokal `<harmony>`, `notalar.mid` "akor" izi ve işaretler taşır.

**Akor modeli** (`chordnet.py`): Jiang ve ark. (ISMIR 2019) ağının ONNX kopyası, onnxruntime ile
(audio-separator'ın bağımlılığı) işlemcide çalışır; adresi, sürümü ve özeti `models.py` içindeki
`CHORD_MODEL`'dedir. Davulsuz ve vokalsiz sesin (bas dahil) sabit Q dönüşümünü okur, 301 akorun log
olasılığını verir. Yanında yayımlanan küçük JSON tablosu indirilmez, kodda `VOCABULARY` olarak
durur. `chords.py` önce yalnız kromayla, sonra ağın puanını her duruma ekleyerek iki kez çözer:

- Ağın bilmediği akor (5'li, 6, m6, add9, madd9) en yakın akorun puanını biraz eksiğiyle alır. Ağ bir
  yere "akor yok" derse orada söz kromanındır.
- Kromadan okunan sus, add9 ve 6'lı adlar, kök aynı kaldıkça ya da adın güveni 0,8'i geçince korunur;
  9'lu, eksik (dim, m7b5) ve aug adları kök aynı ve ad kuşkusuzsa korunur.
- Ton dışı bir üçlü kromada da yoksa akor 5'li yazılır (ağ 5'li akora majör der). Sade ad, ağın
  majör/minör seçimidir.

Eşlik enerjisinin %70'inden çoğu piyano kanalındaysa ağ kullanılmaz: yalnız piyano çalan kayıtlarda
sonucu bozdu. onnxruntime, dosya ya da bağlantı yoksa ilk çözüm yazılır, nedeni `warnings` içinde
söylenir. Kullanılan yöntem `bilgi.txt`'de "Akor yöntemi" satırındadır. Çözülen gitar notalarını
akor türüne katmak denendi ve alınmadı. İcra edilen akorla uyum arttı; ama kromadan okunan sus, add9
ve 6'lı adlar korunursa akor kâğıdındaki 7'lilerle uyum, korunmazsa yapay örneklerde add9 ve 6'lı
adların doğruluğu düştü.

**Gitar ve piyano** (`polyphonic.py`, `crnn.py`) hazır eğitilmiş ağlarla çözülür: ses 16 kHz'e
indirilir, 10 saniyelik pencerelerden her birinin ortadaki 8 saniyesi kullanılır, ağın başlangıç,
bitiş, süre ve şiddet eğrilerinden notalar okunur. Ağlar yalnız işlemcide çalışır. Adresler, boyutlar
ve SHA-256 özetleri `models.py` içindeki `NOTE_MODELS` sözlüğündedir; dosyalar ilk kullanımda ayırma
modelleriyle aynı yoldan iner. `.pth` dosyası yalnız `weights_only=True` ve izin verilen türler
listesiyle açılır. Model inemezse ya da `torch` yoksa diğer partiler yine yazılır, nedeni
`warnings` içinde söylenir. Ağlar çekirdeklerin yarısını, en çok 4'ünü kullanır; ayırma sürerken
çekirdeklerin dörtte birine iner. `STEMLAB_BACKEND=fake` iken bu ağların ve akor modelinin yerine `standin.py` çalışır.

Gitar tabı (`fretboard.py`) en az zorlanan parmak konumlarını arar: tel başına bir nota, 0–22. perde,
basılan perdeler arasında en çok 4 fark. Sığmayan nota tab ve notadan çıkarılır, MIDI'de kalır;
sayısı uyarıda yazar. Piyano (`piano.py`) iki ele bölünür. İki partide de nota süreleri okunaklı
olsun diye aynı portedeki sonraki başlangıca kadar kısaltılır; MIDI özgün süreyi taşır. MusicXML'de
gitar bir oktav yukarı yazılır (bas gibi) ve tel/perde bilgisi taşır; piyano `<staves>2</staves>`
ve `<backup>` kullanır.

Dosyalar geçici klasörde üretilir, bitince `jobs/<id>/notes/<sürüm>/` olarak taşınır; özet
`jobs/<id>/notes.json` içindedir. Aynı anda tek şarkı işlenir (motor yaklaşık bir çekirdek
kullanır), diğerleri sırada bekler. İptal, aşama aralarında ve gitar ile
piyanoda pencere aralarında uygulanır; o ana kadarki çalışma atılır. Sunucu üretim sırasında kapanırsa durum
sonraki açılışta `error` olur.

### Sistem ve masaüstü uç noktaları

`create_app(engine=None, data_dir=None, desktop=None, bind_host="127.0.0.1")`:
`desktop` bir `DesktopBridge` (bkz. `types.py`) ise ve köprü kullanılabilir
durumdaysa (`available`; her istekte yeniden bakılır) sunucu masaüstü kipindedir.
Pencere açılamayıp arayüz tarayıcıda gösterildiğinde `available` yanlıştır; arayüz
olağan tarayıcı indirmesine döner. Başlatıcı, süren iş olup olmadığını
`app.state.is_busy()` ile süreç içinden sorar (kapatma onayı için).

Sunucu yanıtları `Content-Security-Policy: frame-ancestors 'none'` ve
`X-Frame-Options: DENY` başlıklarını taşır; arayüz başka bir sayfanın içine
gömülemez.

**Güvenlik:** sunucu yalnızca kendi adresine gelen istekleri kabul eder. `Host`
başlığı `127.0.0.1:<kapı>` / `localhost:<kapı>` / `[::1]:<kapı>` değilse ya da
`Origin` başlığı varsa ve aynı kaynak değilse istek `403` ile reddedilir (başka bir
web sayfasının yerel sunucuya istek göndermesini ve DNS yeniden bağlama saldırısını
önler). `--host` ile bilinçli olarak ağa açıldığında bu denetim, sunucunun
dinlediği adresleri de kabul eder.

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/system` | Aşağıdaki System nesnesi |
| POST | `/api/system/gpu-pack/install` | NVIDIA hızlandırma paketini arka planda kurar → `202` + System. Kurulum sürerken yeniden çağrılırsa `409`. Ayırma işi çalışırken de kurulabilir. |
| POST | `/api/system/gpu-pack/cancel` | Süren kurulumu iptal eder → System |
| POST | `/api/system/gpu-pack/remove` | Paketi kaldırır → System |
| POST | `/api/system/open-folder` | Gövde `{"which": "data"|"models"|"logs"}` ya da `{"path": "<daha önce seçilmiş/yazılmış klasör>"}`; klasörü dosya gezgininde açar → `204`. Yalnızca masaüstü kipinde, değilse `404`. |
| POST | `/api/system/pick-folder` | Yerel klasör seçme penceresini açar → `{"path": "C:\\…"}` ya da vazgeçilirse `{"path": null}`. Yalnızca masaüstü kipinde. |
| POST | `/api/jobs/{id}/export-to-folder` | `/export` ile aynı gövde + `"folder"` → dosyaları doğrudan o klasöre yazar (ZIP yok) → `{"folder", "files": ["ad.wav", …], "warnings": ["…"]}`. `folder` yalnızca bu oturumda `pick-folder` ile seçilmiş bir klasör olabilir, değilse `403`. Var olan dosyaların üzerine yazmaz; ad çakışırsa `" (2)"` ekler. Yalnızca masaüstü kipinde. |

`POST /api/jobs/{id}/export` ve `…/download` yanıtları, dışa aktarma uyarısı varsa
(ör. 16/24 bit'te kırpma) `X-Stemlab-Warnings` başlığını taşır: URL kodlanmış,
JSON dizisi biçiminde Türkçe iletiler.

```jsonc
// System
{
  "version": "0.1.0",
  "ready": true,                        // aygıt belirlendi mi (PyTorch arka planda yüklenir)
  "desktop": true,                      // yerel pencere kullanılabilir mi
  "device": "cpu", "device_name": "…", "backend": "audio-separator",
  "paths": {"data": "C:\\…\\data", "models": "…", "logs": "…"},
  "disk": {"jobs_bytes": 0, "models_bytes": 0, "free_bytes": 0},
  "gpu_pack": {
    "supported": true, "nvidia_detected": true, "gpu_name": "NVIDIA GeForce RTX 4070",
    "installed": false, "active": false, "needs_restart": false,
    "cuda_unavailable": false,          // paket yüklü ama ekran kartı kullanılamıyor (sürücü eski)
    "broken": false,                    // paket kurulu ama yüklenemedi; bu oturum işlemciyle çalışıyor
    "version": null,
    "download_mb": 2600,
    "task": {"state": "idle|running|done|error|cancelled", "progress": 0.0, "message": ""}
  }
}
```

`GET /api/health` de `ready` alanını taşır ve PyTorch'un yüklenmesini beklemez;
`ready` yanlışken `device` geçici olarak `"cpu"`, `device_name` "Aygıt belirleniyor…"
olur.

**NVIDIA hızlandırma paketi** (`gpu_pack.py`): kurulum programı işlemci sürümüyle
gelir; paket `%LOCALAPPDATA%\stemlab\gpu-pack` altına kurulur. Her kurulum yeni bir
`p-<kimlik>` klasörüne yapılır, en sonda işaret dosyası ona çevrilir; geçerli
olmayan klasörler bir sonraki açılışta silinir. Açılışta paket ayrı bir süreçte
denenir; yüklenemiyorsa o oturumda kullanılmaz (`broken`) ve program işlemciyle
sürer, dosyaları silinmez. Programın beklediği PyTorch sürümü değişirse eski paket
geçersiz sayılır ve yeniden kurulması istenir.

Sunucu ayrıca `web/dist` klasörünü `/` altında sunar (SPA; bilinmeyen yollar
`index.html` döner). Geliştirmede Vite `/api` isteklerini `http://127.0.0.1:8000`
adresine yönlendirir.

## Web arayüzü

Tek sayfa, Türkçe. Akış:

1. **Yükleme**: sürükle-bırak ya da dosya seç; ön ayar (Hızlı/Dengeli/Stüdyo) ve
   alt ayırma seçenekleri; "Ayır" düğmesi.
2. **İlerleme**: aşama metni, yüzde, sıra konumu, iptal.
3. **Mikser**: her kanal için renkli dalga biçimi, solo / sessiz / ses düzeyi,
   ortak oynatma başlığı ve zaman çizgisi, eşzamanlı oynatma, kanal başına indirme.
4. **Dışa aktarma**: kanal seçimi, biçim, bit derinliği, örnek hızı, düzen
   (ayrı dosyalar ZIP / çok kanallı tek dosya / mikserdeki düzeylerle miks).
5. **Geçmiş**: önceki işler listesi; aç, sil.

## Çalıştırma

```
uv sync --extra cpu            # ya da --extra gpu
(cd web && npm install && npm run build)
uv run stemlab serve           # http://127.0.0.1:8000
```
