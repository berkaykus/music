# stemlab

Bir müzik dosyasını enstrüman kanallarına ayırır ve kanalları WAV, FLAC, AIFF,
MP3, M4A ya da OGG olarak dışarı verir.

- **Ana kanallar:** vokal, davul, bas, gitar, piyano, diğer
- **Alt kanallar:** davul → kick, trampet, tomlar, hi-hat, ziller; vokal → ana vokal,
  geri vokal; diğer → üflemeliler, yaylılar, org, kalan. "Otomatik" seçiliyken (varsayılan)
  program vokali ve diğer kanalını şarkıda bulduklarına göre kendi böler; bulunmayan
  enstrümanın kanalı üretilmez. Davul tek kanal kalır, yalnızca istenirse parçalarına ayrılır
- **Ton değiştirme:** süreyi değiştirmeden −12…+12 yarım ton; şarkının tümü için (davullar
  varsayılan olarak hariç) ya da kanal başına. Dinlenen ve dışa aktarılan ses aynıdır
- **Nota ve akor çıkarma:** bas, ana vokal, davul, gitar ve piyanonun notaları, şarkının
  tonu, temposu ve ölçüsü; MIDI, MusicXML, bas ve gitar tabı. Akorlar ölçü ölçü, ayrıntılı (Lasus4, Sol7, Rem/Fa) ya da
  sade (majör, minör, 5'li) adlarıyla gösterilir ve oynatmayla birlikte izlenir. Yanlış bulunan
  tempo, ölçü, ölçü başı ve ton elle verilebilir; akorlar tek tek değiştirilebilir, bölünebilir
  ya da silinebilir ve düzeltme bütün nota dosyalarına yazılır
- **Dışa aktarma:** ayrı dosyalar (ZIP), tek çok kanallı dosya ya da mikserdeki
  düzeylerle tek miks; 16 / 24 bit ya da 32 bit kayan nokta

Her şey kendi bilgisayarınızda çalışır; ses dosyaları dışarı gönderilmez. İnternet
yalnızca kurulumda ve modeller ilk kez indirilirken gerekir.

## Windows'ta kurulum

Gereken: Windows 10 ya da 11 (64 bit), program için yaklaşık 3 GB, modeller için
1–2 GB boş disk alanı. Yönetici yetkisi gerekmez.

1. Deponun **Releases** sayfasından `stemlab-…-setup.exe` dosyasını indirip
   çalıştırın.
2. Windows "Bilinmeyen yayıncı" uyarısı gösterirse **Ek bilgi → Yine de çalıştır**
   deyin; kurulum programı dijital olarak imzalı değildir.
3. Kurulum bitince **stemlab** Başlat menüsünde ve masaüstünde yer alır.

Kurulum programı gerekenlerin hepsini kendi içinde getirir: Python ve
kitaplıklar, ffmpeg, Visual C++ çalışma zamanı. Pencere için gereken Edge WebView2
bileşeni Windows 11'de hazırdır; yoksa kurulum sırasında indirilir. İnternet
bundan sonra yalnızca modeller ilk kez indirilirken gerekir (55 MB – 900 MB).

**NVIDIA ekran kartı:** program her bilgisayarda çalışsın diye işlemci sürümüyle
kurulur. NVIDIA kartınız varsa uygulamada **Ayarlar → NVIDIA hızlandırma
paketi → İndir ve kur** deyin (yaklaşık 2,6 GB indirme, 7 GB boş alan) ve stemlab'i
yeniden açın; ayırma süresi belirgin biçimde kısalır.

**Dosyaların yeri:** program `%LOCALAPPDATA%\Programs\stemlab` altına, modeller,
işler, ayarlar ve günlük `%LOCALAPPDATA%\stemlab` altına yazılır. Kaldırmak için
**Ayarlar → Uygulamalar → stemlab → Kaldır**; kaldırma sırasında modellerin ve
işlerin de silinip silinmeyeceği sorulur.

<details>
<summary>Kurulum programı olmadan, kaynak koddan kurmak</summary>

Depoyu indirin, `windows` klasöründeki **`Kur.bat`** dosyasına çift tıklayın.
Betik Python ortamını ve ffmpeg'i indirir, NVIDIA ekran kartı bulursa CUDA
sürümünü kendisi seçer (`Kur.bat -Device cpu` ya da `-Device gpu` ile elle
seçilebilir) ve masaüstüne kısayol koyar. Bu yolda program klasördeki `.venv`
içinde durur.

</details>

## Kullanım

1. Ses dosyasını pencereye bırakın ya da **Dosya seç** ile seçin.
2. Ön ayarı ve istiyorsanız davul / vokal alt ayırmasını seçip **Ayır**'a basın.
3. İş bitince mikserde her kanalı dinleyin: **S** yalnız o kanal, **M** sessiz,
   sürgü düzey. **Özgün kayıt** ile özgün dosyayla karşılaştırın.
4. **Dışa aktar** ile kanalları, biçimi ve düzeni seçin, hedef klasörü gösterin;
   dosyalar doğrudan o klasöre yazılır. Tek bir kanal için satırdaki indirme
   simgesi yeterlidir.

### Ön ayarlar

| Ön ayar | Model | İşlemcide süre | Ne zaman |
|---|---|---|---|
| Hızlı | `htdemucs_6s` | şarkı süresinin yaklaşık 0,5–1,5 katı | Taslak, hızlı deneme |
| Dengeli (varsayılan) | `BS-Roformer-SW` | yaklaşık 3 katı | Günlük kullanım |
| Stüdyo | `BS-Roformer-SW` + ayrı vokal modeli, üç geçiş | yaklaşık 10 katı | Son kalite |

Süreler 4 çekirdekli, ekran kartsız bir sunucuda ölçüldü. NVIDIA ekran kartıyla
süreler çok kısalır.

### Ölçülen ayırma kalitesi

SDR (dB; yüksek olan iyidir), 20 saniyelik dört gerçek çok kanallı kayıt ve bir
sentetik parça üzerinde, o kanalı içeren parçaların ortalaması:

| Ön ayar | Vokal | Davul | Bas | Gitar | Piyano | Diğer |
|---|---|---|---|---|---|---|
| Hızlı | 11,6 | 10,8 | 13,0 | 4,8 | 0,4 | −2,3 |
| Dengeli | 15,0 | 13,9 | 15,6 | 9,5 | 6,5 | 4,6 |
| Stüdyo | 15,1 | 14,0 | 15,8 | 9,7 | 6,6 | 5,0 |

Ölçümün sınırları: gerçek kayıtların hepsi aynı sanatçıya ve türe (indie rock)
ait; piyano yalnızca iki kayıtta ve çok kısık. Rakamlar yön gösterir, her şarkı
için güvence değildir. Stüdyo ile Dengeli arasındaki fark küçüktür (0,1–0,4 dB).

### Bilinmesi gerekenler

- **Kanalların toplamı özgün kaydı verir.** "Diğer" kanalı, modelin başka bir
  kanala koymadığı her şeyi taşır; bu yüzden modelin ayırma hatası da oraya düşer.
  Aynı kural alt kanallarda geçerlidir (ziller, geri vokal ve "kalan" kanalı kalanı taşır).
  Ton değiştirilmiş kanallar için bu eşitlik doğal olarak geçerli değildir.
- **Klavyeler:** model piyanoyu ayrı verir, elektrikli piyanonun çoğunu da piyano kanalına
  koyar. Org "Diğer"den ayrı çıkarılabilir; synth ve pad "Diğer"de kalır.
- **"Diğer"in alt kanalları** ana kanallar kadar temiz değildir. Ölçümde (20 saniyelik gerçek
  çok kanallı kayıt kesitleri, SDR ortalaması) üflemeliler 16,1 dB, org 7,0 dB, yaylılar
  5,7 dB çıktı; synth ve akordeon gibi sesler 39 kesitin 5'inde yanlışlıkla üflemeli, yaylı
  ya da org sayıldı.
- **Ton değiştirme:** kaydırılan kanallar kaydırılmayan davulla ±2 ms içinde hizalı kalır
  (ölçüldü). 130 Hz'in altında birbirine yakın iki nota birlikte çalarken perdeleri yarım
  tona kadar sapabilir; tek bas notalarında bu görülmez. Vokalde ses rengi korunur
  (kapatılabilir).
- **Akorlar** bir taslaktır. Ayarda kullanılmayan 90 gitar kaydında (GuitarSet, tek mikrofon) kök
  sürenin %77'sinde, majör/minör adı şarkının akor kâğıdına göre %75'inde doğru çıktı. Program sesin
  tayfından okuduğunu hazır bir akor modelinin (9 MB, ilk kullanımda iner) görüşüyle birleştirir;
  yalnız tayfla bu oranlar %69 ve %57'dir. Ayrıntılı ad (7'li, sus, 9'lu…) daha az güvenilirdir:
  program emin olduğunda bile icra edilen akorla birebir tutması %50 dolayındaydı; emin olmadığını
  "?" ile gösterir. Bozulmuş gitarda, riflerde ve makam müziğinde akorlar yanıltıcı olabilir.
  Model piyano ağırlıklı şarkıda kullanılmaz; inemezse akorlar yalnız tayftan yazılır. Hangi
  yöntemin kullanıldığı `bilgi.txt` dosyasında yazar; `--no-chord-model` modeli kapatır.
- **Gitar ve piyano notası** da taslaktır. Doğru notaların yaklaşık onda biri kaçar, yazılanların
  temiz gitarda yaklaşık onda biri, amfiden geçmiş gitarda altıda biri fazladandır (ölçüldü); yoğun,
  bozulmuş ya da çok kısık kanallarda sonuç daha kötüdür. Gitar tabı çalınabilir bir öneridir:
  denemede notaların %61'i kayıttaki gitaristin kullandığı telle aynı çıktı. İki kanal, 4 çekirdekli
  işlemcide dört buçuk dakikalık şarkıya yaklaşık 2,5 dakika ekler; ekrandan kapatılabilir.
- Şarkıda olmayan bir enstrümanın kanalı "boş" olarak işaretlenir.
- Kanallar kaynakla aynı örnek hızında ve uzunluktadır; birlikte bir DAW'a
  atıldığında hizalıdır.
- Pencere kapatılırsa süren iş yarıda kalır.
- Uygulama yalnızca bu bilgisayardan erişilir (127.0.0.1). Oturum açma yoktur;
  `stemlab serve --host 0.0.0.0` ile ağa açmayın.

## Komut satırı

```
stemlab separate sarki.mp3 -o cikti --preset balanced --split-drums --format wav --bit-depth 24
stemlab separate sarki.mp3 -o cikti --auto            # vokali ve diğer kanalını kendiliğinden böl (davul için --split-drums)
stemlab separate sarki.mp3 -o cikti --pitch -2        # 2 yarım ton pes; davullar değişmez
stemlab transcribe cikti -o notalar                   # ayrılmış kanallardan nota ve akor
stemlab transcribe cikti -o notalar --tempo half --beats-per-bar 3 --bar-shift 1 --key Dm  # elle
stemlab serve            # web arayüzü: http://127.0.0.1:8000
stemlab presets
```

Kurulum programıyla kurulan Windows sürümünde komut satırı aracı
`%LOCALAPPDATA%\Programs\stemlab\stemlab-cli.exe` dosyasıdır
(`stemlab-cli separate sarki.mp3 -o cikti`).

## Geliştirme

```
uv sync --extra cpu --extra dev      # NVIDIA için: --extra gpu
uv run pytest                        # model indirmeyen testler
uv run pytest -m slow                # gerçek modellerle testler
cd web && npm install && npm run dev # arayüz geliştirme (API: 127.0.0.1:8000)
cd web && npm run build              # web/dist klasörünü yeniler (depoya işlenir)
```

Yapı ve arayüz tanımları: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

- `src/stemlab/` — motor (ayırma, dışa aktarma), `server/` (HTTP API),
  `desktop.py` (masaüstü penceresi), `paths.py` (klasörler)
- `web/` — arayüz (TypeScript + React). Windows uygulaması bu arayüzü sistemdeki
  Edge WebView2 ile bir pencerede gösterir; aynı arayüz tarayıcıda da çalışır.
- `installer/` — Windows kurulum programı: derleme betiği (`build.ps1`), Inno Setup
  betiği, başlatıcılar ve kurulumu baştan sona deneyen `test-install.ps1`
- `windows/` — kaynak koddan kurulum ve başlatma betikleri
- `.github/workflows/ci.yml` — Linux ve Windows'ta otomatik denemeler; kurulum
  programını derler, kurar, gerçek modelle dener ve taslak sürüme yükler

## Modeller ve lisanslar

Bu program kişisel kullanım için hazırlanmıştır.

Modeller depoda ve kurulum programında yer almaz; ilk kullanımda
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
kitaplığının kaynaklarından ya da doğrudan Hugging Face'ten indirilir (adresler ve
SHA-256 özetleri `src/stemlab/models.py` içindedir). Topluluk modellerinin (BS-Roformer-SW,
MVSep Mega 53 çıkış katmanları, vokal, davul ve karaoke modelleri) lisans koşulları ve
kaynağı bu projede doğrulanmadı; topluluk kaynakları BS-Roformer-SW ağırlıklarının ticari
bir üründen çıkarıldığını öne sürüyor. Ticari kullanım ya da programın dağıtımı öncesinde
her modelin lisansı denetlenmelidir.

Akorlar için Jiang ve arkadaşlarının (ISMIR 2019) büyük dağarcıklı akor modeli kullanılır (9 MB).
Özgün depo MIT lisanslıdır; inen dosya, üçüncü bir kişinin (Hugging Face: `d0d0d9/prisjam-models`)
ONNX biçimine çevirip MIT lisansıyla yayımladığı kopyadır.

Gitar ve piyano notası için iki model daha iner (99 ve 49 MB). Model sayfalarında MIT lisansı yazar;
ancak piyano modelinin eğitildiği MAESTRO kayıtları ticari olmayan kullanım içindir. Bu yüzden
burada da kişisel kullanım varsayılır.

Ton değiştirme için kullanılan `pedalboard` (içindeki Rubber Band ile) GPLv3 lisanslıdır;
program dağıtılacaksa ya tümü GPL ile uyumlu olmalı ya da bu bileşen değiştirilmelidir.

Nota görünümü [alphaTab](https://alphatab.net) (MPL 2.0) ve Bravura nota yazı tipiyle (SIL OFL 1.1)
çizilir. alphaTab'ın koşulu gereği notadaki küçük alphaTab işareti kaldırılamaz ve gizlenemez.

Kurulum programı FFmpeg'in LGPL lisanslı, paylaşımlı kitaplıklı derlemesini
değiştirmeden içerir (kaynağı ve lisansı kurulum klasöründeki `ffmpeg\KAYNAK.txt`
ve `ffmpeg\LICENSE.txt` dosyalarındadır). Diğer bileşenlerin lisansları
`LISANSLAR.txt` dosyasında özetlenir.
