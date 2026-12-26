# stemlab

Bir müzik dosyasını enstrüman kanallarına ayırır ve kanalları WAV, FLAC, AIFF,
MP3, M4A ya da OGG olarak dışarı verir.

- **Ana kanallar:** vokal, davul, bas, gitar, piyano, diğer
- **İsteğe bağlı alt kanallar:** davul → kick, trampet, tomlar, hi-hat, ride, crash;
  vokal → ana vokal, geri vokal
- **Dışa aktarma:** ayrı dosyalar (ZIP), tek çok kanallı dosya ya da mikserdeki
  düzeylerle tek miks; 16 / 24 bit ya da 32 bit kayan nokta

Her şey kendi bilgisayarınızda çalışır; ses dosyaları dışarı gönderilmez. İnternet
yalnızca kurulumda ve modeller ilk kez indirilirken gerekir.

## Windows'ta kurulum

Gereken: Windows 10 ya da 11 (64 bit), yaklaşık 6 GB boş disk alanı. NVIDIA ekran
kartı varsa ayırma çok daha hızlıdır; yoksa işlemciyle çalışır.

1. Bu depoyu indirin (GitHub'da **Code → Download ZIP**) ve bir klasöre açın.
2. `windows` klasöründeki **`Kur.bat`** dosyasına çift tıklayın. Yönetici yetkisi
   istemez. Kurulum Python ortamını ve ffmpeg'i indirir; NVIDIA ekran kartı
   bulursa CUDA sürümünü kendisi seçer.
3. Masaüstünde oluşan **stemlab** kısayolu ile uygulamayı açın.

İlk ayırmada seçilen ön ayarın modeli indirilir (55 MB – 900 MB). Sonraki
kullanımlarda indirme olmaz.

Kurulumu elle yönlendirmek için: `Kur.bat -Device cpu` ya da `Kur.bat -Device gpu`.

Dosyaların yeri: uygulama klasörünüzdeki `.venv` (Python ortamı) ve
`%LOCALAPPDATA%\stemlab` (modeller, işler, ffmpeg, günlük). Kaldırmak için bu iki
klasörü ve kısayolları silmeniz yeterlidir.

## Kullanım

1. Ses dosyasını pencereye bırakın ya da **Dosya seç** ile seçin.
2. Ön ayarı ve istiyorsanız davul / vokal alt ayırmasını seçip **Ayır**'a basın.
3. İş bitince mikserde her kanalı dinleyin: **S** yalnız o kanal, **M** sessiz,
   sürgü düzey. **Özgün kayıt** ile özgün dosyayla karşılaştırın.
4. **Dışa aktar** ile kanalları, biçimi ve düzeni seçip indirin; tek bir kanal için
   satırdaki indirme simgesi yeterlidir.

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
  Aynı kural alt kanallarda geçerlidir (crash ve geri vokal kalanı taşır).
- **Klavyeler:** model piyanoyu ayrı verir; org, synth ve pad çoğunlukla "Diğer"
  kanalında kalır.
- Şarkıda olmayan bir enstrümanın kanalı "boş" olarak işaretlenir.
- Kanallar kaynakla aynı örnek hızında ve uzunluktadır; birlikte bir DAW'a
  atıldığında hizalıdır.
- Pencere kapatılırsa süren iş yarıda kalır.
- Uygulama yalnızca bu bilgisayardan erişilir (127.0.0.1). Oturum açma yoktur;
  `stemlab serve --host 0.0.0.0` ile ağa açmayın.

## Komut satırı

```
stemlab separate sarki.mp3 -o cikti --preset balanced --split-drums --format wav --bit-depth 24
stemlab serve            # web arayüzü: http://127.0.0.1:8000
stemlab presets
```

Windows'ta komutlar `.venv\Scripts\stemlab.exe` altındadır.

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
- `windows/` — kurulum ve başlatma betikleri
- `.github/workflows/ci.yml` — Linux ve Windows'ta otomatik denemeler

## Modeller ve lisanslar

Modeller depoda yer almaz; ilk kullanımda
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
kitaplığının kaynaklarından indirilir. Topluluk modellerinin (BS-Roformer-SW,
vokal, davul ve karaoke modelleri) lisans koşulları bu projede incelenmedi;
ticari kullanım ya da modelleri içeren bir kurulum paketi dağıtmadan önce her
modelin lisansı denetlenmelidir.
