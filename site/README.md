# stemlab sitesi: izin sunucusu

Çevrimiçi kipin sunucu tarafı. Düzenin tamamı, ortam değişkenleri ve deneme adımları:
[`docs/CEVRIMICI.md`](../docs/CEVRIMICI.md).

```
npm install
npm test            # birim testleri, ağ gerekmez
npm run typecheck
npm run keys -- <depo dışında bir dosya>
npm run dev -- --key <o dosya>
```

`api/` içindeki dosyalar Vercel işlevleri olarak tasarlandı; Vercel'de henüz denenmedi. Çalışma
zamanındaki tek bağımlılık `jose`'dir (Supabase oturum belirtecinin doğrulanması).

## Kötüye kullanım ve istek sınırı

Kodda yapılmadı, yayından önce barındırma hizmetinde ayarlanmalı:

- `/api/permit` için hesap ve IP başına dakikalık sınır. Olağan kullanım, 10 dakikada bir okuma izni ve
  her iş için bir izindir.
- Kayıt ve e-posta bağlantısı için Supabase'in sınırları ve robot denetimi: günlük hak hesap başına
  olduğundan çok sayıda ücretsiz hesap açmak en kolay aşma yoludur. Gerekirse hak, kurulum kimliği
  başına da sayılabilir; kimlik silinip yenilenebildiği için bu da kesin değildir.
- Bir hesabın aynı gün kullandığı kurulum kimliği sayısı hesap paylaşımını gösterir; şu an saklanmaz.
- Günlüklere oturum belirteci, izin ve anahtar yazılmamalı.
