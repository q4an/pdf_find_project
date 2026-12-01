# pdf_find_project

[English](README.md) | Türkçe

Kendi PDF kütüphaneni **anlama göre** ve **anahtar kelimeyle** ararsın, tamamen çevrimdışı. Embedding
modeli bu depoda sıfırdan eğitilir (~46M parametreli transformer encoder, saf PyTorch).

> **Durum:** arama aracı ve eğitim kodu hazır, ama **eğitilmiş ağırlık depoda yok**. `index.py`
> `model/weights/own-v1.pt` dosyasını ister, yani önce modeli eğitmen gerekir (tek GPU'da günler sürer,
> bkz. [model/README.tr.md](model/README.tr.md)). Hemen çalışan bir arama istersen kardeş proje
> **[pdf_find_local](https://github.com/q4an/pdf_find_local)**'ı kullan, o hazır bir embedding modeli kullanır.

## Nasıl çalışır

```
PDF'ler ──► index.py ──► SQLite (metin + vektör + FTS5) ◄── search.py ◄── sorgun
              │                                                │
              └──────────── embedder.py (own-v1 modeli) ◄──────┘
```

- `index.py` her PDF'yi sayfa sayfa okur, örtüşen parçalara böler (180 kelime, içindekiler tablosundan
  bölüm adıyla etiketli), her parçayı 512 sayılık vektöre çevirir ve hepsini SQLite'a yazar.
- `search.py` iki arama yapıp reciprocal rank fusion (RRF) ile birleştirir: anahtar kelime (SQLite FTS5,
  BM25) ve anlam (vektör benzerliği). İçindekiler ve kaynakça parçaları aşağı itilir, aynı kitabın kopyaları
  tek gösterilir.
- Model zayıf olsa bile anahtar kelime listesi sonuçları kullanışlı tutar.

## Kurulum

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # önce makinene uygun torch'u kur
cp settings.example.json settings.json         # PDF klasörlerini "resources" altına yaz
```

Ya da klasörleri komutla ekle:

```
python resource.py add ~/Documents/books --prefix books/ --type book
python resource.py list
```

Türler: `book`, `paper`, `notebook` (el yazısı notlar, OCR yapılmaz).

## Kullanım

```
python index.py                       # kayıtlı tüm klasörleri indeksle (artımlı)
python search.py "ısı denklemi"       # hibrit arama, ilk 8
python search.py "sorgu" -k 15        # daha fazla sonuç
python search.py "sorgu" --book rudin # yolunda "rudin" geçen dosyalar
python search.py "sorgu" --type paper # tek kaynak türü
python search.py "sorgu" --keyword    # yalnız anahtar kelime  (--semantic: yalnız anlam)
python search.py "sorgu" --image      # sonuç sayfalarını PNG kaydet
python ocr.py                         # taranmış PDF'ler için OCR (easyocr gerekir)
python update.py                      # OCR + indeksleme tek komutta
```

## Kendi modelini eğit

Her şey [`model/`](model/) içinde: BPE tokenizer, Vikipedi (Türkçe + İngilizce) üzerinde MLM ön eğitimi,
eşleşen çiftlerle karşıt öğrenme ve sağlık kontrolleri. Adım adım komutlar
[model/README.tr.md](model/README.tr.md) içinde. Boyutlar: BASE ≈ 46M parametre (12 katman, 512 boyut),
PILOT ≈ 10M (hızlı uçtan uca deneme için). Tasarım hedefi: tek 4 GB GPU (henüz ölçülmedi).

## Dosyalar

| Dosya | İşi |
|---|---|
| `index.py` | PDF'leri okur, parçalar, vektörler, veritabanına yazar |
| `search.py` | hibrit arama (BM25 + vektör + RRF) |
| `embedder.py` | eğitilmiş modeli yükler; arama ile `model/` arasındaki tek bağ |
| `common.py` | ayarlar, yollar, veritabanı bağlantısı |
| `textutil.py` | parçalama, bölüm başlıkları, gürültü tespiti |
| `resource.py` | PDF klasörü ekle/listele/sil |
| `ocr.py`, `update.py` | taranmış sayfalar için OCR, tek seferde güncelleme |
| `download_literature.py` | markdown kaynak listesindeki PDF'leri indirir |
| `model/` | tokenizer, ağ, eğitim ve kontroller |

## Gizlilik ve veri

PDF'lerin, çıkarılan metin, indeks (`veri/`, `metin/`, `transkript/`) ve `settings.json` makinende kalır
ve git'e girmez. Eğitilmiş ağırlıklar ve Vikipedi eğitim verisi de depoda yok (Vikipedi metni CC BY-SA,
ağırlıkları paylaşmadan önce koşullarına bak).

## Lisans

MIT, bkz. [LICENSE](LICENSE).
