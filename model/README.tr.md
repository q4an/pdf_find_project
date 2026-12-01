# model/: kendi arama modelimiz

Türkçe | [English](README.md)

Sıfırdan PyTorch ile yazılmış küçük bir transformer encoder (~46M parametre, 12 katman, 512 boyut).
Metni 512 sayılık vektöre çevirir. `embedder.py` bu modeli kullanır, `index.py` ve `search.py` de
embedder üzerinden çalışır. Ayrıntılı plan: [docs/PLAN.md](../docs/PLAN.md).

## Eğitim aşamaları

1. Aşama 1 (`pretrain.py`): maskeli kelime tahmini (MLM), ham Türkçe ve İngilizce metin.
2. Aşama 2 (`finetune.py`): eşleşen çiftlerle karşıt öğrenme (InfoNCE).

## Klasör yapısı

```
model/
  README.md        İngilizce hali
  README.tr.md     bu dosya
  config.py        model boyutları (base, pilot)
  tokenizer.py     BPE tokenizer eğitimi
  network.py       encoder: embedding, dikkat, katmanlar, pooling
  data.py          veri indirme ve token dosyası hazırlama
  pretrain.py      aşama 1 (MLM)
  make_pairs.py    aşama 2 çift verisi (Vikipedi ve kendi PDF'lerin)
  finetune.py      aşama 2 (InfoNCE)
  train_utils.py   checkpoint, devam etme, günlük
  check.py         sağlık kontrolleri
  data_set/        ham metin, token dosyası, çiftler (git'e girmez)
  weights/         tokenizer.json, pretrained.pt, own-v1.pt (git'e girmez)
```

## Sırayla komutlar

Komutlar proje kökünden çalıştırılır.

```
pdf_find_venv/bin/python model/data.py tr
pdf_find_venv/bin/python model/data.py en
pdf_find_venv/bin/python model/tokenizer.py model/data_set/wiki_tr.txt model/data_set/wiki_en.txt
pdf_find_venv/bin/python model/data.py tokenize
pdf_find_venv/bin/python -m model.check params
pdf_find_venv/bin/python -m model.check tokenizer
pdf_find_venv/bin/python -m model.check overfit
pdf_find_venv/bin/python -m model.check speed
systemd-inhibit --what=idle:sleep:handle-lid-switch pdf_find_venv/bin/python -m model.pretrain --config base --data model/data_set/tokens.bin --tokens 400000000 --resume
pdf_find_venv/bin/python model/make_pairs.py wikipedia --lang tr --limit 100000
pdf_find_venv/bin/python model/make_pairs.py pdf
pdf_find_venv/bin/python -m model.finetune --config base --pretrained model/weights/pretrained.pt --pairs model/data_set/pairs_wiki_tr.jsonl model/data_set/pairs_pdf.jsonl --resume
pdf_find_venv/bin/python -m model.check pairs
pdf_find_venv/bin/python index.py
pdf_find_venv/bin/python search.py "arama sorgusu"
```

Notlar:
- `check overfit` ve `check speed` GPU ister. `check tokenizer` ve `check params` CPU'da da çalışır.
- Eğitim sırasında kayıt noktaları `model/weights/` altına yazılır. `--resume` kaldığı yerden devam eder.
- `make_pairs.py pdf` çıktısı (`pairs_pdf.jsonl`) kendi PDF'lerinden çıkar. Depoya girmez.
- `check pairs` sağlık kontrolüdür, kıyas seti değildir. Ayrılmış çiftler satır no % 20 == 0 kuralıyla seçilir.

## Lisanslar ve paylaşım

- Eğitim verisi Vikipedi dökümlerinden gelir. Vikipedi içeriği CC BY-SA 4.0 altındadır.
- Eğitilmiş ağırlıklar (`weights/`) Vikipedi verisinden türetildiği için CC BY-SA koşuluna tabi sayılabilir.
- Veri (`data_set/`) ve ağırlıklar depoya konmaz. Paylaşmadan önce CC BY-SA koşulları kontrol edilir.
- Kendi PDF'lerin çift verisine girer. O veri paylaşılmaz.

## Dosya notları

- `check.py`: sağlık kontrolleri. Kökten `python -m model.check params | tokenizer | overfit | speed | pairs | all`. `overfit` ve `speed` GPU ve torch ister. `pairs` için `model/weights/own-v1.pt` gerekir.
- `config.py`: model boyutları ve özel token numaraları. `from model.config import get_config, PAD, UNK, CLS, SEP, MASK`. BASE yaklaşık 46M, PILOT yaklaşık 10M parametre (küçük denemeler için).
- `data.py`: Vikipedi dilimi indirir (`python model/data.py tr` ya da `en`, `model/data_set/wiki_<lang>.txt` yazar) ve metni token dosyasına çevirir (`tokenize_files` yazar, `TokenStream` okur). Maskeleme ve çift veri de burada. Kaynak: wikimedia/wikipedia (CC BY-SA).
- `finetune.py`: aşama 2, aşama 1 ağırlıklarından karşıt öğrenme (InfoNCE). `python -m model.finetune --pairs model/data_set/pairs_wiki_tr.jsonl model/data_set/pairs_pdf.jsonl`. Çıktı: `model/weights/own-v1.pt`. Kayıtlar `model/weights/ckpt/` altına gider; `--resume` ile devam edilir.
- `make_pairs.py`: aşama 2 için eşleşen metin çiftleri üretir (JSONL: `{"a", "b", "group"}`). `python model/make_pairs.py wikipedia --lang tr --limit 100000` ve `python model/make_pairs.py pdf`. Çıktı: `model/data_set/pairs_wiki_<lang>.jsonl` ve `pairs_pdf.jsonl`. PDF çiftleri kendi kitaplarından çıkar, depoya konmaz.
- `network.py`: transformer encoder (saf PyTorch). `from model.network import Encoder, count_params`. Doğrudan çalıştırılmaz.
- `pretrain.py`: aşama 1, maskeli kelime tahmini (MLM). `python -m model.pretrain --config base --tokens 500000000`. Durursa aynı komutu `--resume` ile çalıştır. Çıktı: `model/weights/pretrained.pt`, günlük: `model/weights/pretrain.log`.
- `tokenizer.py`: BPE sözlüğünü eğitir. `python model/tokenizer.py model/data_set/wiki_tr.txt model/data_set/wiki_en.txt`. Çıktı: `model/weights/tokenizer.json`.
- `train_utils.py`: tohum, öğrenme oranı, checkpoint, günlük. `pretrain.py` ve `finetune.py` kullanır.
- `../embedder.py`: metni 512 sayılık, birim uzunlukta vektöre çevirir. `index.py` ve `search.py` yalnızca `NAME`, `embed_passages` ve `embed_query` kullanır. `model/weights/tokenizer.json` ve `model/weights/own-v1.pt` gerekir (önce eğitim). `embed_passages(texts)` `(n, 512)` float32, satırlar L2 normlu döndürür; `embed_query(text)` `(512,)` döndürür. `NAME` değişirse `index.py` tüm kitapları yeniden indeksler.
