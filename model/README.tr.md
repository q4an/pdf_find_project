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
  train_utils.py   checkpoint, devam etme, günlük, sıcaklık bekleme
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
