"""Vikipedi'den küçük bir metin dilimi indirir (tokenizer eğitmek için).

Çalıştır:
    python model/data.py tr      # Türkçe
    python model/data.py en      # İngilizce
Sonuç: model/data_cache/wiki_tr.txt (her satır bir paragraf). Bu klasör git'e girmez.
Kaynak: wikimedia/wikipedia (lisans CC BY-SA).
"""
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DOSYALAR = {
    "tr": "20231101.tr/train-00000-of-00002.parquet",
    "en": "20231101.en/train-00000-of-00041.parquet",
}
MB = 150   # en fazla bu kadar metin yaz

dil = sys.argv[1] if len(sys.argv) > 1 else ""
if dil not in DOSYALAR:
    sys.exit("Kullanım: python model/data.py tr   (ya da en)")

indirilen = hf_hub_download("wikimedia/wikipedia", DOSYALAR[dil], repo_type="dataset")
klasor = Path(__file__).parent / "data_cache"
klasor.mkdir(exist_ok=True)
cikti = klasor / f"wiki_{dil}.txt"

yazilan = 0   # bayt
maddeler = 0
with open(cikti, "w", encoding="utf-8") as f:
    for parti in pq.ParquetFile(indirilen).iter_batches(batch_size=500, columns=["text"]):
        for madde in parti.column("text").to_pylist():
            # Satırlara böl, fazla boşlukları sil, çok kısa satırları at.
            satirlar = [re.sub(r"\s+", " ", s).strip() for s in madde.split("\n")]
            satirlar = [s for s in satirlar if len(s) >= 40]
            if sum(len(s) for s in satirlar) < 300:   # çok kısa maddeyi atla
                continue
            for s in satirlar:
                f.write(s + "\n")
                yazilan += len(s.encode("utf-8")) + 1
            maddeler += 1
        if yazilan >= MB * 1_000_000:
            break

print(f"{cikti}: {maddeler} madde, {yazilan / 1e6:.0f} MB")
