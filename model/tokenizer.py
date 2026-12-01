"""Tokenizer eğitimi: metni sayılara çeviren sözlüğü (BPE) kurar.

Çalıştır:
    python model/tokenizer.py model/data_cache/wiki_tr.txt model/data_cache/wiki_en.txt
Sonuç: model/weights/tokenizer.json
"""
import sys

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

# Özel parçalar. Sıra sabit: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4. Sonradan değiştirme!
OZEL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
SOZLUK_BOYUTU = 16000
CIKTI = "model/weights/tokenizer.json"

dosyalar = sys.argv[1:]
if not dosyalar:
    sys.exit("Kullanım: python model/tokenizer.py dosya1.txt dosya2.txt ...")

tok = Tokenizer(BPE(unk_token="[UNK]"))

# Metni önce temizle: İ -> i, sonra hepsini küçük harf yap.
# (Büyük I'yı ı yapmıyoruz, yoksa İngilizce "In" kelimesi "ın" olur.)
tok.normalizer = normalizers.Sequence([
    normalizers.NFKC(),
    normalizers.Replace("İ", "i"),
    normalizers.Lowercase(),
])
# Boşlukları "▁" ile işaretle (geri çevirince boşluklar yerine gelir) ve noktalamayı kelimeden ayır.
tok.pre_tokenizer = pre_tokenizers.Sequence([Metaspace(), pre_tokenizers.Punctuation()])
tok.decoder = decoders.Metaspace()

# Eğit: en sık yan yana gelen parçaları birleştirerek 16 000 parçalık sözlük kur.
tok.train(dosyalar, BpeTrainer(vocab_size=SOZLUK_BOYUTU, special_tokens=OZEL))

# Özel parçaların numaraları beklediğimiz gibi mi?
assert [tok.token_to_id(t) for t in OZEL] == [0, 1, 2, 3, 4]

# Her metnin başına [CLS], sonuna [SEP] ekle.
tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
)

import os
os.makedirs(os.path.dirname(CIKTI), exist_ok=True)
tok.save(CIKTI)
print("Kaydedildi:", CIKTI)
