import sys

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
VOCAB_SIZE = 16000
OUT = "model/weights/tokenizer.json"

files = sys.argv[1:]
if not files:
    sys.exit("Usage: python model/tokenizer.py file1.txt file2.txt ...")

tok = Tokenizer(BPE(unk_token="[UNK]"))

tok.normalizer = normalizers.Sequence([
    normalizers.NFKC(),
    normalizers.Replace("İ", "i"),
    normalizers.Lowercase(),
])
tok.pre_tokenizer = pre_tokenizers.Sequence([
    Metaspace(),
    pre_tokenizers.Punctuation(),
])
tok.decoder = decoders.Metaspace()

tok.train(files, BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL))

assert [tok.token_to_id(t) for t in SPECIAL] == [0, 1, 2, 3, 4]

tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
)

import os
os.makedirs(os.path.dirname(OUT), exist_ok=True)
tok.save(OUT)
print("Saved:", OUT)
