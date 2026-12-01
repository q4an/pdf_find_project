"""Tokenizer training: builds the BPE vocabulary that turns text into numbers.

Run:
    python model/tokenizer.py model/data_set/wiki_tr.txt model/data_set/wiki_en.txt
Output: model/weights/tokenizer.json
"""
# sys: lets us read the file names typed on the command line.
import sys

# Hugging Face "tokenizers" library: fast tools to build and train a tokenizer.
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
# BPE: the model that learns word pieces by merging common pairs.
from tokenizers.models import BPE
# Metaspace: marks spaces with a special symbol so they can be restored later.
from tokenizers.pre_tokenizers import Metaspace
# TemplateProcessing: adds [CLS] and [SEP] around each text.
from tokenizers.processors import TemplateProcessing
# BpeTrainer: does the training (learning the merges).
from tokenizers.trainers import BpeTrainer

# Special tokens. Fixed order: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4. Do not change later!
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# Target size of the final vocabulary (number of pieces). Same number as vocab in model/config.py.
VOCAB_SIZE = 16000
# Where the trained tokenizer file is saved.
OUT = "model/weights/tokenizer.json"

# Input files: everything after the script name on the command line.
files = sys.argv[1:]
# No input file given: print how to use it and stop.
if not files:
    sys.exit("Usage: python model/tokenizer.py file1.txt file2.txt ...")

# Create an empty BPE tokenizer. Any piece it does not know becomes [UNK].
tok = Tokenizer(BPE(unk_token="[UNK]"))

# Clean the text first: Turkish capital İ becomes i (Turkish data handling), then lowercase everything.
# We do not map capital I to dotless ı, otherwise English "In" would become "ın".
# Cleanup steps run in order on the text before training.
tok.normalizer = normalizers.Sequence([
    # NFKC: unify look-alike characters (for example full-width letters) into one standard form.
    normalizers.NFKC(),
    # Turkish: lowercase would turn İ into "i" plus a stray dot, which breaks words. So replace it first.
    normalizers.Replace("İ", "i"),
    # Lowercase all letters, so "Ev" and "ev" count as the same.
    normalizers.Lowercase(),
])
# Mark spaces with "▁" (decoding turns them back into spaces) and split punctuation from words.
# Pre-tokenizer: first cut the text into rough pieces. BPE then works inside each piece.
tok.pre_tokenizer = pre_tokenizers.Sequence([
    # Replace each space with "▁", so the space stays part of the next piece.
    Metaspace(),
    # Cut punctuation off as its own piece, so "merhaba!" becomes "merhaba" and "!".
    pre_tokenizers.Punctuation(),
])
# Decoder: when turning ids back into text, "▁" becomes a space again.
tok.decoder = decoders.Metaspace()

# Train: merge the most common adjacent pieces to build a 16000-piece vocabulary.
# BPE starts with single characters and repeatedly merges the most common neighbor pair. Special tokens come first.
tok.train(files, BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL))

# Are the special ids the numbers we expect?
# Stop with an error if not. Other code depends on these exact numbers.
assert [tok.token_to_id(t) for t in SPECIAL] == [0, 1, 2, 3, 4]

# Add [CLS] at the start and [SEP] at the end of each text.
# TemplateProcessing: wraps every encoded text as [CLS] text [SEP].
tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
)

# os: used here to create the output folder.
import os
# Create the output folder if it is missing.
os.makedirs(os.path.dirname(OUT), exist_ok=True)
# Write the trained tokenizer to a JSON file.
tok.save(OUT)
# Tell the user where it was saved.
print("Saved:", OUT)
