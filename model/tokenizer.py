import sys

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

# Special tokens, in this exact order (their ids are 0 to 4).
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# How many tokens the final vocabulary should have.
VOCAB_SIZE = 16000
# Where the trained tokenizer file is saved.
OUT = "model/weights/tokenizer.json"

# Text files come from the command line (for example: python model/tokenizer.py a.txt b.txt).
files = sys.argv[1:]
# If no file was given, print how to use the script and stop.
if not files:
    sys.exit("Usage: python model/tokenizer.py file1.txt file2.txt ...")

# Empty BPE tokenizer. BPE learns common letter groups; [UNK] is used for unknown pieces.
tok = Tokenizer(BPE(unk_token="[UNK]"))

# Text cleanup steps, run in order before splitting.
tok.normalizer = normalizers.Sequence([
    # Unicode normalization: makes look-alike characters the same.
    normalizers.NFKC(),
    # Turkish fix: in Turkish, capital İ should become plain i. Lowercase alone would not do it.
    normalizers.Replace("İ", "i"),
    # Lowercase everything so "Ev" and "ev" are the same.
    normalizers.Lowercase(),
])
tok.pre_tokenizer = pre_tokenizers.Sequence([
    # Metaspace: marks word starts with a special space symbol, so word boundaries are kept.
    Metaspace(),
    # Splits punctuation into its own piece.
    pre_tokenizers.Punctuation(),
])
# Decoder: turns tokens back into normal text.
tok.decoder = decoders.Metaspace()

# Train the BPE merges on the given files. BPE repeatedly joins the most common pair of pieces.
tok.train(files, BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL))

# Check that the special tokens got ids 0 to 4. The rest of the code depends on this.
assert [tok.token_to_id(t) for t in SPECIAL] == [0, 1, 2, 3, 4]

# Post-processor: wrap each input as [CLS] text [SEP] automatically.
tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
)

# Needed to create the output folder below.
import os
# Make the output folder (model/weights) if it does not exist.
os.makedirs(os.path.dirname(OUT), exist_ok=True)
# Save the trained tokenizer to a JSON file.
tok.save(OUT)
print("Saved:", OUT)
