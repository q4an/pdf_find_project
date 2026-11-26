from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from datasets import load_dataset

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    
)

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
trainer = BpeTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])
tokenizer.pre_tokenizer = Whitespace()
print(type(dataset))
with open("corpus.txt", "w", encoding="utf-8") as f:
    for row in dataset["train"]:
        f.write(row["text"] + "\n")
files = ["corpus.txt" for split in ["test", "train", "valid"]]
tokenizer.train(files, trainer)