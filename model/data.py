"""Data prep: downloads a Wikipedia slice and turns the text into a token file.
Download: python model/data.py tr   (or en)  -> model/data_set/wiki_<lang>.txt
Token file: tokenize_files(...) writes it, TokenStream reads it. Masking and pair data are here too.
Source: wikimedia/wikipedia (CC BY-SA). data_set/ is not in git.
"""
# Standard library tools.
import itertools  # helper to take a few lines at a time from a file
import json  # read and write JSON (one record per line)
import sys  # command line arguments and exit
from pathlib import Path  # easy file and folder paths

# So that "python model/data.py" also works, add the root folder to the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # fast arrays of numbers

from model.config import CLS, MASK, SEP  # special token ids: start, mask, end

# Which Wikipedia file to download for each language.
FILES = {
    "tr": "20231101.tr/train-00000-of-00002.parquet",
    "en": "20231101.en/train-00000-of-00041.parquet",
}
# Size limit for the download, in MB.
MB = 150   # write at most this much text


def _line_stream(path, tok, batch=1000):
    # Read the file line by line, encode in batches, add SEP at the end of each line.
    # Why batches: reading 1000 lines at once is faster than one line at a time.
    with open(path, encoding="utf-8") as f:
        while True:
            # Take up to 1000 lines from the file.
            raw = list(itertools.islice(f, batch))
            if not raw:  # no lines left: the file is done
                break
            # Remove spaces and newlines at both ends of each line.
            lines = [s.strip() for s in raw]
            # Drop lines that are empty after cleaning.
            lines = [s for s in lines if s]
            if not lines:  # the whole batch was empty: try the next batch
                continue
            # Turn each line into a list of token ids (numbers).
            for enc in tok.encode_batch(lines, add_special_tokens=False):
                # Add the SEP id at the end of the line and give it back.
                # "yield" gives one line at a time, so the whole file is never in memory.
                yield enc.ids + [SEP]


def tokenize_files(txt_files, out_bin, tokenizer_path="model/weights/tokenizer.json", ratios=None, max_tokens=None):
    # Mix the files by their ratios and write them as uint16. Returns the token count.
    # Stops when max_tokens is reached; the last line may go a bit over.
    from tokenizers import Tokenizer  # load the tokenizer library only when this runs
    tok = Tokenizer.from_file(tokenizer_path)  # load the tokenizer file
    if ratios is None:  # no ratios given: every file gets the same share
        ratios = [1.0] * len(txt_files)
    if len(ratios) != len(txt_files):  # each file needs exactly one ratio
        raise ValueError("ratios and file list must have the same length")

    # One line reader per source file. Nothing is read yet; it reads when asked.
    streams = [_line_stream(path, tok) for path in txt_files]
    counts = [0] * len(streams)     # tokens written from each source
    live = list(range(len(streams)))  # sources that still have lines left
    total = 0  # all tokens written so far

    # Open the output file in binary mode (raw bytes, no text conversion).
    with open(out_bin, "wb") as out:
        # Keep going until every source is empty.
        while live:
            # Pick the source that is furthest behind its target ratio.
            i = min(live, key=lambda k: counts[k] / ratios[k])
            # Get the next line of token ids from that source. None means it is empty.
            ids = next(streams[i], None)
            if ids is None:
                live.remove(i)  # this source is done, stop using it
                continue
            # Write the ids as uint16: 2 bytes per token.
            # Why: small and fast to read later. It works because every id is below 65536.
            out.write(np.array(ids, dtype=np.uint16).tobytes())
            counts[i] += len(ids)  # remember how many tokens came from this source
            total += len(ids)
            # Stop early if we reached the limit.
            if max_tokens is not None and total >= max_tokens:
                break
    return total


class TokenStream:
    # Reads the token file (made by tokenize_files) for training.
    def __init__(self, bin_path, seed=0):
        # memmap: read from disk only when needed, not all into RAM.
        # Why: the token file can be very big.
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n = len(self.data)  # total number of tokens in the file
        self.seed = seed  # base random seed

    def batch(self, step, micro, batch_size, length):
        # The same step and micro-batch always give the same examples.
        import torch  # load torch only when a batch is needed
        # Random generator with a seed made from step and micro. Same inputs give the same numbers.
        rs = np.random.RandomState(self.seed + step * 1000 + micro)
        L = length - 2                        # tokens between [CLS] and [SEP]
        # Random start positions in the file. The upper limit makes sure a full window fits.
        starts = rs.randint(0, self.n - L + 1, size=batch_size)
        # Empty table to fill. int64 is the number type torch expects.
        x = np.empty((batch_size, length), dtype=np.int64)
        x[:, 0] = CLS  # first token of each row is [CLS]
        x[:, -1] = SEP  # last token of each row is [SEP]
        # Copy a piece of L tokens from the file into the middle of each row.
        for i, b in enumerate(starts):
            x[i, 1:-1] = self.data[b:b + L]
        # Turn the numpy table into a torch tensor, the form the model uses.
        return torch.from_numpy(x)


def mlm_mask(ids, vocab, ratio=0.15):
    # Special ids (<=4) are never picked. Of the picked ones: 80% MASK, 10% random, 10% unchanged.
    # This is masked language modeling: hide some words, and the model must guess them.
    import torch  # load torch only when this runs
    # True for real words. Special tokens (ids 0 to MASK) must not be touched.
    ok = ids > MASK
    # Pick about 15% of the real words at random. These are the positions to predict.
    sel = (torch.rand(ids.shape) < ratio) & ok
    # One more random number per token. It decides what to do with each picked token.
    r = torch.rand(ids.shape)
    # Copy the ids, so the original stays unchanged. "inp" is what the model sees.
    inp = ids.clone()
    # 80% of picked tokens: replace with [MASK]. The model has to guess the word.
    inp[sel & (r < 0.8)] = MASK
    # 10% of picked tokens: replace with a random word. The model cannot fully trust what it sees.
    rand_mask = sel & (r >= 0.8) & (r < 0.9)
    # Random ids from the real words (skip the special ids 0 to MASK).
    inp[rand_mask] = torch.randint(MASK + 1, vocab, (int(rand_mask.sum()),))
    # The other 10% of picked tokens stay as they are. They still count as picked, so the model is asked about them too.
    # The correct answers for all picked positions.
    target = ids[sel]
    return inp, sel, target


class PairData:
    # jsonl line: {"a": str, "b": str, "group": str}. All of it is read into memory.
    def __init__(self, jsonl_paths, tokenizer_path="model/weights/tokenizer.json", max_len=512, seed=0):
        from tokenizers import Tokenizer  # load the tokenizer library only when needed
        self.tok = Tokenizer.from_file(tokenizer_path)  # tokenizer, used later in _encode
        self.max_len = max_len  # longest allowed sequence, in tokens
        self.seed = seed  # base random seed
        self.records = []  # all training pairs, kept in memory
        for path in jsonl_paths:  # read each pair file
            with open(path, encoding="utf-8") as f:
                # Same line numbers as check.py _pairs (per file, from 0).
                for line_no, line in enumerate(f):  # line_no starts at 0 in each file
                    # Every 20th pair is held out for check.py (not used in training).
                    # Why: check.py uses those lines as a test, so training must not see them.
                    if line_no % 20 == 0:
                        continue
                    # Skip empty lines. Otherwise, turn the JSON text into a dict and keep it.
                    if line.strip():
                        self.records.append(json.loads(line))

    def __len__(self):
        # Number of training pairs. Lets len(data) work.
        return len(self.records)

    def _encode(self, texts):
        # [CLS] ... [SEP], cut to max_len, pad with [PAD]=0 up to the longest in the batch.
        import torch  # load torch only when this runs
        # Turn all texts into token ids. No special tokens yet, we add our own below.
        encs = self.tok.encode_batch(texts, add_special_tokens=False)
        # Add [CLS] at the start and [SEP] at the end. Cut long text so it fits max_len.
        # The "- 2" leaves room for the two special tokens.
        seqs = [[CLS] + k.ids[: self.max_len - 2] + [SEP] for k in encs]
        # Length of the longest sequence in this batch.
        n = max(len(d) for d in seqs)
        # Table full of 0 ([PAD]). Shorter rows keep the zeros at the end.
        ids = np.zeros((len(seqs), n), dtype=np.int64)
        # Copy each sequence into its row.
        for i, d in enumerate(seqs):
            ids[i, : len(d)] = d
        # Turn the table into a torch tensor.
        ids = torch.from_numpy(ids)
        # Second result: True for real tokens, False for padding. The model uses it to ignore padding.
        return ids, ids != 0

    def batch(self, step, batch_size):
        # Deterministic shuffle. The same group never appears twice in one batch.
        # Random generator with a seed based on the step. Same step gives the same batch.
        rs = np.random.RandomState(self.seed + step)
        picked, groups = [], set()  # picked: chosen pairs. groups: group names already in this batch.
        # Go through the records in a random order.
        for i in rs.permutation(len(self.records)):
            rec = self.records[i]
            # Skip this pair if its group is already in the batch.
            # Why: other pairs in the batch count as wrong answers. Two pairs from the same group are related, so that would be unfair.
            if rec["group"] in groups:
                continue
            # Mark the group as used and keep this pair.
            groups.add(rec["group"])
            picked.append(rec)
            if len(picked) == batch_size:  # the batch is full
                break
        # Not enough different groups to fill the batch: stop with an error.
        if len(picked) < batch_size:
            raise ValueError("Not enough different groups to fill a batch")
        # Encode the "a" texts and the "b" texts of the chosen pairs.
        ids_a, real_a = self._encode([k["a"] for k in picked])
        ids_b, real_b = self._encode([k["b"] for k in picked])
        # Return the a ids, a mask, b ids and b mask.
        return ids_a, real_a, ids_b, real_b


if __name__ == "__main__":
    # Download a Wikipedia slice (behavior unchanged).
    # These tools are loaded only when the file is run as a script.
    from huggingface_hub import hf_hub_download  # downloads files from Hugging Face
    import pyarrow.parquet as pq  # reads parquet files (a table format)
    import re  # regular expressions, for cleaning spaces

    # First command line argument, for example tr, en or tokenize. Empty if none was given.
    lang = sys.argv[1] if len(sys.argv) > 1 else ""
    # Folder where the data files are saved.
    folder = Path(__file__).parent / "data_set"

    # "tokenize" mode: no download, only mix the two text files into one token file.
    if lang == "tokenize":
        # Mixed token file from wiki_tr and wiki_en (tr 40%, en 60%).
        bin_path = folder / "tokens.bin"
        # Ratio 0.4 means 40% Turkish tokens and 60% English tokens.
        n = tokenize_files([str(folder / "wiki_tr.txt"), str(folder / "wiki_en.txt")], str(bin_path), ratios=[0.4, 0.6])
        print(f"{bin_path}: {n} tokens")
        sys.exit(0)  # done, stop here

    # Unknown argument: show how to use the script and stop.
    if lang not in FILES:
        sys.exit("Usage: python model/data.py tr | en | tokenize")

    # Download the parquet file from Hugging Face. It is cached, so the next run is faster.
    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")
    # Create the data_set folder if it does not exist yet. No error if it exists.
    folder.mkdir(exist_ok=True)
    # Output text file name, for example wiki_tr.txt.
    out_path = folder / f"wiki_{lang}.txt"

    # Counters: how many bytes and how many articles were written.
    written = 0   # bytes
    articles = 0
    with open(out_path, "w", encoding="utf-8") as f:
        # Read the parquet file in chunks of 500 articles, to save memory. Only the "text" column is read.
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["text"]):
            # Turn the column into a normal Python list of strings.
            for article in batch.column("text").to_pylist():
                # Split into lines, squeeze extra spaces, drop very short lines.
                lines = [re.sub(r"\s+", " ", s).strip() for s in article.split("\n")]
                # Keep only lines of 40+ characters. Shorter lines are usually headings or junk.
                lines = [s for s in lines if len(s) >= 40]
                if sum(len(s) for s in lines) < 300:   # skip very short articles
                    continue
                # Write each good line on its own row.
                for s in lines:
                    f.write(s + "\n")
                    # Count bytes. Turkish letters take 2 bytes in UTF-8. The +1 is for the newline.
                    written += len(s.encode("utf-8")) + 1
                articles += 1  # one more article kept
            # Stop after about 150 MB of text.
            if written >= MB * 1_000_000:
                break

    # Show how many articles and how many MB were written.
    print(f"{out_path}: {articles} articles, {written / 1e6:.0f} MB")
