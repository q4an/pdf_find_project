import itertools  # tools for reading a file in chunks
import json  # reads and writes JSON lines
import sys  # used to change the import search path
from pathlib import Path  # easy file path handling

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # add project root so "model.config" can be imported

import numpy as np  # fast number arrays

from model.config import CLS, MASK, SEP  # special token ids: start, mask, separator

FILES = {  # Wikipedia dump files on Hugging Face, one per language
    "tr": "20231101.tr/train-00000-of-00002.parquet",  # Turkish
    "en": "20231101.en/train-00000-of-00041.parquet",  # English
}
MB = 150  # stop the Wikipedia download after about 150 MB of text (download cap only)


def _line_stream(path, tok, batch=1000):  # read a text file and yield token ids line by line
    with open(path, encoding="utf-8") as f:  # open the text file in UTF-8
        while True:  # keep reading until the file is done
            raw = list(itertools.islice(f, batch))  # read up to 1000 lines at a time
            if not raw:  # nothing left to read
                break  # stop the loop
            lines = [s.strip() for s in raw]  # remove spaces and newlines at both ends
            lines = [s for s in lines if s]  # drop empty lines
            if not lines:  # whole chunk was empty
                continue  # go read the next chunk
            for enc in tok.encode_batch(lines, add_special_tokens=False):  # turn each line into tokens
                yield enc.ids + [SEP]  # give back the token ids, with a SEP token at the end of each line


def tokenize_files(txt_files, out_bin, tokenizer_path="model/weights/tokenizer.json", ratios=None, max_tokens=None):  # write all token ids to one binary file
    from tokenizers import Tokenizer  # import here so the file loads without the library
    tok = Tokenizer.from_file(tokenizer_path)  # load the trained tokenizer
    if ratios is None:  # no ratios given
        ratios = [1.0] * len(txt_files)  # every file gets the same share
    if len(ratios) != len(txt_files):  # each file needs exactly one ratio
        raise ValueError("ratios and file list must have the same length")  # stop with a clear error

    streams = [_line_stream(path, tok) for path in txt_files]  # one token generator per text file
    counts = [0] * len(streams)  # how many tokens have been written from each file
    live = list(range(len(streams)))  # indexes of files that still have tokens left
    total = 0  # total tokens written so far

    with open(out_bin, "wb") as out:  # open the output file in binary mode
        while live:  # repeat while any file still has data
            i = min(live, key=lambda k: counts[k] / ratios[k])  # pick the file that is furthest behind its ratio
            ids = next(streams[i], None)  # get the next line of tokens from that file
            if ids is None:  # that file is finished
                live.remove(i)  # stop using it
                continue  # pick again from the rest
            out.write(np.array(ids, dtype=np.uint16).tobytes())  # save ids as 16-bit numbers (vocab fits in 0..65535)
            counts[i] += len(ids)  # update this file's token count
            total += len(ids)  # update the total count
            if max_tokens is not None and total >= max_tokens:  # hit the limit if one was set
                break  # stop early
    return total  # number of tokens written


class TokenStream:  # gives random training windows from the big token file
    def __init__(self, bin_path, seed=0):  # set up the stream
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")  # map the file on disk, read-only (does not load all into RAM)
        self.n = len(self.data)  # total number of tokens in the file
        self.seed = seed  # base random seed so runs are repeatable

    def batch(self, step, micro, batch_size, length):  # make one batch of random windows
        import torch  # import here so the file loads without torch
        rs = np.random.RandomState(self.seed + step * 1000 + micro)  # random generator that depends on step and micro step
        L = length - 2  # room for the CLS and SEP tokens at the ends
        starts = rs.randint(0, self.n - L + 1, size=batch_size)  # random start position for each row
        x = np.empty((batch_size, length), dtype=np.int64)  # empty array to fill, one row per sample
        x[:, 0] = CLS  # first token of every row is CLS
        x[:, -1] = SEP  # last token of every row is SEP
        for i, b in enumerate(starts):  # fill each row
            x[i, 1:-1] = self.data[b:b + L]  # copy a window of L tokens from the file into the middle
        return torch.from_numpy(x)  # convert to a torch tensor


def mlm_mask(ids, vocab, ratio=0.15):  # hide some tokens for masked language model training
    import torch  # import here so the file loads without torch
    ok = ids > MASK  # only normal tokens can be hidden (special tokens are skipped)
    sel = (torch.rand(ids.shape) < ratio) & ok  # pick about 15 percent of the normal tokens
    r = torch.rand(ids.shape)  # random number per token to decide what to do with it
    inp = ids.clone()  # copy the input so the original stays unchanged
    inp[sel & (r < 0.8)] = MASK  # 80 percent of picked tokens become the MASK token
    rand_mask = sel & (r >= 0.8) & (r < 0.9)  # next 10 percent of picked tokens
    inp[rand_mask] = torch.randint(MASK + 1, vocab, (int(rand_mask.sum()),))  # those get a random normal token
    # the last 10 percent of picked tokens stay as they are
    target = ids[sel]  # the correct answers for the picked positions
    return inp, sel, target  # modified input, which positions were picked, and their true tokens


class PairData:  # holds sentence pairs for training
    def __init__(self, jsonl_paths, tokenizer_path="model/weights/tokenizer.json", max_len=512, seed=0):  # load the pairs
        from tokenizers import Tokenizer  # import here so the file loads without the library
        self.tok = Tokenizer.from_file(tokenizer_path)  # load the tokenizer
        self.max_len = max_len  # longest allowed sequence, in tokens
        self.seed = seed  # random seed for picking batches
        self.records = []  # all loaded pairs go here
        for path in jsonl_paths:  # go through each pair file
            with open(path, encoding="utf-8") as f:  # open it as text
                for line_no, line in enumerate(f):  # go through its lines, counting from 0
                    if line_no % 20 == 0:  # every 20th line (lines 0, 20, 40, ...)
                        continue  # is skipped, so it is kept out of training (held out)
                    if line.strip():  # skip empty lines
                        self.records.append(json.loads(line))  # turn the JSON line into a dict and save it

    def __len__(self):  # number of pairs
        return len(self.records)  # return the count

    def _encode(self, texts):  # turn a list of texts into a padded array of token ids
        import torch  # import here so the file loads without torch
        encs = self.tok.encode_batch(texts, add_special_tokens=False)  # tokenize all texts at once
        seqs = [[CLS] + k.ids[: self.max_len - 2] + [SEP] for k in encs]  # add CLS and SEP, cut long texts to fit max_len
        n = max(len(d) for d in seqs)  # length of the longest sequence in this group
        ids = np.zeros((len(seqs), n), dtype=np.int64)  # array filled with 0 (padding)
        for i, d in enumerate(seqs):  # fill each row
            ids[i, : len(d)] = d  # short rows stay padded with 0 at the end
        ids = torch.from_numpy(ids)  # convert to a torch tensor
        return ids, ids != 0  # return the ids and a mask that is True for real tokens

    def batch(self, step, batch_size):  # pick one batch of pairs
        rs = np.random.RandomState(self.seed + step)  # random generator for this step
        picked, groups = [], set()  # chosen pairs, and the groups already used in this batch
        for i in rs.permutation(len(self.records)):  # go through all pairs in random order
            rec = self.records[i]  # the pair at this position
            if rec["group"] in groups:  # this group is already in the batch
                continue  # skip it, so one batch never has two pairs from the same group
            groups.add(rec["group"])  # mark this group as used
            picked.append(rec)  # add the pair to the batch
            if len(picked) == batch_size:  # batch is full
                break  # stop looking
        if len(picked) < batch_size:  # not enough different groups were found
            raise ValueError("Not enough different groups to fill a batch")  # stop with a clear error
        ids_a, real_a = self._encode([k["a"] for k in picked])  # encode the first text of every pair
        ids_b, real_b = self._encode([k["b"] for k in picked])  # encode the second text of every pair
        return ids_a, real_a, ids_b, real_b  # return both sides with their masks


if __name__ == "__main__":  # this block runs only when the file is started directly
    from huggingface_hub import hf_hub_download  # tool to download files from Hugging Face
    import pyarrow.parquet as pq  # tool to read parquet files
    import re  # regular expressions, for cleaning spaces

    lang = sys.argv[1] if len(sys.argv) > 1 else ""  # first command line argument, or empty text if none
    folder = Path(__file__).parent / "data_set"  # folder where the data files are saved

    if lang == "tokenize":  # command is "tokenize"
        bin_path = folder / "tokens.bin"  # where the token file will go
        n = tokenize_files([str(folder / "wiki_tr.txt"), str(folder / "wiki_en.txt")], str(bin_path), ratios=[0.4, 0.6])  # Turkish 40 percent, English 60 percent
        print(f"{bin_path}: {n} tokens")  # show the result
        sys.exit(0)  # done

    if lang not in FILES:  # unknown or missing language
        sys.exit("Usage: python model/data.py tr | en | tokenize")  # show how to use it and stop

    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")  # download the Wikipedia file (cached after the first time)
    folder.mkdir(exist_ok=True)  # create the data folder if it does not exist
    out_path = folder / f"wiki_{lang}.txt"  # output text file for this language

    written = 0  # bytes written so far
    articles = 0  # articles kept so far
    with open(out_path, "w", encoding="utf-8") as f:  # open the output text file
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["text"]):  # read 500 articles at a time, text column only
            for article in batch.column("text").to_pylist():  # go through each article
                lines = [re.sub(r"\s+", " ", s).strip() for s in article.split("\n")]  # split into lines and squeeze extra spaces
                lines = [s for s in lines if len(s) >= 40]  # keep only lines with at least 40 characters
                if sum(len(s) for s in lines) < 300:  # article is too short after cleaning
                    continue  # skip it
                for s in lines:  # write each kept line
                    f.write(s + "\n")  # one line per row in the output file
                    written += len(s.encode("utf-8")) + 1  # count bytes, including the newline
                articles += 1  # one more article kept
            if written >= MB * 1_000_000:  # reached the size cap
                break  # stop reading more articles

    print(f"{out_path}: {articles} articles, {written / 1e6:.0f} MB")  # show how much was saved
