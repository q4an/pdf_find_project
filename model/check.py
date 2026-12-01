"""Health checks: params, tokenizer, overfit, speed and pair matching.

Run (from root):
    python -m model.check params | tokenizer | overfit | speed | pairs | all
overfit and speed need GPU/torch. pairs needs model/weights/own-v1.pt.
"""
# Standard library tools.
import argparse  # reads the command name from the command line
import glob  # finds files by a pattern, like pairs_*.jsonl
import json  # reads the pair files, one JSON per line
import os  # file paths
import time  # timer for the speed test

import numpy as np  # math on arrays
import torch  # the deep learning library
import torch.nn.functional as F  # loss functions, like cross_entropy
from tokenizers import Tokenizer  # the tokenizer library

from model.config import BASE, PILOT, get_config, PAD, UNK, CLS, SEP, MASK  # model settings and special token ids
from model.data import mlm_mask  # the masking function from data.py
from model.network import Encoder, count_params  # our model class and a parameter counter
from model.train_utils import file_hash, set_seed  # helpers: file fingerprint and fixed random seed

# Project root folder: this file is in model/, so go up two folders.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.path.join(ROOT, "model", "weights", "tokenizer.json")  # tokenizer file path
PAIR_DIR = os.path.join(ROOT, "model", "data_set")  # folder with the pair files

# Short sentences for the overfit and tokenizer tests.
# Mix of Turkish and English on purpose.
SENTENCES = [
    "Bugün hava çok güzel ve biz parka gittik.",
    "Kitaplar raftaydı, öğretmen onları sıraladı.",
    "The quick brown fox jumps over the lazy dog.",
    "Ankara Türkiye'nin başkentidir.",
    "Yapay zeka modelleri metinleri sayılara çevirir.",
    "Dünya güneşin etrafında döner.",
    "Şehir merkezinde yeni bir köprü açıldı.",
    "Water boils at one hundred degrees Celsius.",
    "Öğrenciler sınav için çok çalıştı.",
    "Bilgisayar, dosyaları hızlı bir şekilde tarar.",
    "Gece yarısı yağmur yağmaya başladı.",
    "The library opens at nine in the morning.",
    "Çocuklar bahçede topla oynuyordu.",
    "Müzik dinlemek insanı rahatlatır.",
    "Deniz kıyısındaki evler çok eskiydi.",
    "Our team released the new version yesterday.",
    "Üçüncü bölümde ığ üş öç harfleri geçer.",
    "Kütüphanedeki eski haritalar çok değerliydi.",
    "Doktor hastaya yeni bir ilaç önerdi.",
    "Rain is expected to continue over the weekend.",
]


def params():
    # Check both model sizes.
    for name in ["base", "pilot"]:
        # Build the model (no training) and count its weights.
        count = count_params(Encoder(get_config(name)))
        # Print the count in full and in millions.
        print(f"{name}: {count} params ({count / 1e6:.2f} M)")
    # Count the base model again, to check its size.
    base = count_params(Encoder(BASE))
    # Expected: about 46 million weights. Warn if it is far off.
    if not 40e6 <= base <= 52e6:
        print("WARNING: base should be about 46M.")


def tokenizer():
    tok = Tokenizer.from_file(TOKENIZER)  # load the tokenizer file
    print(f"vocab size: {tok.get_vocab_size()}")  # how many tokens it knows
    print(f"tokenizer hash: {file_hash(TOKENIZER)}")  # fingerprint of the file, to spot changes

    # Special ids must stay fixed.
    # Why: the model code assumes these exact numbers.
    special = [tok.token_to_id(t) for t in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]]
    # OK only if the numbers match the ones in config.
    print("special ids:", "OK" if special == [PAD, UNK, CLS, SEP, MASK] else f"ERROR {special}")

    # Encode/decode test. Lowercasing means the expected text is lowercase too.
    # The "İ" -> "i" replacement matches the tokenizer's Turkish normalization.
    errors = 0  # count of problems found
    # Test every sentence, plus one with Turkish letters.
    for c in SENTENCES + ["Türkçe ığüşöç İstanbul ve ankara."]:
        enc = tok.encode(c)  # text -> ids
        # An unknown token means the tokenizer could not handle some letter or word.
        if UNK in enc.ids:
            print("ERROR [UNK] found:", c)
            errors += 1
            continue  # skip the decode check for this one
        # ids -> text again, without the special tokens.
        back = tok.decode(enc.ids, skip_special_tokens=True)
        # What the text should look like after our normalization (İ -> i, lowercase).
        expected = c.replace("İ", "i").lower()
        # Compare the two, ignoring extra spaces.
        if " ".join(back.split()) != " ".join(expected.split()):
            print("ERROR decode mismatch:", c, "->", back)
            errors += 1
    # Summary of the test.
    print("encode/decode test:", "OK" if errors == 0 else f"{errors} ERRORS")


def _ids_tensor(tok, texts):
    # Encode every text into a list of ids.
    encs = [tok.encode(m).ids for m in texts]
    # Length of the longest one.
    n = max(len(k) for k in encs)
    # Table full of PAD (0), one row per text.
    ids = torch.full((len(encs), n), PAD, dtype=torch.long)
    # Copy each text's ids into its row.
    for i, k in enumerate(encs):
        ids[i, :len(k)] = torch.tensor(k, dtype=torch.long)
    # Second result: True where a real token is, False for padding.
    return ids, ids != PAD


def overfit():
    set_seed(0)  # fixed seed, so the result repeats
    # Use the GPU if there is one, otherwise the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(TOKENIZER)  # load tokenizer
    ids, real = _ids_tensor(tok, SENTENCES)  # test sentences as one table

    # Build the small pilot model and move it to the device.
    net = Encoder(PILOT).to(device)
    net.train()  # training mode (turns on things like dropout)
    # Optimizer: the method that updates the weights. lr is the step size.
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)

    losses = []  # loss of each step, to check at the end
    # Train on the same few sentences 300 times. Goal: the model should memorize them.
    for step in range(300):
        # Hide about 15% of the tokens (masking).
        inp, sel, target = mlm_mask(ids, PILOT.vocab, 0.15)
        # Run the model: get a vector for each token.
        hidden = net(inp.to(device), real.to(device))
        # Loss: how wrong the guesses are, only for the hidden tokens.
        loss = F.cross_entropy(net.mlm_logits(hidden, sel.to(device)), target.to(device))
        opt.zero_grad()  # clear the old gradients (the "how to change" numbers)
        loss.backward()  # compute new gradients
        # Limit the gradient size, so one step cannot jump too far.
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()  # update the weights
        losses.append(loss.item())  # save the loss as a plain number
        if step % 50 == 0:  # print every 50 steps
            print(f"step {step}: loss {loss.item():.4f}")

    avg = float(np.mean(losses[-10:]))  # average of the last 10 steps, to smooth out single-step noise
    # Below 0.5 means the model learned the sentences.
    verdict = "OK" if avg < 0.5 else "ERROR"
    print(f"overfit: avg loss of last 10 steps {avg:.4f} -> {verdict}")


def speed():
    # The speed test needs a GPU. Stop if there is none.
    if not torch.cuda.is_available():
        print("ERROR: no CUDA, the speed test needs a GPU.")
        return

    cfg = BASE  # use the big base model
    # batch: texts per step. length: tokens per text. n_steps: measured steps. warmup: first steps, not measured.
    batch, length, n_steps, warmup = 16, 256, 5, 2
    set_seed(0)

    # Run once in full precision (fp32) and once in fp16 (faster).
    for mode in ["fp32", "fp16"]:
        use_fp16 = mode == "fp16"  # True only for the fp16 run
        # Build the base model on the GPU.
        net = Encoder(cfg).cuda()
        # Save memory: recompute some values during backward instead of storing them.
        net.use_checkpoint = True
        net.train()  # training mode
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)  # optimizer
        # Scaler: keeps small fp16 numbers from becoming zero. Does nothing if fp16 is off.
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        # Reset the "max memory used" counter, so this mode is measured alone.
        torch.cuda.reset_peak_memory_stats()

        # Loop over warm-up steps and measured steps.
        for step in range(warmup + n_steps):
            # Start the timer after warm-up. synchronize() waits until the GPU is done.
            if step == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            ids = torch.randint(5, cfg.vocab, (batch, length))  # random ids are enough for speed
            inp, sel, target = mlm_mask(ids, cfg.vocab, 0.15)  # same masking as training
            # Run the forward pass in fp16 if this mode uses it.
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                hidden = net(inp.cuda())
                logits = net.mlm_logits(hidden, sel.cuda())
            loss = F.cross_entropy(logits.float(), target.cuda())  # loss in fp32
            opt.zero_grad()  # clear old gradients
            scaler.scale(loss).backward()  # backward pass, with scaling for fp16
            scaler.unscale_(opt)  # undo the scaling before clipping
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # limit gradient size
            scaler.step(opt)  # update the weights
            scaler.update()  # adjust the scale for the next step

        torch.cuda.synchronize()  # wait for the GPU before reading the timer
        secs = time.time() - t0  # time taken by the measured steps
        # Tokens per second. Higher is faster.
        tok_s = batch * length * n_steps / secs
        # Max GPU memory used, in GB (1024 ** 3 bytes).
        mem = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"{mode}: {tok_s:.0f} tok/s, peak memory {mem:.2f} GB, "
              f"last loss {loss.item():.4f}")

        # Free the GPU memory before the next mode.
        del net, opt, scaler
        torch.cuda.empty_cache()


def _pairs():
    """Returns the held-out pairs: in each pairs_*.jsonl file, line no % 20 == 0,
    at most one pair per group, at most 500 pairs.
    Note: finetune.py must not train on these lines (same rule)."""
    # a_list / b_list: the held-out texts. seen: groups already taken.
    a_list, b_list, seen = [], [], set()
    # Go through each pair file, in name order.
    for path in sorted(glob.glob(os.path.join(PAIR_DIR, "pairs_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            # i is the line number, starting at 0.
            for i, line in enumerate(f):
                # Keep only every 20th line (the held-out ones).
                if i % 20 != 0:
                    continue
                pair = json.loads(line)  # read the JSON line
                # Only one pair per group, so the test is fair. Same group = similar texts.
                if pair["group"] in seen:
                    continue
                seen.add(pair["group"])  # mark the group as used
                a_list.append(pair["a"])  # keep both texts of the pair
                b_list.append(pair["b"])
                if len(a_list) >= 500:  # enough pairs: stop
                    return a_list, b_list
    # Fewer than 500 found: return what we have.
    return a_list, b_list


def pairs():
    # Imported here, so only this check needs the trained model.
    import embedder  # embedder.py in the root; gives a clear error if own-v1.pt is missing

    a_list, b_list = _pairs()  # get the held-out pairs
    n = len(a_list)  # how many pairs we have
    # Too few pairs to say anything useful.
    if n < 20:
        print(f"ERROR: too few held-out pairs ({n}). Check the pairs_*.jsonl files.")
        return

    # Turn every "a" text into a vector (length 512).
    emb_a = embedder.embed_passages(a_list)
    # Same for every "b" text.
    emb_b = embedder.embed_passages(b_list)
    # Similarity of each a with each b. The vectors have length 1, so the dot product is the similarity.
    scores = emb_a @ emb_b.T
    # For each row, the 5 best matches (highest score first). The minus sign makes argsort go from highest.
    top5 = np.argsort(-scores, axis=1)[:, :5]
    # Count the rows where the right answer (same index) is in the top 5.
    correct = sum(1 for i in range(n) if i in top5[i])
    # Print the rate. Random guessing would give 5/n.
    print(f"top-5 rate: {correct / n:.3f} ({correct}/{n} pairs). "
          "Health check, not a benchmark. Random baseline: 5/n.")


def all_checks():
    # Run each check in order.
    for name, fn in [("params", params), ("tokenizer", tokenizer), ("overfit", overfit),
                     ("speed", speed), ("pairs", pairs)]:
        print(f"--- {name} ---")  # header for this check
        try:
            fn()
        except Exception as e:  # if one check fails, the others still run
            print(f"ERROR ({name}): {e}")


def main():
    # Map each command name to its function.
    commands = {"params": params, "tokenizer": tokenizer, "overfit": overfit,
                "speed": speed, "pairs": pairs, "all": all_checks}
    p = argparse.ArgumentParser(description="Model health checks")  # set up the command line
    # The command must be one of the names in the map.
    p.add_argument("cmd", choices=list(commands))
    # Run the chosen command.
    commands[p.parse_args().cmd]()


if __name__ == "__main__":
    main()
