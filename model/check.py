# Imports: standard library first.
import argparse
import glob
import json
import os
import time

# numpy (number arrays), PyTorch (deep learning library), its functional API (losses).
import numpy as np
import torch
import torch.nn.functional as F
# Tokenizer from the Hugging Face "tokenizers" library. It turns text into token ids.
from tokenizers import Tokenizer

# Project code: settings, the masking helper, the network, small helpers.
from model.config import BASE, PILOT, get_config, PAD, UNK, CLS, SEP, MASK
from model.data import mlm_mask
from model.network import Encoder, count_params
from model.train_utils import file_hash, set_seed

# Paths. ROOT is the project folder (two levels up from this file).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.path.join(ROOT, "model", "weights", "tokenizer.json")   # tokenizer file
PAIR_DIR = os.path.join(ROOT, "model", "data_set")                     # folder with pair files

# Sample sentences (Turkish and English) used to test the tokenizer.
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


# Check 1: count the parameters (weights) of the "base" and "pilot" models.
def params():
    for name in ["base", "pilot"]:
        # Build the model and count its weights.
        count = count_params(Encoder(get_config(name)))
        # Print the count, both as a full number and in millions.
        print(f"{name}: {count} params ({count / 1e6:.2f} M)")
    # The base model should be about 46 million weights. Warn if it is far off.
    base = count_params(Encoder(BASE))
    if not 40e6 <= base <= 52e6:
        print("WARNING: base should be about 46M.")


# Check 2: test the tokenizer.
def tokenizer():
    # Load the tokenizer file.
    tok = Tokenizer.from_file(TOKENIZER)
    print(f"vocab size: {tok.get_vocab_size()}")
    # Print the hash, so we can see which tokenizer version this is.
    print(f"tokenizer hash: {file_hash(TOKENIZER)}")

    # The special tokens must have the same ids that the model code expects.
    special = [tok.token_to_id(t) for t in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]]
    print("special ids:", "OK" if special == [PAD, UNK, CLS, SEP, MASK] else f"ERROR {special}")

    # Count the errors. Test every sample sentence, plus one extra sentence with special Turkish letters.
    errors = 0
    for c in SENTENCES + ["Türkçe ığüşöç İstanbul ve ankara."]:
        # Turn the sentence into token ids.
        enc = tok.encode(c)
        # [UNK] means the tokenizer did not know a piece of the text. That is an error.
        if UNK in enc.ids:
            print("ERROR [UNK] found:", c)
            errors += 1
            continue
        # Turn the ids back into text. The result should match the original (up to case).
        back = tok.decode(enc.ids, skip_special_tokens=True)
        # Expected text: lower case. The Turkish capital İ becomes i (plain Python lower() gives a dot).
        expected = c.replace("İ", "i").lower()
        # Compare the two texts. Spaces are normalized first so extra spaces do not count as errors.
        if " ".join(back.split()) != " ".join(expected.split()):
            print("ERROR decode mismatch:", c, "->", back)
            errors += 1
    print("encode/decode test:", "OK" if errors == 0 else f"{errors} ERRORS")


# Helper: turn a list of texts into one padded tensor of token ids, plus a mask of the real tokens.
def _ids_tensor(tok, texts):
    # Encode every text into a list of ids.
    encs = [tok.encode(m).ids for m in texts]
    # The longest text decides the width of the table.
    n = max(len(k) for k in encs)
    # Fill the table with PAD (empty space), then copy each text into its row.
    ids = torch.full((len(encs), n), PAD, dtype=torch.long)
    for i, k in enumerate(encs):
        ids[i, :len(k)] = torch.tensor(k, dtype=torch.long)
    # The mask is True where a real token is (not PAD).
    return ids, ids != PAD


# Check 3: overfit test. Train on the same few sentences again and again.
# If the model cannot learn even this, something in the code is broken.
def overfit():
    # Fix the random seed so the test is repeatable.
    set_seed(0)
    # Use GPU if available, otherwise CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Load the tokenizer and turn the sample sentences into a padded table.
    tok = Tokenizer.from_file(TOKENIZER)
    ids, real = _ids_tensor(tok, SENTENCES)

    # Build a small model (pilot) and put it in training mode.
    net = Encoder(PILOT).to(device)
    net.train()
    # AdamW optimizer with a fairly high learning rate, so the model learns fast.
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)

    # Keep the loss of every step, to check the end result later.
    losses = []
    # Run 300 steps on the same data.
    for step in range(300):
        # Hide 15 percent of the tokens at random. Get the masked input, the mask, and the true tokens.
        inp, sel, target = mlm_mask(ids, PILOT.vocab, 0.15)
        # Forward pass: encode the input, then predict the hidden tokens.
        hidden = net(inp.to(device), real.to(device))
        loss = F.cross_entropy(net.mlm_logits(hidden, sel.to(device)), target.to(device))
        # Backward pass: clear old gradients, compute new ones, clip their size, and update the weights.
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        # Save the loss as a plain number.
        losses.append(loss.item())
        # Print the loss every 50 steps.
        if step % 50 == 0:
            print(f"step {step}: loss {loss.item():.4f}")

    # Average the last 10 losses (less noisy than one value).
    avg = float(np.mean(losses[-10:]))
    # If the average is below 0.5, the model learned the data. Otherwise it failed.
    verdict = "OK" if avg < 0.5 else "ERROR"
    print(f"overfit: avg loss of last 10 steps {avg:.4f} -> {verdict}")


# Check 4: speed test. Compare fp32 (normal) and fp16 (half precision) on the GPU.
def speed():
    # The speed test needs a GPU. Stop with a message if there is none.
    if not torch.cuda.is_available():
        print("ERROR: no CUDA, the speed test needs a GPU.")
        return

    # Settings for the test: base model, batch 16, length 256, 5 timed steps after 2 warmup steps.
    cfg = BASE
    batch, length, n_steps, warmup = 16, 256, 5, 2
    set_seed(0)

    # Run the same test twice: once without fp16, once with fp16.
    for mode in ["fp32", "fp16"]:
        use_fp16 = mode == "fp16"
        # Fresh model on the GPU, with gradient checkpointing, in training mode.
        net = Encoder(cfg).cuda()
        net.use_checkpoint = True
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
        # The scaler is only active for fp16.
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        # Reset the peak memory counter, so we measure only this run.
        torch.cuda.reset_peak_memory_stats()

        # Run the warmup steps first, then the timed steps.
        for step in range(warmup + n_steps):
            # Start the timer after the warmup steps.
            if step == warmup:
                # Wait for the GPU to finish earlier work, so the timing is correct.
                torch.cuda.synchronize()
                t0 = time.time()
            # Random token ids (fake data is fine here, we only measure speed).
            ids = torch.randint(5, cfg.vocab, (batch, length))
            inp, sel, target = mlm_mask(ids, cfg.vocab, 0.15)
            # Forward pass. Under autocast, math runs in fp16 when use_fp16 is True.
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                hidden = net(inp.cuda())
                logits = net.mlm_logits(hidden, sel.cuda())
            loss = F.cross_entropy(logits.float(), target.cuda())
            # Backward pass and optimizer update, with the scaler as in pretrain.py.
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        # Wait for the GPU, then compute tokens per second and the peak memory in GB.
        torch.cuda.synchronize()
        secs = time.time() - t0
        tok_s = batch * length * n_steps / secs
        mem = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"{mode}: {tok_s:.0f} tok/s, peak memory {mem:.2f} GB, "
              f"last loss {loss.item():.4f}")

        # Free the GPU memory before the next mode, so the two runs do not affect each other.
        del net, opt, scaler
        torch.cuda.empty_cache()


# Helper: read a small set of held-out pairs from the pair files.
def _pairs():
    a_list, b_list, seen = [], [], set()
    # Go through all pair files, in sorted order.
    for path in sorted(glob.glob(os.path.join(PAIR_DIR, "pairs_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                # Take only every 20th line, to spread the sample over the whole file.
                if i % 20 != 0:
                    continue
                pair = json.loads(line)
                # Only one pair per group, so the test does not get the same topic twice.
                if pair["group"] in seen:
                    continue
                seen.add(pair["group"])
                a_list.append(pair["a"])
                b_list.append(pair["b"])
                # Stop after 500 pairs.
                if len(a_list) >= 500:
                    return a_list, b_list
    return a_list, b_list


# Check 5: retrieval health check. For each text A, is its true partner B among the top 5 most similar?
def pairs():
    # Import the embedder here (not at the top), so the other checks work even if it is missing.
    import embedder

    a_list, b_list = _pairs()
    n = len(a_list)
    # Too few pairs make the number meaningless, so stop.
    if n < 20:
        print(f"ERROR: too few held-out pairs ({n}). Check the pairs_*.jsonl files.")
        return

    # Turn every text into an embedding vector (a list of numbers that represents its meaning).
    emb_a = embedder.embed_passages(a_list)
    emb_b = embedder.embed_passages(b_list)
    # Similarity of every A with every B (dot product, like a matrix of scores).
    scores = emb_a @ emb_b.T
    # For each A, the 5 best matching B indexes (highest score first).
    top5 = np.argsort(-scores, axis=1)[:, :5]
    # Count how many A have their own partner (same index i) in the top 5.
    correct = sum(1 for i in range(n) if i in top5[i])
    # Print the rate. A random guess would get 5/n, so that is the baseline to compare with.
    print(f"top-5 rate: {correct / n:.3f} ({correct}/{n} pairs). "
          "Health check, not a benchmark. Random baseline: 5/n.")


# Run every check in order. If one check crashes, print the error and go on with the next.
def all_checks():
    for name, fn in [("params", params), ("tokenizer", tokenizer), ("overfit", overfit),
                     ("speed", speed), ("pairs", pairs)]:
        print(f"--- {name} ---")
        try:
            fn()
        except Exception as e:
            print(f"ERROR ({name}): {e}")


# Read the command and run it. Example: python model/check.py tokenizer
def main():
    # Map each command name to its function.
    commands = {"params": params, "tokenizer": tokenizer, "overfit": overfit,
                "speed": speed, "pairs": pairs, "all": all_checks}
    p = argparse.ArgumentParser(description="Model health checks")
    # The first argument must be one of the command names.
    p.add_argument("cmd", choices=list(commands))
    # Parse the command line and run the chosen function.
    commands[p.parse_args().cmd]()


# Run main() only when this file is started directly (python model/check.py ...).
if __name__ == "__main__":
    main()
