import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model.config import BASE, PILOT, get_config, PAD, UNK, CLS, SEP, MASK
from model.data import mlm_mask
from model.network import Encoder, count_params
from model.train_utils import file_hash, set_seed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.path.join(ROOT, "model", "weights", "tokenizer.json")
PAIR_DIR = os.path.join(ROOT, "model", "data_set")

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
    for name in ["base", "pilot"]:
        count = count_params(Encoder(get_config(name)))
        print(f"{name}: {count} params ({count / 1e6:.2f} M)")
    base = count_params(Encoder(BASE))
    if not 40e6 <= base <= 52e6:
        print("WARNING: base should be about 46M.")


def tokenizer():
    tok = Tokenizer.from_file(TOKENIZER)
    print(f"vocab size: {tok.get_vocab_size()}")
    print(f"tokenizer hash: {file_hash(TOKENIZER)}")

    special = [tok.token_to_id(t) for t in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]]
    print("special ids:", "OK" if special == [PAD, UNK, CLS, SEP, MASK] else f"ERROR {special}")

    errors = 0
    for c in SENTENCES + ["Türkçe ığüşöç İstanbul ve ankara."]:
        enc = tok.encode(c)
        if UNK in enc.ids:
            print("ERROR [UNK] found:", c)
            errors += 1
            continue
        back = tok.decode(enc.ids, skip_special_tokens=True)
        expected = c.replace("İ", "i").lower()
        if " ".join(back.split()) != " ".join(expected.split()):
            print("ERROR decode mismatch:", c, "->", back)
            errors += 1
    print("encode/decode test:", "OK" if errors == 0 else f"{errors} ERRORS")


def _ids_tensor(tok, texts):
    encs = [tok.encode(m).ids for m in texts]
    n = max(len(k) for k in encs)
    ids = torch.full((len(encs), n), PAD, dtype=torch.long)
    for i, k in enumerate(encs):
        ids[i, :len(k)] = torch.tensor(k, dtype=torch.long)
    return ids, ids != PAD


def overfit():
    set_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(TOKENIZER)
    ids, real = _ids_tensor(tok, SENTENCES)

    net = Encoder(PILOT).to(device)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)

    losses = []
    for step in range(300):
        inp, sel, target = mlm_mask(ids, PILOT.vocab, 0.15)
        hidden = net(inp.to(device), real.to(device))
        loss = F.cross_entropy(net.mlm_logits(hidden, sel.to(device)), target.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"step {step}: loss {loss.item():.4f}")

    avg = float(np.mean(losses[-10:]))
    verdict = "OK" if avg < 0.5 else "ERROR"
    print(f"overfit: avg loss of last 10 steps {avg:.4f} -> {verdict}")


def speed():
    if not torch.cuda.is_available():
        print("ERROR: no CUDA, the speed test needs a GPU.")
        return

    cfg = BASE
    batch, length, n_steps, warmup = 16, 256, 5, 2
    set_seed(0)

    for mode in ["fp32", "fp16"]:
        use_fp16 = mode == "fp16"
        net = Encoder(cfg).cuda()
        net.use_checkpoint = True
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        torch.cuda.reset_peak_memory_stats()

        for step in range(warmup + n_steps):
            if step == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            ids = torch.randint(5, cfg.vocab, (batch, length))
            inp, sel, target = mlm_mask(ids, cfg.vocab, 0.15)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                hidden = net(inp.cuda())
                logits = net.mlm_logits(hidden, sel.cuda())
            loss = F.cross_entropy(logits.float(), target.cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        torch.cuda.synchronize()
        secs = time.time() - t0
        tok_s = batch * length * n_steps / secs
        mem = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"{mode}: {tok_s:.0f} tok/s, peak memory {mem:.2f} GB, "
              f"last loss {loss.item():.4f}")

        del net, opt, scaler
        torch.cuda.empty_cache()


def _pairs():
    a_list, b_list, seen = [], [], set()
    for path in sorted(glob.glob(os.path.join(PAIR_DIR, "pairs_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i % 20 != 0:
                    continue
                pair = json.loads(line)
                if pair["group"] in seen:
                    continue
                seen.add(pair["group"])
                a_list.append(pair["a"])
                b_list.append(pair["b"])
                if len(a_list) >= 500:
                    return a_list, b_list
    return a_list, b_list


def pairs():
    import embedder

    a_list, b_list = _pairs()
    n = len(a_list)
    if n < 20:
        print(f"ERROR: too few held-out pairs ({n}). Check the pairs_*.jsonl files.")
        return

    emb_a = embedder.embed_passages(a_list)
    emb_b = embedder.embed_passages(b_list)
    scores = emb_a @ emb_b.T
    top5 = np.argsort(-scores, axis=1)[:, :5]
    correct = sum(1 for i in range(n) if i in top5[i])
    print(f"top-5 rate: {correct / n:.3f} ({correct}/{n} pairs). "
          "Health check, not a benchmark. Random baseline: 5/n.")


def all_checks():
    for name, fn in [("params", params), ("tokenizer", tokenizer), ("overfit", overfit),
                     ("speed", speed), ("pairs", pairs)]:
        print(f"--- {name} ---")
        try:
            fn()
        except Exception as e:
            print(f"ERROR ({name}): {e}")


def main():
    commands = {"params": params, "tokenizer": tokenizer, "overfit": overfit,
                "speed": speed, "pairs": pairs, "all": all_checks}
    p = argparse.ArgumentParser(description="Model health checks")
    p.add_argument("cmd", choices=list(commands))
    commands[p.parse_args().cmd]()


if __name__ == "__main__":
    main()
