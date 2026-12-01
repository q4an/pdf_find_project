import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.config import PAD


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.dropout_p = cfg.dropout
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.out = nn.Linear(cfg.dim, cfg.dim)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.dim),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        b, l, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, l, 3, self.heads, d // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        p = self.dropout_p if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        a = a.transpose(1, 2).reshape(b, l, d)
        x = x + self.drop(self.out(a))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class Encoder(nn.Module):
    use_checkpoint = False

    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.dim)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.final_ln = nn.LayerNorm(cfg.dim)
        self.apply(_init_weights)

    def forward(self, ids, real=None):
        l = ids.shape[1]
        pos = torch.arange(l, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        mask = None if real is None else real[:, None, None, :]
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        return self.final_ln(x)

    def pool(self, hidden, real=None):
        if real is None:
            m = torch.ones(hidden.shape[:2], device=hidden.device)
        else:
            m = real.to(hidden.dtype)
        total = (hidden * m[:, :, None]).sum(dim=1)
        count = m.sum(dim=1, keepdim=True).clamp(min=1)
        return F.normalize(total / count, dim=-1)

    def embed(self, ids, real=None):
        return self.pool(self.forward(ids, real), real)

    def mlm_logits(self, hidden, sel):
        return hidden[sel] @ self.tok_emb.weight.T


def _init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
