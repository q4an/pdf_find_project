"""Transformer encoder (plain PyTorch). Turns text into a vector.
Usage: from model.network import Encoder, count_params (from the root folder: python -m model.pretrain ...)
Training code does not run this file directly; settings are in model/config.py.
"""
# PyTorch: tensors and math on them.
import torch
# nn: building blocks for neural networks (layers, modules).
import torch.nn as nn
# F: functions like softmax, normalize, attention (no stored weights).
import torch.nn.functional as F
# checkpoint: re-run a block during backprop instead of storing its values (saves memory).
from torch.utils.checkpoint import checkpoint

# Id of the padding token (0). Used in the pool step to ignore filler pieces.
from model.config import PAD


class Block(nn.Module):
    # Pre-LN block: x = x + attn(ln(x)); x = x + ffn(ln(x))
    # One transformer layer: attention, then a feed-forward part. Both add their result back to x.
    def __init__(self, cfg):
        super().__init__()
        # Number of attention heads (parallel attention views).
        self.heads = cfg.heads
        # Dropout chance, saved for the attention step.
        self.dropout_p = cfg.dropout
        # Normalize each vector to mean 0 and spread 1 before attention ("pre-LN").
        self.ln1 = nn.LayerNorm(cfg.dim)
        # One linear layer makes Q, K, V (query, key, value) all at once: 3 times the size.
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        # Mixes the attention output back to size dim.
        self.out = nn.Linear(cfg.dim, cfg.dim)
        # Normalize again before the feed-forward part.
        self.ln2 = nn.LayerNorm(cfg.dim)
        # Feed-forward: make the vector bigger (hidden), apply GELU (smooth ReLU), make it smaller again.
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.dim),
        )
        # Dropout: randomly zeroes some values during training, to avoid memorizing.
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        # x: (B, L, D) = batch of texts, pieces per text, size of each vector.
        # mask: tells attention which pieces it may look at (PAD pieces are hidden).
        # Read the sizes: b = batch, l = length, d = vector size.
        b, l, d = x.shape
        # Normalize, make Q/K/V in one go, then split the last dim into heads.
        qkv = self.qkv(self.ln1(x)).view(b, l, 3, self.heads, d // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, L, dk)
        # Take out Q (what I look for), K (what each piece offers), V (the content).
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Attention dropout only while training. In eval mode it is 0.0 (off).
        p = self.dropout_p if self.training else 0.0
        # Attention: each piece mixes in info from other pieces, weighted by Q-K match.
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        # Join the heads back into one vector per piece: (B, heads, L, dk) -> (B, L, D).
        a = a.transpose(1, 2).reshape(b, l, d)
        # Residual connection: add the attention result to the original x.
        x = x + self.drop(self.out(a))
        # Second residual: add the feed-forward result to x.
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class Encoder(nn.Module):
    # Word and position tables, blocks, final LayerNorm
    # The whole model: word table, position table, stack of blocks, final normalization.
    use_checkpoint = False  # True: run each block with checkpoint (saves memory)

    def __init__(self, cfg):
        super().__init__()
        # Word table: each token id gets its own vector of size dim.
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.dim)
        # Position table: each position (0, 1, 2, ...) gets a vector. Gives the model word order.
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.dim)
        # Stack of cfg.layers Block layers, one after another.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        # Final normalization after the last block.
        self.final_ln = nn.LayerNorm(cfg.dim)
        # Give every Linear and Embedding layer small random starting values.
        self.apply(_init_weights)

    def forward(self, ids, real=None):
        # ids: (B, L) LongTensor. real: (B, L) bool, True = real piece. None = all real.
        # l = number of pieces in each text (the sequence length).
        l = ids.shape[1]
        # Position numbers 0, 1, ..., l-1 on the same device (CPU or GPU) as ids.
        pos = torch.arange(l, device=ids.device)
        # Each piece = its word vector + its position vector.
        x = self.tok_emb(ids) + self.pos_emb(pos)
        # Mask for attention. Shape (B, 1, 1, L) so it fits all heads and queries. None = no mask.
        mask = None if real is None else real[:, None, None, :]
        # Run the input through each block in order.
        for blk in self.blocks:
            # Checkpoint: recompute values on backward, so less memory is used (but it is slower).
            if self.use_checkpoint:
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        # Normalize the final output and return it, shape (B, L, D).
        return self.final_ln(x)

    def pool(self, hidden, real=None):
        # Mean of the non-PAD pieces, then L2 normalize
        # Turns many piece vectors into ONE vector per text.
        if real is None:
            # No padding: every piece counts as 1.
            m = torch.ones(hidden.shape[:2], device=hidden.device)
        else:
            # 1.0 for real pieces, 0.0 for PAD pieces. Same dtype as hidden.
            m = real.to(hidden.dtype)
        # Add up the vectors of the real pieces (PAD pieces become 0 because m is 0).
        total = (hidden * m[:, :, None]).sum(dim=1)
        # How many real pieces each text has. clamp(min=1) avoids dividing by zero.
        count = m.sum(dim=1, keepdim=True).clamp(min=1)
        # Average, then L2 normalize: each vector gets length 1. Then cosine similarity = dot product.
        return F.normalize(total / count, dim=-1)

    def embed(self, ids, real=None):
        # Full path: run the encoder, then pool into one vector per text.
        return self.pool(self.forward(ids, real), real)

    def mlm_logits(self, hidden, sel):
        # sel: (B, L) bool. Weight tying: no separate Linear, uses the transpose of the word table.
        # Scores for each vocabulary word at the selected (masked) positions.
        # Weight tying: reuse the word table as the output layer. Saves parameters, usually works well.
        return hidden[sel] @ self.tok_emb.weight.T


def _init_weights(module):
    # Linear and Embedding: normal(0, 0.02), bias zero
    # Called on every layer. Only Linear and Embedding get new values; others keep defaults.
    if isinstance(module, (nn.Linear, nn.Embedding)):
        # Random values from a normal (bell) curve, centered at 0, small spread (0.02).
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # Biases start at 0.
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def count_params(model):
    # Total number of learnable numbers in the model.
    return sum(p.numel() for p in model.parameters())
