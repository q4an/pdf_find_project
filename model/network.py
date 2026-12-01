import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.config import PAD


# One transformer block: attention followed by a feed-forward part.
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Save a few settings for later use in forward().
        self.heads = cfg.heads
        self.dropout_p = cfg.dropout
        # LayerNorm rescales values to a stable range. One before attention...
        self.ln1 = nn.LayerNorm(cfg.dim)
        # Makes query, key and value vectors in one step (3 times the width).
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        # Mixes the attention result back to the model width.
        self.out = nn.Linear(cfg.dim, cfg.dim)
        # ...and one before the feed-forward part.
        self.ln2 = nn.LayerNorm(cfg.dim)
        # Feed-forward part: widen, apply GELU (a smooth activation), shrink back.
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.dim),
        )
        # Dropout: randomly hides some values during training to reduce overfitting.
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        # b = batch size, l = sequence length, d = model width.
        b, l, d = x.shape
        # Normalize, then compute query/key/value. Split them into heads.
        qkv = self.qkv(self.ln1(x)).view(b, l, 3, self.heads, d // self.heads)
        # Move the axes so the head axis comes before the sequence axis.
        qkv = qkv.permute(2, 0, 3, 1, 4)
        # Pick out the query (q), key (k) and value (v) tensors.
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Use dropout inside attention only while training.
        p = self.dropout_p if self.training else 0.0
        # Attention: each token looks at other tokens. The mask hides padding.
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        # Put the heads back together into one vector per token.
        a = a.transpose(1, 2).reshape(b, l, d)
        # Residual connections: add the new result to the input (x = x + ...).
        # Pre-LN: LayerNorm runs before each sub-layer, which keeps training stable.
        x = x + self.drop(self.out(a))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


# The whole encoder: turns token ids into a vector for each token.
class Encoder(nn.Module):
    # Gradient checkpointing: saves memory by recomputing parts in backward. Off by default.
    use_checkpoint = False

    def __init__(self, cfg):
        super().__init__()
        # Lookup table: one vector per token id.
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.dim)
        # Lookup table: one vector per position (1st, 2nd, ... token).
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.dim)
        # Stack of transformer blocks, as many as cfg.layers.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        # One last LayerNorm on the final output.
        self.final_ln = nn.LayerNorm(cfg.dim)
        # Give every Linear and Embedding layer its starting random weights.
        self.apply(_init_weights)

    def forward(self, ids, real=None):
        # Number of tokens in the input.
        l = ids.shape[1]
        # Position numbers 0, 1, 2, ... l-1, on the same device as the input.
        pos = torch.arange(l, device=ids.device)
        # Token meaning plus token position, added together.
        x = self.tok_emb(ids) + self.pos_emb(pos)
        # Build the attention mask from "real" (1 = real token, 0 = padding). None means no mask.
        mask = None if real is None else real[:, None, None, :]
        # Run every block in order.
        for blk in self.blocks:
            if self.use_checkpoint:
                # Same as blk(x, mask), but saves memory.
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        # Final LayerNorm, then return the per-token vectors.
        return self.final_ln(x)

    # Mean pooling: average all real token vectors into one sentence vector.
    def pool(self, hidden, real=None):
        if real is None:
            # No padding info: every token counts as real.
            m = torch.ones(hidden.shape[:2], device=hidden.device)
        else:
            # Use the 1/0 padding info as weights, same dtype as hidden.
            m = real.to(hidden.dtype)
        # Sum the vectors of real tokens. Padding is multiplied by 0, so it adds nothing.
        total = (hidden * m[:, :, None]).sum(dim=1)
        # How many real tokens each sentence has. clamp avoids dividing by 0.
        count = m.sum(dim=1, keepdim=True).clamp(min=1)
        # Average, then L2 normalize: make every vector length 1 so cosine similarity works well.
        return F.normalize(total / count, dim=-1)

    # Full path from token ids to one normalized sentence vector.
    def embed(self, ids, real=None):
        return self.pool(self.forward(ids, real), real)

    # Predict masked words: score the selected token vectors against every token embedding.
    # Weight tying: reuses the token embedding table as the output layer, so no extra weights.
    def mlm_logits(self, hidden, sel):
        return hidden[sel] @ self.tok_emb.weight.T


# Starting weights: small random numbers (std 0.02). Biases start at 0.
def _init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


# Count how many trainable numbers (parameters) the model has.
def count_params(model):
    return sum(p.numel() for p in model.parameters())
