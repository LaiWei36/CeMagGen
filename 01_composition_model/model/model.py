"""
Small LLaMA-architecture causal LM for composition generation (V1 spec §4,
Option A): RMSNorm pre-norm, rotary position embeddings (RoPE), SwiGLU MLP,
no biases, tied input/output embeddings. Pure PyTorch — no HF dependency.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 122
    dim: int = 320
    n_layers: int = 8
    n_heads: int = 8
    max_seq: int = 48
    dropout: float = 0.0
    rope_theta: float = 10000.0

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(head_dim, max_seq, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq).float()
    freqs = torch.outer(t, inv)                    # (T, hd/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    """x: (B, nh, T, hd). Standard half-split rotation."""
    T = x.shape[2]
    cos = cos[:T].view(1, 1, T, -1)
    sin = sin[:T].view(1, 1, T, -1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(8 * cfg.dim / 3)
        hidden = 32 * ((hidden + 31) // 32)        # round up to multiple of 32
        self.w1 = nn.Linear(cfg.dim, hidden, bias=False)   # gate
        self.w3 = nn.Linear(cfg.dim, hidden, bias=False)   # up
        self.w2 = nn.Linear(hidden, cfg.dim, bias=False)   # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class CompositionLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight            # weight tying
        cos, sin = precompute_rope(cfg.dim // cfg.n_heads, cfg.max_seq,
                                   cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():              # scaled residual init
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def sample(self, prompts, max_new, temperature=0.8, top_k=0, top_p=0.0,
               allowed_ids=None, eos_id=2, forbid_ids=(0, 1, 3)):
        """Batched ancestral sampling. prompts: LongTensor (B, T0) starting
        with BOS (+ optional prefix element ids). Returns (B, <=T0+max_new).

        allowed_ids: iterable of token ids to permit (EOS auto-included);
        everything else is masked out — constrained decoding (spec §5).
        """
        self.eval()
        device = prompts.device
        B = prompts.size(0)
        mask = None
        if allowed_ids is not None:
            mask = torch.full((self.cfg.vocab_size,), float("-inf"),
                              device=device)
            ids = list(allowed_ids) + [eos_id]
            mask[torch.tensor(sorted(set(ids)), device=device)] = 0.0
        out = prompts
        done = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_new):
            logits, _ = self(out[:, -self.cfg.max_seq:])
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            for fid in forbid_ids:
                logits[:, fid] = float("-inf")
            if mask is not None:
                logits = logits + mask
            if top_k and top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.size(-1)),
                                 dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p and 0.0 < top_p < 1.0:
                srt, idx_srt = torch.sort(logits, descending=True, dim=-1)
                cum = torch.softmax(srt, dim=-1).cumsum(dim=-1)
                drop = cum - torch.softmax(srt, dim=-1) > top_p
                srt = srt.masked_fill(drop, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(
                    -1, idx_srt, srt)
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            nxt[done] = eos_id                      # finished rows keep EOS
            out = torch.cat([out, nxt], dim=1)
            done = done | (nxt.squeeze(1) == eos_id)
            if bool(done.all()):
                break
        return out
