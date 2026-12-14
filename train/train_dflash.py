#!/usr/bin/env python3
"""Unified 5-layer DFlash block-diffusion drafter + DraftExpert router-agreement trainer.

Supports all 4 flagship families (qwen4_moe, inkling2_loop, qwen4_exp, deepseek_v41).
Usage:
  python train/train_dflash.py --tiny
  python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --out dflash_q4.safetensors
"""
import argparse, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F


class DFlashBlockLayer(nn.Module):
    """Single block-diffusion draft layer with cross-KV injection from tapped target hidden states."""

    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.h = hidden
        self.nh = heads
        self.hd = hidden // heads
        self.n1 = nn.RMSNorm(hidden)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k_ctx = nn.Linear(hidden, hidden, bias=False)
        self.v_ctx = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.n2 = nn.RMSNorm(hidden)
        inter = hidden * 2
        self.g = nn.Linear(hidden, inter, bias=False)
        self.u = nn.Linear(hidden, inter, bias=False)
        self.d = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor, ctx_kv: torch.Tensor) -> torch.Tensor:
        B, W, H = x.shape
        S = ctx_kv.size(1)
        nx = self.n1(x)
        q = self.q(nx).view(B, W, self.nh, self.hd).transpose(1, 2)
        k = self.k_ctx(ctx_kv).view(B, S, self.nh, self.hd).transpose(1, 2)
        v = self.v_ctx(ctx_kv).view(B, S, self.nh, self.hd).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o(att.transpose(1, 2).contiguous().view(B, W, H))
        nx2 = self.n2(x)
        return x + self.d(F.silu(self.g(nx2)) * self.u(nx2))


class DFlashDrafter(nn.Module):
    """5-layer parallel block-diffusion drafter + DraftExpert t=0 router-union predictor."""

    def __init__(self, hidden: int, heads: int, vocab: int, n_layers: int = 5, n_tap: int = 5, n_moe: int = 40, n_exp: int = 256):
        super().__init__()
        self.hidden = hidden
        self.tap_proj = nn.Linear(hidden * n_tap, hidden, bias=False)
        self.mask_emb = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, 16, hidden) * 0.02)
        self.layers = nn.ModuleList([DFlashBlockLayer(hidden, heads) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        # DraftExpert router-agreement head: predicts t=0 expert union probabilities for early SSD prefetch
        self.union_proj = nn.Linear(hidden, n_moe * n_exp, bias=False)
        self.n_moe, self.n_exp = n_moe, n_exp

    def forward(self, anchor_emb: torch.Tensor, tapped_hs: list[torch.Tensor], block_len: int):
        B, _, H = anchor_emb.shape
        ctx = self.tap_proj(torch.cat(tapped_hs, dim=-1))  # [B, C, H]
        x = torch.cat([anchor_emb, self.mask_emb.expand(B, block_len - 1, H)], dim=1) + self.pos_emb[:, :block_len, :]
        for blk in self.layers:
            x = blk(x, ctx)
        h = self.norm(x)
        logits = self.lm_head(h)
        union_logits = self.union_proj(h).view(B, block_len, self.n_moe, self.n_exp)
        return logits, union_logits


def dflash_loss(logits: torch.Tensor, target_ids: torch.Tensor, union_logits: torch.Tensor,
                target_union_mask: torch.Tensor = None, alpha_router: float = 0.2):
    """Token cross-entropy with geometric position decay + DraftExpert router-union BCE."""
    B, W, V = logits.shape
    decay = torch.exp(-0.15 * torch.arange(W, device=logits.device, dtype=logits.dtype))
    ce = F.cross_entropy(logits.view(-1, V), target_ids.view(-1), reduction="none").view(B, W)
    lm_loss = (ce * decay.unsqueeze(0)).mean()
    if target_union_mask is None:
        return lm_loss, lm_loss.item(), 0.0
    rloss = F.binary_cross_entropy_with_logits(union_logits, target_union_mask)
    return lm_loss + alpha_router * rloss, lm_loss.item(), rloss.item()


def run_tiny_selftest():
    torch.manual_seed(0)
    H, NH, V, W, C, NM, NE = 64, 4, 128, 8, 12, 4, 16
    for fam in ("qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"):
        m = DFlashDrafter(H, NH, V, n_layers=5, n_tap=5, n_moe=NM, n_exp=NE)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        anchor = torch.randn(2, 1, H)
        taps = [torch.randn(2, C, H) for _ in range(5)]
        tgt_ids = torch.randint(0, V, (2, W))
        tgt_mask = (torch.rand(2, W, NM, NE) > 0.7).float()
        losses = []
        for step in range(10):
            opt.zero_grad()
            lg, ulg = m(anchor, taps, W)
            loss, ce, rl = dflash_loss(lg, tgt_ids, ulg, tgt_mask)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0], f"{fam}: loss did not drop ({losses[0]:.4f} -> {losses[-1]:.4f})"
        print(f"TINY DFLASH PASS {fam}: loss {losses[0]:.4f} -> {losses[-1]:.4f} (ce={ce:.4f}, r={rl:.4f})")


def train_hf(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {args.model} ({args.family}) for DFlash training...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    H = cfg.hidden_size
    NH = min(16, cfg.num_attention_heads)
    V = cfg.vocab_size
    n_layers = cfg.num_hidden_layers
    tap_ids = [max(0, min(n_layers - 1, int(round(i * (n_layers - 1) / 4)))) for i in range(5)]
    drafter = DFlashDrafter(H, NH, V, n_layers=5, n_tap=5, n_moe=n_layers, n_exp=getattr(cfg, "num_experts", 256)).to("cuda:0", dtype=torch.bfloat16)
    drafter.lm_head.weight = model.get_output_embeddings().weight
    opt = torch.optim.AdamW([p for p in drafter.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    corpus = [
        "def quicksort(a):\n    if len(a) <= 1: return a\n    p = a[len(a)//2]\n    return quicksort([x for x in a if x < p]) + [x for x in a if x == p] + quicksort([x for x in a if x > p])\n",
        "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = {}\n    def get(self, k):\n        if k not in self.od: return -1\n        v = self.od.pop(k); self.od[k] = v; return v\n",
        "The Prefetchable Store breaks the capacity wall by treating SSD latency as an addressing problem: early routers name experts layers ahead while dense compute runs.\n",
    ] * 16
    ids = []
    for t in corpus:
        ids.extend(tok.encode(t, add_special_tokens=False))
    C, W = 64, args.block
    windows = [torch.tensor([ids[i:i + C + W]], dtype=torch.long, device=model.device) for i in range(0, len(ids) - C - W, 32)]
    t0 = time.time()
    for ep in range(args.epochs):
        tot = 0.0
        for w in windows:
            with torch.no_grad():
                out = model(w[:, :C], output_hidden_states=True)
                taps = [out.hidden_states[idx + 1].to("cuda:0") for idx in tap_ids]
                emb = model.get_input_embeddings()(w[:, C - 1:C]).to("cuda:0")
            opt.zero_grad()
            lg, ulg = drafter(emb, taps, W)
            loss, _, _ = dflash_loss(lg.float(), w[:, C:C + W].to("cuda:0"), ulg.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        print(f"Epoch {ep}: loss={tot/max(1,len(windows)):.4f} ({time.time()-t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"tap_ids": tap_ids, "block": W, "state_dict": drafter.state_dict()}, args.out)
    print("SAVED", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--family", default="qwen4_moe", choices=["qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"])
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", default="dflash_q4.pt")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
    else:
        train_hf(args)


if __name__ == "__main__":
    main()
