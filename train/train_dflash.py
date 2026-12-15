#!/usr/bin/env python3
"""Unified 5-layer DFlash block-diffusion drafter + DraftExpert router-agreement trainer.

Reuses the frozen target model's input embeddings and lm_head (no duplicate H x V head!),
precomputes teacher hidden states & greedy targets in one pass, trains with mini-batches,
evaluates held-out greedy block acceptance tau at W=8, and exports compact DMDF1 binaries.

Usage:
  python train/train_dflash.py --tiny
  python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --out dflash_q4.dmdf1.bin
"""
import argparse, json, os, struct, time
import torch
import torch.nn as nn
import torch.nn.functional as F

DMDF1_MAGIC = b"DMDF1"


class DFlashBlockLayer(nn.Module):
    """Single block-diffusion draft layer with joint [ctx_kv, nx] cross-attention."""

    def __init__(self, hidden: int, heads: int, inter: int):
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
        self.g = nn.Linear(hidden, inter, bias=False)
        self.u = nn.Linear(hidden, inter, bias=False)
        self.d = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor, ctx_kv: torch.Tensor) -> torch.Tensor:
        B, W, H = x.shape
        S = ctx_kv.size(1)
        nx = self.n1(x)
        q = self.q(nx).view(B, W, self.nh, self.hd).transpose(1, 2)
        kv_in = torch.cat([ctx_kv, nx], dim=1)
        k = self.k_ctx(kv_in).view(B, S + W, self.nh, self.hd).transpose(1, 2)
        v = self.v_ctx(kv_in).view(B, S + W, self.nh, self.hd).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o(att.transpose(1, 2).contiguous().view(B, W, H))
        nx2 = self.n2(x)
        return x + self.d(F.silu(self.g(nx2)) * self.u(nx2))


class DFlashDrafter(nn.Module):
    """Compact 5-layer parallel block-diffusion drafter sharing the target lm_head."""

    def __init__(self, hidden: int, heads: int, inter: int = 0, n_layers: int = 5, n_tap: int = 1,
                 n_moe: int = 0, n_exp: int = 0, max_block: int = 16):
        super().__init__()
        if inter <= 0:
            inter = hidden * 2
        self.hidden = hidden
        self.heads = heads
        self.inter = inter
        self.n_layers = n_layers
        self.n_tap = n_tap
        self.n_moe = n_moe
        self.n_exp = n_exp
        self.max_block = max_block
        self.tap_proj = nn.Linear(hidden * n_tap, hidden, bias=False)
        self.mask_emb = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, max_block, hidden) * 0.02)
        self.layers = nn.ModuleList([DFlashBlockLayer(hidden, heads, inter) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(hidden)
        self.union_proj = nn.Linear(hidden, n_moe * n_exp, bias=False) if (n_moe > 0 and n_exp > 0) else None

    def forward_hidden(self, anchor_emb: torch.Tensor, tapped_hs: list[torch.Tensor], block_len: int):
        B, _, H = anchor_emb.shape
        ctx = self.tap_proj(torch.cat(tapped_hs, dim=-1))
        x = torch.cat([anchor_emb, self.mask_emb.expand(B, block_len - 1, H)], dim=1) + self.pos_emb[:, :block_len, :]
        for blk in self.layers:
            x = blk(x, ctx)
        h = self.norm(x)
        union_logits = self.union_proj(h).view(B, block_len, self.n_moe, self.n_exp) if self.union_proj is not None else None
        return h, union_logits

    def forward(self, anchor_emb: torch.Tensor, tapped_hs: list[torch.Tensor], block_len: int, lm_head: nn.Module):
        h, union_logits = self.forward_hidden(anchor_emb, tapped_hs, block_len)
        logits = lm_head(h)
        return logits, union_logits


def export_dmdf1(drafter: DFlashDrafter, tap_ids: list[int], block_len: int, out_path: str, with_union: bool = False):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    flags = 1 if (with_union and drafter.union_proj is not None) else 0
    with open(out_path, "wb") as f:
        f.write(DMDF1_MAGIC)
        f.write(struct.pack("<IIIIIIII", drafter.n_layers, len(tap_ids), drafter.hidden, drafter.heads,
                            drafter.inter, block_len, drafter.n_moe if flags else 0, drafter.n_exp if flags else 0))
        f.write(struct.pack("<I", flags))
        for tid in tap_ids:
            f.write(struct.pack("<i", int(tid)))

        def wf16(t: torch.Tensor):
            f.write(t.detach().to(torch.float16).cpu().contiguous().numpy().tobytes())

        wf16(drafter.tap_proj.weight)
        wf16(drafter.mask_emb)
        wf16(drafter.pos_emb[:, :block_len, :])
        for blk in drafter.layers:
            for t in (blk.n1.weight, blk.q.weight, blk.k_ctx.weight, blk.v_ctx.weight, blk.o.weight,
                      blk.n2.weight, blk.g.weight, blk.u.weight, blk.d.weight):
                wf16(t)
        wf16(drafter.norm.weight)
        if flags:
            wf16(drafter.union_proj.weight)


def load_dmdf1_header(path: str):
    with open(path, "rb") as f:
        magic = f.read(5)
        assert magic == DMDF1_MAGIC, f"bad magic {magic}"
        n_layers, n_tap, hidden, heads, inter, block_len, n_moe, n_exp = struct.unpack("<IIIIIIII", f.read(32))
        (flags,) = struct.unpack("<I", f.read(4))
        tap_ids = list(struct.unpack(f"<{n_tap}i", f.read(4 * n_tap)))
        n_bytes = len(f.read())
    return {
        "n_layers": n_layers, "n_tap": n_tap, "hidden": hidden, "heads": heads,
        "inter": inter, "block_len": block_len, "n_moe": n_moe, "n_exp": n_exp,
        "flags": flags, "tap_ids": tap_ids, "payload_bytes": n_bytes,
    }


def dflash_loss(logits: torch.Tensor, target_ids: torch.Tensor, union_logits: torch.Tensor = None,
                target_union_mask: torch.Tensor = None, alpha_router: float = 0.2):
    B, W, V = logits.shape
    decay = torch.exp(-0.15 * torch.arange(W, device=logits.device, dtype=logits.dtype))
    ce = F.cross_entropy(logits.view(-1, V), target_ids.view(-1), reduction="none").view(B, W)
    lm_loss = (ce * decay.unsqueeze(0)).mean()
    if union_logits is None or target_union_mask is None:
        return lm_loss, lm_loss.item(), 0.0
    rloss = F.binary_cross_entropy_with_logits(union_logits, target_union_mask)
    return lm_loss + alpha_router * rloss, lm_loss.item(), rloss.item()


def run_tiny_selftest():
    torch.manual_seed(0)
    H, NH, I, V, W, C, NM, NE = 64, 4, 128, 128, 8, 12, 4, 16
    for fam in ("qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"):
        m = DFlashDrafter(H, NH, inter=I, n_layers=5, n_tap=1, n_moe=NM, n_exp=NE)
        lm_head = nn.Linear(H, V, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        anchor = torch.randn(2, 1, H)
        taps = [torch.randn(2, C, H)]
        tgt_ids = torch.randint(0, V, (2, W))
        tgt_mask = (torch.rand(2, W, NM, NE) > 0.7).float()
        losses = []
        for _ in range(10):
            opt.zero_grad()
            lg, ulg = m(anchor, taps, W, lm_head)
            loss, ce, rl = dflash_loss(lg, tgt_ids, ulg, tgt_mask)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0], f"{fam}: loss did not drop ({losses[0]:.4f} -> {losses[-1]:.4f})"
        tmp = f"/tmp/tiny_{fam}.dmdf1.bin"
        export_dmdf1(m, [-1], W, tmp, with_union=False)
        hdr = load_dmdf1_header(tmp)
        os.remove(tmp)
        assert hdr["n_layers"] == 5 and hdr["hidden"] == H and hdr["block_len"] == W and hdr["n_tap"] == 1
        print(f"TINY DFLASH PASS {fam}: loss {losses[0]:.4f} -> {losses[-1]:.4f} (ce={ce:.4f}, r={rl:.4f}, hdr={hdr['payload_bytes']}B)")


def build_multidomain_windows(tok, C: int, W: int, n_train: int, n_eval: int, data_pt: str = ""):
    raw_seqs = []
    if data_pt and os.path.exists(data_pt):
        obj = torch.load(data_pt, map_location="cpu")
        def walk(o):
            if isinstance(o, torch.Tensor) and o.dtype in (torch.int32, torch.int64, torch.long):
                if o.dim() == 2:
                    for i in range(o.size(0)): raw_seqs.append(o[i].tolist())
                elif o.dim() == 1:
                    raw_seqs.append(o.tolist())
            elif isinstance(o, dict):
                for v in o.values(): walk(v)
            elif isinstance(o, (list, tuple)):
                if o and isinstance(o[0], int): raw_seqs.append(list(o))
                else:
                    for v in o: walk(v)
        walk(obj)
    snippets = [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n    def put(self, key: int, value: int) -> None:\n        if key in self.cache:\n            self.cache.pop(key)\n        elif len(self.cache) >= self.cap:\n            self.cache.pop(next(iter(self.cache)))\n        self.cache[key] = value\n",
        "template <typename T>\nvoid merge_sorted(const std::vector<T>& a, const std::vector<T>& b, std::vector<T>& out) {\n  out.clear();\n  out.reserve(a.size() + b.size());\n  size_t i = 0, j = 0;\n  while (i < a.size() && j < b.size()) out.push_back(a[i] <= b[j] ? a[i++] : b[j++]);\n  while (i < a.size()) out.push_back(a[i++]);\n  while (j < b.size()) out.push_back(b[j++]);\n}\n",
        "SELECT service_name, COUNT(*) AS requests, AVG(duration_ms) AS avg_ms, MAX(duration_ms) AS p100_ms FROM telemetry_spans WHERE status_code >= 500 GROUP BY service_name ORDER BY requests DESC LIMIT 25;\n",
        "The Prefetchable Store breaks the memory capacity wall by treating storage latency as an addressing problem: early routers predict expert addresses layers ahead while dense resident compute runs, hiding sequential SSD reads underneath computation.\n",
        "In a mixture-of-experts transformer, routing weights concentrate sharply in the top few experts; decoupled softmax renormalization preserves branch gain when omitting low-weight tail picks while a compact resident compensator recovers residual error.\n",
        "import asyncio\nasync def fetch_batch(urls, sem):\n    async def one(u):\n        async with sem:\n            return await http_get(u)\n    return await asyncio.gather(*(one(u) for u in urls))\n",
        "int binary_search(const std::vector<int>& v, int target) {\n  int lo = 0, hi = (int)v.size() - 1;\n  while (lo <= hi) {\n    int mid = lo + (hi - lo) / 2;\n    if (v[mid] == target) return mid;\n    if (v[mid] < target) lo = mid + 1;\n    else hi = mid - 1;\n  }\n  return -1;\n}\n",
    ] * 12
    all_ids = []
    for s in raw_seqs:
        all_ids.extend(s)
    for txt in snippets:
        all_ids.extend(tok.encode(txt, add_special_tokens=False))
    need = C + W + 1
    stride = max(8, W // 2)
    wins = [all_ids[i:i + need] for i in range(0, len(all_ids) - need, stride)]
    eval_w = wins[:n_eval]
    train_w = wins[n_eval:n_eval + n_train]
    if not train_w:
        train_w = wins
    return train_w, eval_w


def precompute_teacher(model, wins, tap_ids, C: int, W: int, batch_size: int = 8):
    """Run frozen target model ONCE over all windows to cache (taps, anchor_emb, tgt_greedy)."""
    taps_list, emb_list, tgt_list = [], [], []
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        for i in range(0, len(wins), batch_size):
            batch = torch.tensor(wins[i:i + batch_size], dtype=torch.long, device=model.device)
            out = model(batch, output_hidden_states=True)
            # out.hidden_states[-1] is ALREADY post-final-norm in HF Transformers
            if len(tap_ids) == 1 and tap_ids[0] == -1:
                t = out.hidden_states[-1][:, :C, :].to("cpu", dtype=torch.float16)
            else:
                t = torch.cat([out.hidden_states[idx + 1][:, :C, :] for idx in tap_ids], dim=-1).to("cpu", dtype=torch.float16)
            e = emb_layer(batch[:, C:C + 1]).to("cpu", dtype=torch.float16)
            # tgt_greedy[:, 0] = greedy token after anchor batch[:, C] (draft #1), ..., tgt_greedy[:, W-1]
            tg = out.logits[:, C:C + W].argmax(dim=-1).to("cpu", dtype=torch.long)
            taps_list.append(t)
            emb_list.append(e)
            tgt_list.append(tg)
    return torch.cat(taps_list, dim=0), torch.cat(emb_list, dim=0), torch.cat(tgt_list, dim=0)


def eval_cached_tau(drafter, lm_w, taps_c, emb_c, tgt_c, W: int):
    drafter.eval()
    acc_total, pos0_ok, n_blk = 0, 0, taps_c.size(0)
    with torch.no_grad():
        for i in range(0, n_blk, 32):
            t = taps_c[i:i + 32].to("cuda:0", dtype=torch.bfloat16)
            e = emb_c[i:i + 32].to("cuda:0", dtype=torch.bfloat16)
            tg = tgt_c[i:i + 32].tolist()
            h, _ = drafter.forward_hidden(e, [t], W)
            pred = F.linear(h, lm_w).argmax(dim=-1).cpu().tolist()
            for row_p, row_t in zip(pred, tg):
                if row_p[0] == row_t[0]:
                    pos0_ok += 1
                kept = 1  # anchor token
                for j in range(W - 1):
                    if row_p[j] == row_t[j]:
                        kept += 1
                    else:
                        break
                acc_total += kept
    return acc_total / max(1, n_blk), pos0_ok / max(1, n_blk)


def train_hf(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {args.model} ({args.family}) for DFlash training...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.family == "inkling2_loop":
        from transformers.models.inkling2_loop import modeling_inkling2_loop as mik
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        model = mik.Inkling2LoopForCausalLM.from_pretrained(
            args.model, config=cfg_full.text_config, dtype=torch.bfloat16, device_map="auto"
        )
    else:
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            max_mem = {i: "44GiB" for i in range(torch.cuda.device_count())}
            max_mem["cpu"] = "180GiB"
        else:
            max_mem = None
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="auto", max_memory=max_mem, trust_remote_code=True, use_kernels=False
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    H = cfg.hidden_size
    NH = min(16, cfg.num_attention_heads)
    inter = args.inter if args.inter > 0 else min(H * 2, 4096)
    n_layers = cfg.num_hidden_layers
    tap_ids = [-1] if args.taps == "final" else [max(0, min(n_layers - 1, int(round(i * (n_layers - 1) / 4)))) for i in range(5)]
    drafter = DFlashDrafter(H, NH, inter=inter, n_layers=5, n_tap=len(tap_ids), n_moe=0, n_exp=0).to("cuda:0", dtype=torch.bfloat16)
    lm_head = model.get_output_embeddings()
    lm_w = lm_head.weight.detach().to("cuda:0", dtype=torch.bfloat16)
    opt = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)

    C, W = 64, args.block
    train_w, eval_w = build_multidomain_windows(tok, C, W, args.train_windows, args.eval_windows, args.data_pt)
    print(f"Precomputing teacher cache: train={len(train_w)} eval={len(eval_w)} H={H} taps={tap_ids}...", flush=True)
    t0 = time.time()
    tr_taps, tr_emb, tr_tgt = precompute_teacher(model, train_w, tap_ids, C, W, batch_size=4)
    ev_taps, ev_emb, ev_tgt = precompute_teacher(model, eval_w, tap_ids, C, W, batch_size=4)
    print(f"Teacher cache ready in {time.time()-t0:.1f}s ({tr_taps.shape})", flush=True)
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    bs = args.batch_size
    steps_per_ep = max(1, (tr_taps.size(0) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_ep))
    t1 = time.time()
    for ep in range(args.epochs):
        drafter.train()
        perm = torch.randperm(tr_taps.size(0))
        tot, nb = 0.0, 0
        for i in range(0, tr_taps.size(0), bs):
            idx = perm[i:i + bs]
            t = tr_taps[idx].to("cuda:0", dtype=torch.bfloat16)
            e = tr_emb[idx].to("cuda:0", dtype=torch.bfloat16)
            tg = tr_tgt[idx].to("cuda:0")
            opt.zero_grad()
            h, _ = drafter.forward_hidden(e, [t], W)
            lg = F.linear(h, lm_w)
            loss, _, _ = dflash_loss(lg.float(), tg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == args.epochs:
            tau, acc0 = eval_cached_tau(drafter, lm_w, ev_taps, ev_emb, ev_tgt, W)
            print(f"Epoch {ep}: loss={tot/nb:.4f} eval_tau={tau:.2f}/{W} acc@0={acc0:.3f} ({time.time()-t1:.1f}s)", flush=True)

    final_tau, final_acc0 = eval_cached_tau(drafter, lm_w, ev_taps, ev_emb, ev_tgt, W)
    export_dmdf1(drafter, tap_ids, W, args.out, with_union=False)
    print(f"EXPORTED DMDF1 {args.out} ({os.path.getsize(args.out)} B) final_tau={final_tau:.2f}/{W} acc@0={final_acc0:.3f}", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"family": args.family, "model": args.model, "hidden": H, "heads": NH, "inter": inter,
                       "block": W, "tap_ids": tap_ids, "final_tau": round(final_tau, 3),
                       "acc0": round(final_acc0, 4), "bytes": os.path.getsize(args.out)}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--family", default="qwen4_moe", choices=["qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"])
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", default="dflash_q4.dmdf1.bin")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--data-pt", default="")
    ap.add_argument("--inter", type=int, default=0)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-windows", type=int, default=512)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--taps", default="final", choices=["final", "5"])
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
    else:
        train_hf(args)


if __name__ == "__main__":
    main()
