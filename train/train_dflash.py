#!/usr/bin/env python3
"""Unified 5-layer DFlash block-diffusion drafter + DraftExpert router-agreement trainer.

Reuses the frozen target model's input embeddings and lm_head (no duplicate H x V head!),
precomputes teacher hidden states & greedy targets in one pass, trains with mini-batches,
evaluates held-out greedy block acceptance tau at W=8, and exports compact DMDF1 binaries.

Usage:
  python train/train_dflash.py --tiny
  python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --out dflash_q4.dmdf1.bin
"""
import argparse, json, os, struct, sys, time
sys.modules.setdefault("fla", None)
import torch
import torch.nn as nn
import torch.nn.functional as F

DMDF1_MAGIC = b"DMDF1"


def _apply_rope(t: torch.Tensor, pos_offset: int) -> torch.Tensor:
    L, hd = t.size(2), t.size(3)
    half = hd // 2
    pos = torch.arange(pos_offset, pos_offset + L, device=t.device, dtype=torch.float32)
    inv = 10000.0 ** (-2.0 * torch.arange(half, device=t.device, dtype=torch.float32) / hd)
    ang = torch.outer(pos, inv)
    c = ang.cos().to(t.dtype).unsqueeze(0).unsqueeze(0)
    s = ang.sin().to(t.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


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
        q = _apply_rope(self.q(nx).view(B, W, self.nh, self.hd).transpose(1, 2), S)
        kv_in = torch.cat([self.n1(ctx_kv), nx], dim=1)
        k = _apply_rope(self.k_ctx(kv_in).view(B, S + W, self.nh, self.hd).transpose(1, 2), 0)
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
        self.pos_emb = nn.Parameter(torch.zeros(1, max_block, hidden))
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
                target_union_mask: torch.Tensor = None, alpha_router: float = 0.2,
                draft_h: torch.Tensor = None, target_h: torch.Tensor = None, alpha_h: float = 0.2,
                topk_ids: torch.Tensor = None, topk_lp: torch.Tensor = None):
    B, W, V = logits.shape
    decay = torch.exp(-torch.arange(W, device=logits.device, dtype=torch.float32) / 3.0)
    ce = F.cross_entropy(logits.view(-1, V), target_ids.view(-1), reduction="none").view(B, W)
    lm_loss = (ce * decay.unsqueeze(0)).mean()
    if topk_ids is not None and topk_lp is not None:
        stu_lp = F.log_softmax(logits.float(), dim=-1).gather(-1, topk_ids)
        tk_p = topk_lp.exp()
        kl = (tk_p * (topk_lp - stu_lp)).sum(dim=-1)
        total = 0.7 * (kl * decay.unsqueeze(0)).mean() + 0.3 * lm_loss
    else:
        total = lm_loss
    if draft_h is not None and target_h is not None:
        total = total + alpha_h * F.smooth_l1_loss(draft_h.float(), target_h.float())
    if union_logits is None or target_union_mask is None:
        return total, lm_loss.item(), 0.0
    rloss = F.binary_cross_entropy_with_logits(union_logits, target_union_mask)
    return total + alpha_router * rloss, lm_loss.item(), rloss.item()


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
        export_dmdf1(m, [-1], W, tmp, with_union=True)
        hdr = load_dmdf1_header(tmp)
        os.remove(tmp)
        assert hdr["n_layers"] == 5 and hdr["hidden"] == H and hdr["block_len"] == W and hdr["n_tap"] == 1
        assert hdr["flags"] == 1 and hdr["n_moe"] == NM and hdr["n_exp"] == NE
        print(f"TINY DFLASH PASS {fam}: loss {losses[0]:.4f} -> {losses[-1]:.4f} (ce={ce:.4f}, r={rl:.4f}, hdr={hdr['payload_bytes']}B)")


def build_multidomain_sequences(tok, seq_len: int, n_train_seqs: int, n_eval_seqs: int, data_pt: str = "", use_wikitext: bool = True):
    import random
    pt_train, pt_eval = [], []
    if data_pt and os.path.exists(data_pt):
        raw_seqs = []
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
        all_ids = [t for s in raw_seqs for t in s]
        seqs = [all_ids[i:i + seq_len] for i in range(0, len(all_ids) - seq_len, seq_len)]
        random.Random(42).shuffle(seqs)
        pt_eval = seqs[:n_eval_seqs]
        pt_train = seqs[n_eval_seqs:n_eval_seqs + n_train_seqs] or seqs
        if not use_wikitext:
            return pt_train, pt_eval

    train_snips = [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n    def put(self, key: int, value: int) -> None:\n        if key in self.cache:\n            self.cache.pop(key)\n        elif len(self.cache) >= self.cap:\n            self.cache.pop(next(iter(self.cache)))\n        self.cache[key] = value\n",
        "template <typename T>\nvoid merge_sorted(const std::vector<T>& a, const std::vector<T>& b, std::vector<T>& out) {\n  out.clear();\n  out.reserve(a.size() + b.size());\n  size_t i = 0, j = 0;\n  while (i < a.size() && j < b.size()) out.push_back(a[i] <= b[j] ? a[i++] : b[j++]);\n  while (i < a.size()) out.push_back(a[i++]);\n  while (j < b.size()) out.push_back(b[j++]);\n}\n",
        "SELECT service_name, COUNT(*) AS requests, AVG(duration_ms) AS avg_ms, MAX(duration_ms) AS p100_ms FROM telemetry_spans WHERE status_code >= 500 GROUP BY service_name ORDER BY requests DESC LIMIT 25;\n",
        "The Prefetchable Store breaks the memory capacity wall by treating storage latency as an addressing problem: early routers predict expert addresses layers ahead while dense resident compute runs, hiding sequential SSD reads underneath computation.\n",
        "import asyncio\nasync def fetch_batch(urls, sem):\n    async def one(u):\n        async with sem:\n            return await http_get(u)\n    return await asyncio.gather(*(one(u) for u in urls))\n",
    ]
    eval_snips = [
        "In a mixture-of-experts transformer, routing weights concentrate sharply in the top few experts; decoupled softmax renormalization preserves branch gain when omitting low-weight tail picks while a compact resident compensator recovers residual error.\n",
        "int binary_search(const std::vector<int>& v, int target) {\n  int lo = 0, hi = (int)v.size() - 1;\n  while (lo <= hi) {\n    int mid = lo + (hi - lo) / 2;\n    if (v[mid] == target) return mid;\n    if (v[mid] < target) lo = mid + 1;\n    else hi = mid - 1;\n  }\n  return -1;\n}\n",
    ]
    tr_ids, ev_ids = [], []
    wikitext_tr_toks, wikitext_ev_toks = 0, 0
    if use_wikitext:
        import sysconfig, zlib
        from datasets import load_dataset
        for cfg_name in ("wikitext-103-raw-v1", "wikitext-2-raw-v1"):
            try:
                for split, dst, cap in (("train", tr_ids, 6_000_000), ("test", ev_ids, 250_000)):
                    ds = load_dataset("Salesforce/wikitext", cfg_name, split=split)
                    txt = "\n\n".join(x for x in ds["text"] if x.strip())
                    dst.extend(tok.encode(txt[:cap], add_special_tokens=False))
                wikitext_tr_toks, wikitext_ev_toks = len(tr_ids), len(ev_ids)
                break
            except Exception as e:
                print(f"WikiText {cfg_name} load failed: {type(e).__name__}: {e}", flush=True)
                tr_ids.clear(); ev_ids.clear()
        if wikitext_tr_toks == 0:
            raise RuntimeError("WikiText failed to load — refusing to train on tiny fallback snippets")
        # Add disjoint FineWeb-Edu stream (train vs eval via hash)
        try:
            fwe_tr, fwe_ev = [], []
            for row in load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True):
                txt = row.get("text") or ""
                if len(txt) < 300:
                    continue
                bucket = zlib.crc32(txt[:128].encode("utf-8", errors="ignore")) % 20
                if bucket == 0 and len(fwe_ev) < 200_000:
                    fwe_ev.extend(tok.encode(txt, add_special_tokens=False))
                elif bucket != 0 and len(fwe_tr) < 4_000_000:
                    fwe_tr.extend(tok.encode(txt, add_special_tokens=False))
                if len(fwe_tr) >= 4_000_000 and len(fwe_ev) >= 200_000:
                    break
            tr_ids.extend(fwe_tr)
            ev_ids.extend(fwe_ev)
            print(f"FineWeb-Edu added: tr_toks={len(fwe_tr)} ev_toks={len(fwe_ev)}", flush=True)
        except Exception as e:
            print(f"FineWeb-Edu stream skipped ({type(e).__name__}: {e})", flush=True)
        # Add disjoint Python stdlib code split
        root = sysconfig.get_paths()["stdlib"]
        py_tr, py_ev = [], []
        for d, _, fs in os.walk(root):
            rel_d = os.path.relpath(d, root)
            if {"site-packages", "test", "tests"} & set(rel_d.split(os.sep)):
                continue
            for fn in sorted(fs):
                if not fn.endswith(".py"):
                    continue
                rel = os.path.join(rel_d, fn)
                dst = py_ev if (zlib.crc32(rel.encode()) % 10 == 0) else py_tr
                if len(dst) > (150_000 if dst is py_ev else 2_500_000):
                    continue
                try:
                    dst.extend(tok.encode(open(os.path.join(root, rel), encoding="utf-8", errors="ignore").read(), add_special_tokens=False))
                except Exception:
                    pass
        tr_ids.extend(py_tr)
        ev_ids.extend(py_ev)
        print(f"Stdlib code added: tr_toks={len(py_tr)} ev_toks={len(py_ev)}", flush=True)
    snip_once = []
    for txt in train_snips:
        snip_once.extend(tok.encode(txt, add_special_tokens=False))
    target_snip_toks = max(len(snip_once) * 2, int(0.05 * max(1, len(tr_ids))))
    reps = max(1, target_snip_toks // max(1, len(snip_once)))
    tr_ids.extend(snip_once * reps)
    for txt in eval_snips:
        ev_ids.extend(tok.encode(txt, add_special_tokens=False))
    train_s = [tr_ids[i:i + seq_len] for i in range(0, len(tr_ids) - seq_len, seq_len)]
    eval_s = [ev_ids[i:i + seq_len] for i in range(0, len(ev_ids) - seq_len, seq_len)]
    random.Random(42).shuffle(train_s)
    random.Random(43).shuffle(eval_s)
    if pt_train:
        half_tr = max(1, n_train_seqs // 2)
        train_s = (pt_train[:half_tr] + train_s[:max(1, n_train_seqs - half_tr)])
        random.Random(44).shuffle(train_s)
    if pt_eval:
        half_ev = max(1, n_eval_seqs // 2)
        eval_s = (pt_eval[:half_ev] + eval_s[:max(1, n_eval_seqs - half_ev)])
    if train_s and len(train_s) < n_train_seqs:
        train_s = (train_s * ((n_train_seqs + len(train_s) - 1) // len(train_s)))[:n_train_seqs]
    else:
        train_s = train_s[:n_train_seqs]
    if eval_s and len(eval_s) < n_eval_seqs:
        eval_s = (eval_s * ((n_eval_seqs + len(eval_s) - 1) // len(eval_s)))[:n_eval_seqs]
    else:
        eval_s = eval_s[:n_eval_seqs]
    print(f"Dataset ready: wikitext_tr_toks={wikitext_tr_toks} wikitext_ev_toks={wikitext_ev_toks} "
          f"pt_tr={len(pt_train)} n_train_seqs={len(train_s)} n_eval_seqs={len(eval_s)}", flush=True)
    return train_s, eval_s


def build_rollout_prompts(tok, wiki_seqs: list[list[int]], n_prompts: int, prompt_len: int, is_eval: bool):
    """Build exact-length prompt prefixes (60% WikiText, 40% code/math/agentic), disjoint train/eval."""
    import random
    if n_prompts <= 0:
        return []
    train_prefixes = [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n",
        "template <typename T>\nvoid merge_sorted(const std::vector<T>& a, const std::vector<T>& b, std::vector<T>& out) {\n",
        "fn dijkstra(adj: &[Vec<(usize, u64)>], src: usize) -> Vec<u64> {\n    let mut dist = vec![u64::MAX; adj.len()];\n",
        "async function fetchWithRetry(url, retries = 3, backoffMs = 200) {\n  for (let i = 0; i < retries; i++) {\n",
        "SELECT service_name, COUNT(*) AS requests, AVG(duration_ms) AS avg_ms FROM telemetry_spans WHERE status_code >= 500 ",
        "Problem: Let f(x) = x^3 - 3x + 1. Find all real roots and determine the local extrema of f(x) on [-2, 2].\nSolution:\n",
        "Question: Explain why speculative decoding with a parallel block drafter preserves the exact target distribution.\nAnswer:\n",
        "Task: Refactor the C++ matrix-vector kernel so that 4-bit and 8-bit quantized weights share one NEON inner loop.\nPlan:\n1.",
        "def topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    indeg = [0] * n\n    adj = [[] for _ in range(n)]\n",
    ]
    eval_prefixes = [
        "int binary_search(const std::vector<int>& v, int target) {\n  int lo = 0, hi = (int)v.size() - 1;\n",
        "def dijkstra_grid(grid: list[list[int]]) -> int:\n    import heapq\n    rows, cols = len(grid), len(grid[0])\n",
        "Problem: Compute the eigenvalues of the 2x2 symmetric matrix [[4, 1], [1, 4]] and verify orthogonality.\nSolution:\n",
        "Question: How does decoupled softmax renormalization prevent gain collapse when tail experts are omitted?\nAnswer:\n",
        "Task: Diagnose why a batched prefill produces 1-ULP logit differences against single-step decoding in int16.\nSteps:\n1.",
    ]
    code_pool = eval_prefixes if is_eval else train_prefixes
    rng = random.Random(101 if is_eval else 99)
    n_wiki = int(round(n_prompts * 0.6))
    prompts = []
    for i in range(n_wiki):
        if wiki_seqs:
            seq = wiki_seqs[i % len(wiki_seqs)]
            off = (i * 17) % max(1, len(seq) - prompt_len)
            p = seq[off:off + prompt_len]
            if len(p) == prompt_len:
                prompts.append(p)
    code_toks = [tok.encode(t, add_special_tokens=False) for t in code_pool]
    filler = tok.encode("\n# Continue implementation step by step:\n", add_special_tokens=False) or [tok.eos_token_id or 0]
    while len(prompts) < n_prompts:
        base = list(code_toks[len(prompts) % len(code_toks)])
        while len(base) < prompt_len:
            base.extend(filler)
        prompts.append(base[:prompt_len])
    rng.shuffle(prompts)
    return prompts[:n_prompts]


def generate_onpolicy_rollouts(model, tok, prompts: list[list[int]], new_tokens: int = 192, batch_size: int = 32):
    """Generate greedy on-policy sequences from the frozen target model."""
    if not prompts:
        return []
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    in_dev = model.get_input_embeddings().weight.device
    if in_dev.type == "meta":
        in_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_seqs = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            inp = torch.tensor(prompts[i:i + batch_size], dtype=torch.long, device=in_dev)
            gen = model.generate(
                inp,
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            out_seqs.extend(gen.cpu().tolist())
            if (i // batch_size) % 4 == 3:
                torch.cuda.empty_cache()
    return out_seqs


def _find_decoder_layers_and_norm(model):
    for root in (model, getattr(model, "model", None), getattr(model, "language_model", None)):
        if root is None:
            continue
        layers = getattr(root, "layers", None)
        norm = getattr(root, "norm", None)
        if layers is not None and norm is not None and hasattr(layers, "__len__"):
            return layers, norm
    return None, None


def _slice_stream0(h: torch.Tensor, hidden_size: int) -> torch.Tensor:
    if h.dim() == 4:
        h = h[:, :, 0, :]
    elif hidden_size > 0 and h.size(-1) > hidden_size:
        h = h[..., :hidden_size]
    return h


def precompute_teacher_seqs(model, seqs, tap_ids, batch_size: int = 2,
                            with_union: bool = False, n_moe: int = 0, n_exp: int = 0,
                            topk: int = 8, soft_k: int = 32, hidden_size: int = 0):
    """Run frozen target model ONCE per sequence using lightweight 5-tap hooks and store [N_seq, SEQ, ...] caches."""
    if not seqs:
        return None, None, None, None, None, None, None
    taps_list, ids_list, tgt_list, th_list, tk_id_list, tk_lp_list, rout_list = [], [], [], [], [], [], []
    rout_dtype = torch.uint8 if n_exp <= 256 else torch.int16
    layers_list, final_norm = _find_decoder_layers_and_norm(model)
    n_layers = len(layers_list) if layers_list is not None else 0
    final_layer_idx = n_layers - 1
    use_final_only = len(tap_ids) == 1 and tap_ids[0] == -1
    max_tap = max([idx for idx in tap_ids if idx >= 0], default=-1)
    can_hook = (layers_list is not None and final_norm is not None and
                (use_final_only or n_layers > max_tap))
    in_dev = model.get_input_embeddings().weight.device
    if in_dev.type == "meta":
        in_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = torch.tensor(seqs[i:i + batch_size], dtype=torch.long, device=in_dev)
            captured = {}
            handles = []
            if can_hook:
                if not use_final_only:
                    for idx in set(tap_ids):
                        if idx < 0 or idx == final_layer_idx:
                            continue
                        def _make_hk(key):
                            def _hk(_m, _inp, out):
                                h = out[0] if isinstance(out, tuple) else out
                                captured[key] = _slice_stream0(h, hidden_size).detach().to("cpu", dtype=torch.float16)
                            return _hk
                        handles.append(layers_list[idx].register_forward_hook(_make_hk(idx)))
                def _norm_hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured["norm"] = h.detach().to("cpu", dtype=torch.float16)
                handles.append(final_norm.register_forward_hook(_norm_hk))
            try:
                kw = {"output_hidden_states": not can_hook, "use_cache": False}
                if with_union:
                    kw["output_router_logits"] = True
                out = model(batch, **kw)
            finally:
                for hdl in handles:
                    hdl.remove()
            if can_hook:
                th_cpu = captured["norm"]
                h_t = hidden_size if hidden_size > 0 else th_cpu.size(-1)
                t_cpu = th_cpu if use_final_only else torch.cat(
                    [th_cpu if (idx < 0 or idx == final_layer_idx) else _slice_stream0(captured[idx], h_t) for idx in tap_ids],
                    dim=-1,
                )
            else:
                th_cpu = out.hidden_states[-1].detach().to("cpu", dtype=torch.float16)
                h_t = hidden_size if hidden_size > 0 else th_cpu.size(-1)
                t_cpu = th_cpu if use_final_only else torch.cat(
                    [th_cpu if (idx < 0 or idx == len(out.hidden_states) - 2)
                     else _slice_stream0(out.hidden_states[idx + 1].detach().to("cpu", dtype=torch.float16), h_t)
                     for idx in tap_ids],
                    dim=-1,
                )
            lg = out.logits
            tk_v, tk_i = lg.float().topk(soft_k, dim=-1)
            taps_list.append(t_cpu)
            ids_list.append(batch.to("cpu", dtype=torch.int32))
            tgt_list.append(lg.argmax(dim=-1).to("cpu", dtype=torch.int32))
            th_list.append(th_cpu)
            tk_id_list.append(tk_i.to("cpu", dtype=torch.int32))
            tk_lp_list.append(F.log_softmax(tk_v, dim=-1).to("cpu", dtype=torch.float16))
            rlogits = getattr(out, "router_logits", None) if (with_union and n_moe > 0 and n_exp > 0) else None
            if rlogits is not None and len(rlogits) >= n_moe:
                bs_cur, seq_l = batch.size(0), batch.size(1)
                rt = torch.empty((bs_cur, seq_l, n_moe, topk), dtype=rout_dtype)
                for L in range(n_moe):
                    rl = rlogits[L]
                    if rl is None:
                        rt[:, :, L, :].zero_()
                        continue
                    if rl.dim() == 2:
                        rl = rl.view(bs_cur, seq_l, n_exp)
                    rt[:, :, L, :] = rl.topk(min(topk, n_exp), dim=-1).indices.cpu().to(rout_dtype)
                rout_list.append(rt)
            del out, lg, tk_v, tk_i, captured
            if (i // batch_size) % 8 == 7:
                torch.cuda.empty_cache()
    rout_seq = torch.cat(rout_list, dim=0) if rout_list else None
    return (torch.cat(taps_list, dim=0), torch.cat(ids_list, dim=0), torch.cat(tgt_list, dim=0),
            torch.cat(th_list, dim=0), torch.cat(tk_id_list, dim=0), torch.cat(tk_lp_list, dim=0), rout_seq)


def _gather_windows(seq_idx, anc_idx, C: int, W: int, taps_seq, ids_seq, tgt_seq,
                    th_seq=None, tk_id_seq=None, tk_lp_seq=None, rout_seq=None, n_exp: int = 0):
    bs = seq_idx.size(0)
    c_off = torch.arange(-C, 0, dtype=torch.long).unsqueeze(0)
    w_off = torch.arange(0, W, dtype=torch.long).unsqueeze(0)
    si_c = seq_idx.unsqueeze(1).expand(bs, C)
    ai_c = anc_idx.unsqueeze(1) + c_off
    si_w = seq_idx.unsqueeze(1).expand(bs, W)
    ai_w = anc_idx.unsqueeze(1) + w_off
    taps = taps_seq[si_c, ai_c]
    anc_ids = ids_seq[seq_idx, anc_idx]
    tgt = tgt_seq[si_w, ai_w].long()
    th = th_seq[si_w, ai_w] if th_seq is not None else None
    tkid = tk_id_seq[si_w, ai_w].long() if tk_id_seq is not None else None
    tklp = tk_lp_seq[si_w, ai_w] if tk_lp_seq is not None else None
    um = None
    if rout_seq is not None and n_exp > 0:
        r_w = rout_seq[si_w, ai_w].long()  # [bs, W, n_moe, topk]
        um = torch.zeros((bs, W, r_w.size(2), n_exp), dtype=torch.float32)
        um.scatter_(-1, r_w, 1.0)
    return taps, anc_ids, tgt, th, tkid, tklp, um


def eval_cached_tau(drafter, lm_w, emb_w, ev_pairs, C: int, W: int, ev_taps, ev_ids, ev_tgt):
    drafter.eval()
    acc_total, pos0_ok, pos1_ok, pos2_ok, n_blk = 0, 0, 0, 0, ev_pairs.size(0)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n_blk, 32):
            p = ev_pairs[i:i + 32]
            t_cpu, aids, tg_cpu, _, _, _, _ = _gather_windows(p[:, 0], p[:, 1], C, W, ev_taps, ev_ids, ev_tgt)
            t = t_cpu.to("cuda:0", dtype=torch.bfloat16)
            e = emb_w[aids.to("cuda:0").long()].unsqueeze(1)
            tg = tg_cpu.tolist()
            h, _ = drafter.forward_hidden(e, [t], W)
            pred = F.linear(h, lm_w).argmax(dim=-1).cpu().tolist()
            for row_p, row_t in zip(pred, tg):
                if row_p[0] == row_t[0]:
                    pos0_ok += 1
                if W > 1 and row_p[1] == row_t[1]:
                    pos1_ok += 1
                if W > 2 and row_p[2] == row_t[2]:
                    pos2_ok += 1
                kept = 1  # anchor token
                for j in range(W - 1):
                    if row_p[j] == row_t[j]:
                        kept += 1
                    else:
                        break
                acc_total += kept
    d = max(1, n_blk)
    return acc_total / d, pos0_ok / d, pos1_ok / d, pos2_ok / d


def _build_qwen4_exp_device_map(tcfg, n_gpu: int):
    """Place Qwen4Exp layers across n_gpu GPUs (with CPU offload if needed), keeping the 102 GB PLE table on CPU."""
    if n_gpu <= 0:
        return "cpu"
    import itertools
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    with torch.device("meta"):
        mm = Qwen4ExpForCausalLM(tcfg)
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    cap = [torch.cuda.get_device_properties(i).total_memory - (3 << 30) for i in range(n_gpu)]
    cap[0] -= 8 << 30
    cap[-1] -= 8 << 30
    nbytes = lambda mod: sum(
        t.numel() * (2 if t.is_floating_point() else t.element_size())
        for n, t in itertools.chain(mod.named_parameters(), mod.named_buffers())
        if not n.endswith("ngram_embedding.weight")
    )
    sizes = [nbytes(layer) for layer in mm.model.layers]
    offload = (sum(sizes) > sum(cap)) or (os.environ.get("OFFLOAD", "0") == "1")
    if offload:
        ple_bytes = sum(s for s, layer in zip(sizes, mm.model.layers) if getattr(layer, "ple", None) is not None)
        cap[0] = max(0, cap[0] - int(1.25 * max(sizes)) - (1 << 30) - ple_bytes)
    share = [sum(sizes) * c / max(1, sum(cap)) for c in cap]
    g, used = 0, 0
    for L, layer in enumerate(mm.model.layers):
        if offload and getattr(layer, "ple", None) is not None:
            dev = 0
        else:
            while g < n_gpu - 1 and (used + sizes[L] > cap[g] or used + sizes[L] / 2 > share[g]):
                g, used = g + 1, 0
            if offload and used + sizes[L] > cap[g]:
                dm[f"model.layers.{L}"] = "cpu"
                continue
            used += sizes[L]
            dev = g
        if getattr(layer, "ple", None) is not None:
            for n, _ in itertools.chain(layer.named_parameters(), layer.named_buffers()):
                if not n.endswith("ngram_embedding.weight"):
                    dm[f"model.layers.{L}.{n}"] = dev
        else:
            dm[f"model.layers.{L}"] = dev
    dm["model.hyper_connection_mixer"] = n_gpu - 1
    dm["lm_head"] = n_gpu - 1
    del mm
    return dm


def train_hf(args):
    if args.family == "qwen4_moe":
        import sys
        sys.modules.setdefault("kernels", None)
        sys.modules.setdefault("fla", None)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {args.model} ({args.family}) for DFlash training...", flush=True)
    if args.family == "qwen4_moe":
        try:
            tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat", trust_remote_code=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
        n_gpu = torch.cuda.device_count()
        if n_gpu > 0:
            with torch.device("meta"):
                mm = Qwen4MoeForCausalLM(tcfg)
            dmap = {"model.embed_tokens": 0, "model.rotary_emb": 0}
            nl = len(mm.model.layers)
            for L, layer in enumerate(mm.model.layers):
                g = min(n_gpu - 1, (L * n_gpu) // nl)
                if getattr(layer, "ple", None) is not None:
                    for n, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
                        if not n.endswith("ngram_embedding.weight"):
                            dmap[f"model.layers.{L}.{n}"] = g
                else:
                    dmap[f"model.layers.{L}"] = g
            dmap["model.hyper_connection_mixer"] = n_gpu - 1
            dmap["lm_head"] = n_gpu - 1
            del mm
        else:
            dmap = "cpu"
        model = Qwen4MoeForCausalLM.from_pretrained(
            args.model, config=tcfg, dtype=torch.bfloat16, device_map=dmap, trust_remote_code=True, use_kernels=False
        )
    elif args.family == "inkling2_loop":
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        from transformers.models.inkling2_loop import modeling_inkling2_loop as mik
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        model = mik.Inkling2LoopForCausalLM.from_pretrained(
            args.model, config=cfg_full.text_config, dtype=torch.bfloat16, device_map="auto", use_kernels=False
        )
    elif args.family == "qwen4_exp":
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        dmap = _build_qwen4_exp_device_map(tcfg, torch.cuda.device_count())
        offload = isinstance(dmap, dict) and ("cpu" in dmap.values())
        if offload:
            import functools
            import accelerate
            import transformers.integrations.accelerate as hf_acc
            hf_acc.dispatch_model = functools.partial(
                accelerate.dispatch_model, preload_module_classes=["Qwen4ExpTextDecoderLayer"]
            )
        model = Qwen4ExpForCausalLM.from_pretrained(
            args.model, config=tcfg, dtype=torch.bfloat16, device_map=dmap,
            experts_implementation="grouped_mm" if torch.cuda.is_available() else "eager",
            use_kernels=False, trust_remote_code=True,
        )
        if offload:
            import accelerate.utils.modeling as acc_modeling
            acc_modeling.clear_device_cache = lambda *a, **k: None
    else:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            ng = torch.cuda.device_count()
            cap = "24GiB" if ng >= 4 else "34GiB"
            max_mem = {i: ("20GiB" if i == 0 and ng >= 4 else cap) for i in range(ng)}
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
    n_exp = 0
    if args.with_union:
        for c_obj in (cfg, model.config):
            for attr in ("num_experts", "num_routed_experts", "num_local_experts", "moe_num_experts"):
                v = getattr(c_obj, attr, 0) or 0
                if v > 0:
                    n_exp = int(v)
                    break
            if n_exp > 0:
                break
    n_moe = n_layers if (args.with_union and n_exp > 0) else 0
    drafter = DFlashDrafter(H, NH, inter=inter, n_layers=args.layers, n_tap=len(tap_ids), n_moe=n_moe, n_exp=n_exp).to("cuda:0")
    with torch.no_grad():
        res_scale = (2.0 * max(1, args.layers)) ** -0.5
        for blk in drafter.layers:
            blk.o.weight.data.mul_(res_scale)
            blk.d.weight.data.mul_(res_scale)
    def _materialize_weight(mod, name="weight"):
        p = getattr(mod, name)
        if getattr(p, "is_meta", False) and hasattr(mod, "_hf_hook") and getattr(mod._hf_hook, "weights_map", None) is not None:
            return mod._hf_hook.weights_map[name]
        return p

    with torch.no_grad():
        base_m = getattr(model, "model", model)
        if hasattr(base_m, "norm") and hasattr(base_m.norm, "weight") and base_m.norm.weight.shape == drafter.norm.weight.shape:
            nw = _materialize_weight(base_m.norm, "weight").detach().float()
            if nw.mean().item() < 0.5:
                nw = 1.0 + nw
            drafter.norm.weight.data.copy_(nw.to("cuda:0", dtype=torch.float32))
    lm_head = model.get_output_embeddings()
    lm_w = _materialize_weight(lm_head, "weight").detach().to("cuda:0", dtype=torch.bfloat16)
    emb_w = _materialize_weight(model.get_input_embeddings(), "weight").detach().to("cuda:0", dtype=torch.bfloat16)
    opt = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)

    C, W, SEQ = 64, args.block, 512
    n_tr_seqs = args.train_seqs if args.train_seqs > 0 else max(64, (args.train_windows + 15) // 16)
    n_ev_seqs = args.eval_seqs if args.eval_seqs > 0 else max(8, (args.eval_windows + 3) // 4)
    train_s, eval_s = build_multidomain_sequences(tok, SEQ, n_tr_seqs, n_ev_seqs, args.data_pt, args.wikitext)
    tr_prompts = build_rollout_prompts(tok, train_s, args.rollout_seqs, args.rollout_prompt_len, is_eval=False)
    ev_prompts = build_rollout_prompts(tok, eval_s, args.eval_rollout_seqs, args.rollout_prompt_len, is_eval=True)
    t_gen0 = time.time()
    roll_tr_s = generate_onpolicy_rollouts(model, tok, tr_prompts, new_tokens=args.rollout_new_tokens, batch_size=args.gen_batch)
    roll_ev_s = generate_onpolicy_rollouts(model, tok, ev_prompts, new_tokens=args.rollout_new_tokens, batch_size=args.gen_batch)
    print(f"On-policy rollouts ready in {time.time()-t_gen0:.1f}s: train={len(roll_tr_s)} eval={len(roll_ev_s)} "
          f"(len={len(roll_tr_s[0]) if roll_tr_s else 0})", flush=True)
    print(f"Precomputing teacher cache: roll_tr={len(roll_tr_s)} wiki_tr={len(train_s)} roll_ev={len(roll_ev_s)} "
          f"wiki_ev={len(eval_s)} H={H} L={args.layers} taps={tap_ids} union={n_moe}x{n_exp}...", flush=True)
    t0 = time.time()
    topk_u = getattr(cfg, "num_experts_per_tok", 8)
    pb = max(1, args.precompute_batch_size)
    tr_wiki = precompute_teacher_seqs(model, train_s, tap_ids, batch_size=pb, with_union=args.with_union,
                                      n_moe=n_moe, n_exp=n_exp, topk=topk_u, soft_k=32, hidden_size=H)
    ev_wiki = precompute_teacher_seqs(model, eval_s, tap_ids, batch_size=pb, with_union=False, soft_k=32, hidden_size=H)
    tr_roll = precompute_teacher_seqs(model, roll_tr_s, tap_ids, batch_size=pb, with_union=args.with_union,
                                      n_moe=n_moe, n_exp=n_exp, topk=topk_u, soft_k=32, hidden_size=H)
    ev_roll = precompute_teacher_seqs(model, roll_ev_s, tap_ids, batch_size=pb, with_union=False, soft_k=32, hidden_size=H)
    tr_taps, tr_ids, tr_tgt, tr_th, tr_tkid, tr_tklp, tr_rout = tr_wiki
    ev_taps, ev_ids, ev_tgt, ev_th, _, _, _ = ev_wiki
    print(f"Teacher cache ready in {time.time()-t0:.1f}s (wiki={tr_taps.shape}, roll={tr_roll[0].shape if tr_roll[0] is not None else None})", flush=True)
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    with torch.no_grad():
        th_lg = F.linear(ev_th[:2, :32].to("cuda:0", dtype=torch.bfloat16), lm_w).argmax(-1).cpu()
        match = float((th_lg == ev_tgt[:2, :32]).float().mean().item())
        print(f"Teacher head sanity check: lm_head(th)==tgt match={match:.4f}", flush=True)
        sub = (tr_roll[0] if tr_roll[0] is not None else tr_taps)[:min(64, tr_taps.size(0))].float()
        drafter.tap_proj.weight.data.zero_()
        eye = torch.eye(H, device="cuda:0", dtype=torch.float32)
        n_tap = len(tap_ids)
        rms_list = []
        for ti in range(n_tap):
            sl = sub[:, :, ti * H:(ti + 1) * H]
            rms = float(sl.pow(2).mean().sqrt().item())
            rms_list.append(rms)
            scale = (1.0 if n_tap == 1 else (0.8 if ti == n_tap - 1 else 0.05)) / max(rms, 1e-3)
            drafter.tap_proj.weight.data[:, ti * H:(ti + 1) * H].copy_(eye * scale)
        print(f"RMS-balanced tap_proj init: rms={[round(r, 4) for r in rms_list]}", flush=True)

    g_ev = torch.Generator().manual_seed(1234)
    ev_n = 256
    ev_wiki_pairs = torch.stack([
        torch.randint(0, ev_taps.size(0), (ev_n,), generator=g_ev),
        torch.randint(C, SEQ - W + 1, (ev_n,), generator=g_ev),
    ], dim=1)
    has_roll_ev = ev_roll[0] is not None and ev_roll[0].size(1) > C + W
    if has_roll_ev:
        r_seq_len = ev_roll[0].size(1)
        ev_roll_pairs = torch.stack([
            torch.randint(0, ev_roll[0].size(0), (ev_n,), generator=g_ev),
            torch.randint(max(C, args.rollout_prompt_len), r_seq_len - W + 1, (ev_n,), generator=g_ev),
        ], dim=1)
    else:
        ev_roll_pairs = ev_wiki_pairs

    total_steps = args.steps if args.steps > 0 else max(500, args.epochs * max(1, (len(train_s) * 16) // args.batch_size))
    warmup_steps = max(100, int(0.04 * total_steps))
    min_lr_ratio = 2e-5 / max(args.lr, 1e-6)
    def lr_lambda(st):
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        import math
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    bs = args.batch_size
    has_roll_tr = tr_roll[0] is not None and tr_roll[0].size(1) > C + W
    tr_roll_seq_len = tr_roll[0].size(1) if has_roll_tr else SEQ
    tr_roll_lo = max(C, args.rollout_prompt_len)
    t1 = time.time()
    running_loss = 0.0
    best_tau = -1.0
    best_state = None
    for step in range(1, total_steps + 1):
        drafter.train()
        use_roll = has_roll_tr and (step % 4 != 0)
        src = tr_roll if use_roll else tr_wiki
        s_taps, s_ids, s_tgt, s_th, s_tkid, s_tklp, s_rout = src
        si = torch.randint(0, s_taps.size(0), (bs,))
        ai = torch.randint(tr_roll_lo if use_roll else C, (tr_roll_seq_len if use_roll else SEQ) - W + 1, (bs,))
        t_cpu, aids, tg_cpu, th_cpu, tkid_cpu, tklp_cpu, um_cpu = _gather_windows(
            si, ai, C, W, s_taps, s_ids, s_tgt, s_th, s_tkid, s_tklp, s_rout, n_exp)
        t = t_cpu.to("cuda:0", dtype=torch.bfloat16)
        e = emb_w[aids.to("cuda:0").long()].unsqueeze(1)
        tg = tg_cpu.to("cuda:0")
        tkid = tkid_cpu.to("cuda:0")
        tklp = tklp_cpu.to("cuda:0", dtype=torch.float32)
        um = um_cpu.to("cuda:0") if um_cpu is not None else None
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, ulg = drafter.forward_hidden(e, [t], W)
            lg = F.linear(h, lm_w)
        loss, _, _ = dflash_loss(lg.float(), tg, union_logits=ulg.float() if ulg is not None else None,
                                 target_union_mask=um, alpha_router=0.1, draft_h=None, target_h=None,
                                 alpha_h=0.0, topk_ids=tkid, topk_lp=tklp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += loss.item()
        if step % 500 == 0 or step == total_steps:
            tr_acc0 = float((lg[:, 0].argmax(-1) == tg[:, 0]).float().mean().item())
            if has_roll_ev:
                tau, acc0, acc1, acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_roll_pairs, C, W, ev_roll[0], ev_roll[1], ev_roll[2])
                _, wiki_acc0, _, _ = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
            else:
                tau, acc0, acc1, acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
                wiki_acc0 = acc0
            if tau >= best_tau:
                best_tau = tau
                best_state = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
            avg_l = running_loss / (500 if step % 500 == 0 else (step % 500))
            running_loss = 0.0
            print(f"Step {step}/{total_steps}: loss={avg_l:.4f} train_acc@0={tr_acc0:.3f} eval_tau={tau:.2f}/{W} "
                  f"acc@0={acc0:.3f} acc@1={acc1:.3f} acc@2={acc2:.3f} wiki_acc@0={wiki_acc0:.3f} ({time.time()-t1:.1f}s)", flush=True)

    if best_state is not None:
        drafter.load_state_dict({k: v.to("cuda:0") for k, v in best_state.items()})
        print(f"Restored best eval_tau={best_tau:.2f}/{W} checkpoint for export", flush=True)

    if has_roll_ev:
        final_tau, final_acc0, final_acc1, final_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_roll_pairs, C, W, ev_roll[0], ev_roll[1], ev_roll[2])
        _, final_wiki_acc0, _, _ = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
    else:
        final_tau, final_acc0, final_acc1, final_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
        final_wiki_acc0 = final_acc0
    export_dmdf1(drafter, tap_ids, W, args.out, with_union=args.with_union)
    print(f"EXPORTED DMDF1 {args.out} ({os.path.getsize(args.out)} B) final_tau={final_tau:.2f}/{W} "
          f"acc@0={final_acc0:.3f} acc@1={final_acc1:.3f} acc@2={final_acc2:.3f} wiki_acc@0={final_wiki_acc0:.3f}", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"family": args.family, "model": args.model, "hidden": H, "heads": NH, "inter": inter,
                       "layers": args.layers, "block": W, "tap_ids": tap_ids, "with_union": bool(args.with_union and n_moe > 0),
                       "n_moe": n_moe, "n_exp": n_exp, "final_tau": round(final_tau, 3),
                       "acc0": round(final_acc0, 4), "acc1": round(final_acc1, 4), "acc2": round(final_acc2, 4),
                       "bytes": os.path.getsize(args.out)}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--family", default="qwen4_moe", choices=["qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"])
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", default="dflash_q4.dmdf1.bin")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--data-pt", default="")
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--with-union", action="store_true")
    ap.add_argument("--no-wikitext", dest="wikitext", action="store_false")
    ap.set_defaults(wikitext=True)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--train-seqs", type=int, default=512)
    ap.add_argument("--eval-seqs", type=int, default=64)
    ap.add_argument("--rollout-seqs", type=int, default=384)
    ap.add_argument("--eval-rollout-seqs", type=int, default=64)
    ap.add_argument("--rollout-prompt-len", type=int, default=64)
    ap.add_argument("--rollout-new-tokens", type=int, default=192)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--precompute-batch-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--train-windows", type=int, default=0)
    ap.add_argument("--eval-windows", type=int, default=0)
    ap.add_argument("--taps", default="5", choices=["final", "5"])
    ap.add_argument("--lr", type=float, default=8e-4)
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
    else:
        train_hf(args)


if __name__ == "__main__":
    main()
