#!/usr/bin/env python3
"""Unified 5-layer DFlash block-diffusion drafter + DraftExpert router-agreement trainer.

Reuses the frozen target model's input embeddings and lm_head (no duplicate H x V head!),
precomputes teacher hidden states & greedy targets in one pass, trains with mini-batches,
evaluates held-out greedy block acceptance tau at W=8, and exports compact DMDF1 binaries.

Usage:
  python train/train_dflash.py --tiny
  python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --out dflash_q4.dmdf1.bin
"""
from __future__ import annotations
import argparse, datetime, json, os, signal, struct, sys, time
sys.modules.setdefault("fla", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import common_hf as chf  # noqa: E402

DMDF1_MAGIC = b"DMDF1"
GOT_SIGTERM = False


def _on_sigterm(_signum, _frame):
    global GOT_SIGTERM
    GOT_SIGTERM = True
    print("[dflash] SIGTERM received; will checkpoint and exit cleanly", flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)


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


def _rms_norm(mod: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    y = F.rms_norm(x.float(), mod.normalized_shape, mod.weight.float(), mod.eps)
    return y.to(x.dtype)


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
        nx = _rms_norm(self.n1, x)
        q = _apply_rope(self.q(nx).view(B, W, self.nh, self.hd).transpose(1, 2), S)
        kv_in = torch.cat([_rms_norm(self.n1, ctx_kv), nx], dim=1)
        k = _apply_rope(self.k_ctx(kv_in).view(B, S + W, self.nh, self.hd).transpose(1, 2), 0)
        v = self.v_ctx(kv_in).view(B, S + W, self.nh, self.hd).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o(att.transpose(1, 2).contiguous().view(B, W, H))
        nx2 = _rms_norm(self.n2, x)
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
        h = _rms_norm(self.norm, x)
        union_logits = self.union_proj(h).view(B, block_len, self.n_moe, self.n_exp) if self.union_proj is not None else None
        return h, union_logits

    def forward(self, anchor_emb: torch.Tensor, tapped_hs: list[torch.Tensor], block_len: int, lm_head: nn.Module = None):
        h, union_logits = self.forward_hidden(anchor_emb, tapped_hs, block_len)
        if lm_head is None:
            return h, union_logits
        logits = lm_head(h)
        return logits, union_logits


def export_dmdf1(drafter: DFlashDrafter, tap_ids: list[int], block_len: int, out_path: str, with_union: bool = False,
                 shortlist_ids: list[int] | None = None):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    has_union = bool(with_union and drafter.union_proj is not None)
    has_shortlist = bool(shortlist_ids)
    flags = (1 if has_union else 0) | (4 if has_shortlist else 0)
    with open(out_path, "wb") as f:
        f.write(DMDF1_MAGIC)
        f.write(struct.pack("<IIIIIIII", drafter.n_layers, len(tap_ids), drafter.hidden, drafter.heads,
                            drafter.inter, block_len, drafter.n_moe if has_union else 0, drafter.n_exp if has_union else 0))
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
        if has_union:
            wf16(drafter.union_proj.weight)
        if has_shortlist:
            f.write(struct.pack("<I", len(shortlist_ids)))
            f.write(struct.pack(f"<{len(shortlist_ids)}I", *[int(x) for x in shortlist_ids]))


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
                topk_ids: torch.Tensor = None, topk_lp: torch.Tensor = None,
                pos_mask: torch.Tensor = None):
    B, W, V = logits.shape
    decay = torch.exp(-torch.arange(W, device=logits.device, dtype=torch.float32) / 3.0).unsqueeze(0)
    w = decay * pos_mask if pos_mask is not None else decay.expand(B, W)
    w_sum = w.sum().clamp_min(1e-6)
    ce = F.cross_entropy(logits.view(-1, V), target_ids.view(-1), reduction="none").view(B, W)
    lm_loss = (ce * w).sum() / w_sum
    if topk_ids is not None and topk_lp is not None:
        stu_lp = F.log_softmax(logits.float(), dim=-1).gather(-1, topk_ids)
        tk_p = topk_lp.exp()
        kl = (tk_p * (topk_lp - stu_lp)).sum(dim=-1)
        total = 0.7 * ((kl * w).sum() / w_sum) + 0.3 * lm_loss
    else:
        total = lm_loss
    if draft_h is not None and target_h is not None:
        h_err = F.smooth_l1_loss(draft_h.float(), target_h.float(), reduction="none").mean(dim=-1)
        total = total + alpha_h * ((h_err * w).sum() / w_sum)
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


def _format_chat_prompt(tok, user_msg: str, sys_msg: str = "You are a helpful, concise assistant.") -> list[int]:
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return tok.encode(txt, add_special_tokens=False)
        except Exception:
            pass
    return tok.encode(f"System: {sys_msg}\nUser: {user_msg}\nAssistant:\n", add_special_tokens=False)


def build_rollout_prompts(tok, wiki_seqs: list[list[int]], n_prompts: int, prompt_len: int, is_eval: bool):
    """Build 100% unique, non-repeating prompts across chat/instruct + wiki/web/code (zero string tiling)."""
    import random
    if n_prompts <= 0:
        return []
    rng = random.Random(101 if is_eval else 99)
    n_chat_target = int(round(n_prompts * 0.4))
    chat_prompts: list[list[int]] = []

    try:
        from datasets import load_dataset
        split = "test_sft" if is_eval else "train_sft"
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            if not msgs:
                continue
            user_text = str(msgs[0].get("content", "")).strip()
            if len(user_text) < 40:
                continue
            ids = _format_chat_prompt(tok, user_text)
            if len(ids) >= prompt_len:
                chat_prompts.append(ids[-prompt_len:])
                if len(chat_prompts) >= n_chat_target:
                    break
    except Exception:
        pass

    if len(chat_prompts) < n_chat_target:
        fallback_pool = [
            ("Explain in clear detail how speculative decoding with a parallel block drafter preserves the exact "
             "output distribution of the target language model while amortizing memory bandwidth across verification steps."),
            ("Write a clean Python class implementing an LRU cache with O(1) get and put operations using an intrusive "
             "doubly linked list and a hash map, including full type hints and edge-case handling for capacity zero."),
            ("Compare B-trees and LSM-trees for write-heavy storage engines. Discuss write amplification, read "
             "amplification, space amplification, compaction strategies, and how NVMe SSD parallelism affects each."),
            ("Derive the time and space complexity of Dijkstra's shortest path algorithm using a binary heap versus "
             "a Fibonacci heap, and explain why binary heaps often win in practice on modern CPU caches."),
            ("Write a C++20 thread pool with a bounded work-stealing queue, graceful shutdown via std::stop_token, "
             "and exception propagation through std::future without busy-waiting."),
            ("Summarize the physical causes of Rayleigh scattering in Earth's atmosphere, why the sky appears blue "
             "at midday yet red at sunset, and give two everyday optical examples of the same phenomenon."),
            ("Design a PostgreSQL schema for a multi-tenant event ingestion pipeline handling 50,000 events per second "
             "with time-based partitioning, idempotency keys, and efficient retention pruning."),
            ("Explain how rotary position embeddings (RoPE) encode relative token distances in attention dot products, "
             "and why scaling the base frequency theta extends effective context length."),
        ] if not is_eval else [
            ("Write a C++ binary search function for a sorted vector of integers that returns the lower bound index, "
             "explain all loop invariants carefully, and trace an example with duplicate elements."),
            ("Explain why decoupled softmax renormalization prevents branch gain collapse when low-weight experts "
             "are omitted in Mixture-of-Experts routing, and contrast it with standard top-k renormalization."),
            ("Describe how a lock-free single-producer single-consumer ring buffer uses acquire-release memory ordering "
             "to avoid data races on ARM64 without issuing full sequential-consistency barriers."),
            ("Solve the following problem step by step: find all real eigenvalues and orthogonal eigenvectors of the "
             "3x3 symmetric tridiagonal matrix with 4 on the main diagonal and 1 on the subdiagonals."),
        ]
        for msg in fallback_pool:
            if len(chat_prompts) >= n_chat_target:
                break
            ids = _format_chat_prompt(tok, msg)
            if len(ids) >= prompt_len:
                chat_prompts.append(ids[-prompt_len:])

    prompts = list(chat_prompts)
    if wiki_seqs:
        idx = 0
        while len(prompts) < n_prompts and idx < len(wiki_seqs) * 4:
            seq = wiki_seqs[idx % len(wiki_seqs)]
            stride = (idx // len(wiki_seqs)) * prompt_len
            off = ((idx * 17) + stride) % max(1, len(seq) - prompt_len)
            p = seq[off:off + prompt_len]
            if len(p) == prompt_len:
                prompts.append(p)
            idx += 1
    rng.shuffle(prompts)
    return prompts[:n_prompts]


def _ngram_unique_ratio(seq: list[int], n: int = 4) -> float:
    if len(seq) < n:
        return 1.0
    grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def generate_onpolicy_rollouts(model, tok, prompts: list[list[int]], new_tokens: int = 192, batch_size: int = 32):
    """Generate greedy on-policy sequences from the frozen target model, filtering degenerate repetition."""
    if not prompts:
        return []
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    in_dev = model.get_input_embeddings().weight.device
    if in_dev.type == "meta":
        in_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prompt_len = len(prompts[0])
    raw_seqs = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            inp = torch.tensor(prompts[i:i + batch_size], dtype=torch.long, device=in_dev)
            attn = torch.ones_like(inp)
            gen = model.generate(
                inp,
                attention_mask=attn,
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            raw_seqs.extend(gen.cpu().tolist())
            if (i // batch_size) % 4 == 3:
                torch.cuda.empty_cache()
    out_seqs = [s for s in raw_seqs if _ngram_unique_ratio(s[prompt_len:], 4) >= 0.55]
    if not out_seqs:
        out_seqs = raw_seqs
    print(f"Rollouts repetition filter: kept {len(out_seqs)}/{len(raw_seqs)} (unique_4gram >= 0.55)", flush=True)
    for k in range(min(2, len(out_seqs))):
        print(f"  Sample rollout {k}: {tok.decode(out_seqs[k][:96])!r}", flush=True)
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
                                captured[key] = _slice_stream0(h, hidden_size).detach().to("cpu", dtype=torch.bfloat16)
                            return _hk
                        handles.append(layers_list[idx].register_forward_hook(_make_hk(idx)))
                def _norm_hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured["norm"] = h.detach().to("cpu", dtype=torch.bfloat16)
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
                th_cpu = out.hidden_states[-1].detach().to("cpu", dtype=torch.bfloat16)
                h_t = hidden_size if hidden_size > 0 else th_cpu.size(-1)
                t_cpu = th_cpu if use_final_only else torch.cat(
                    [th_cpu if (idx < 0 or idx == len(out.hidden_states) - 2)
                     else _slice_stream0(out.hidden_states[idx + 1].detach().to("cpu", dtype=torch.bfloat16), h_t)
                     for idx in tap_ids],
                    dim=-1,
                )
            th_cpu = torch.nan_to_num(th_cpu, nan=0.0)
            t_cpu = torch.nan_to_num(t_cpu, nan=0.0)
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
    ids_w = ids_seq[si_w, ai_w].long()
    onpolicy_mask = torch.ones((bs, W), dtype=torch.float32)
    if W > 1:
        onpolicy_mask[:, 1:] = (ids_w[:, 1:] == tgt[:, :-1]).float().cumprod(dim=1)
    return taps, anc_ids, tgt, th, tkid, tklp, um, onpolicy_mask


def eval_cached_tau(drafter, lm_w, emb_w, ev_pairs, C: int, W: int, ev_taps, ev_ids, ev_tgt):
    drafter.eval()
    dev = lm_w.device
    acc_total, pos0_ok, pos1_ok, pos2_ok, n_blk = 0, 0, 0, 0, ev_pairs.size(0)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n_blk, 32):
            p = ev_pairs[i:i + 32]
            t_cpu, aids, tg_cpu, _, _, _, _, _ = _gather_windows(p[:, 0], p[:, 1], C, W, ev_taps, ev_ids, ev_tgt)
            t = t_cpu.to(dev, dtype=torch.bfloat16)
            e = emb_w[aids.to(dev).long()].unsqueeze(1)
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


class _DeepSeekDFlashTeacher(nn.Module):
    """Adapts DeepSeekV41Bundle to the HF teacher interface used by train_dflash.py."""

    def __init__(self, bundle):
        super().__init__()
        self._bundle = bundle
        self.layers = bundle.model.layers
        self.norm = bundle.model.norm
        raw = bundle.raw_cfg
        self.config = type(
            "DSCfg",
            (),
            {
                "hidden_size": int(raw["dim"]),
                "num_attention_heads": int(raw.get("n_heads", 32)),
                "num_hidden_layers": int(raw["n_layers"]),
                "num_experts": int(raw.get("n_routed_experts", 384)),
                "num_experts_per_tok": int(raw.get("n_activated_experts", 6)),
            },
        )()

    def get_input_embeddings(self):
        return self._bundle.model.embed

    def get_output_embeddings(self):
        return self._bundle.model.head

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, **kwargs):
        h = self._bundle.forward_backbone(input_ids, return_logits=True)
        head_w = self._bundle.model.head.weight
        logits = F.linear(h.to(head_w.dtype), head_w)
        return type("DSOut", (), {"logits": logits, "hidden_states": None, "router_logits": None})()

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 192, **kwargs):
        cur = input_ids
        prompt_len = cur.size(1)
        head_w = self._bundle.model.head.weight
        h = self._bundle.forward_backbone(cur, return_logits=True, start_pos=0)
        nxt = F.linear(h[:, -1:, :].to(head_w.dtype), head_w).argmax(dim=-1).to(cur.device)
        cur = torch.cat([cur, nxt], dim=1)
        for t in range(1, max_new_tokens):
            h = self._bundle.forward_backbone(nxt, return_logits=True, start_pos=prompt_len + t - 1)
            nxt = F.linear(h[:, -1:, :].to(head_w.dtype), head_w).argmax(dim=-1).to(cur.device)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def train_hf(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = 0
    gpr = max(1, int(args.gpus_per_rank))
    base_gpu = local_rank * gpr
    if world > 1:
        torch.cuda.set_device(base_gpu)
        dev = torch.device(f"cuda:{base_gpu}")
        try:
            dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=90), device_id=dev)
        except TypeError:
            dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=90))
        rank = dist.get_rank()
    else:
        if args.family == "deepseek_v41" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            dev = torch.device("cuda:1")
        else:
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    if rank == 0:
        print(f"Loading {args.model} ({args.family}) for DFlash training (world={world}, gpr={gpr}, dev={dev})...", flush=True)
    if args.family == "deepseek_v41":
        bundle = chf.load_deepseek_v41(
            args.model,
            batch_size=max(args.precompute_batch_size, args.gen_batch, 1),
            seq_len=512,
            prepare_fast_experts=False,
            return_bundle=True,
        )
        tok = bundle.tok
        model = _DeepSeekDFlashTeacher(bundle)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
    else:
        tok, model = chf.load_hf_model_and_tok(
            args.family,
            args.model,
            use_kernels=False,
            n_gpu_override=gpr if world > 1 else None,
            gpu_offset=base_gpu if world > 1 else 0,
        )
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
    drafter = DFlashDrafter(H, NH, inter=inter, n_layers=args.layers, n_tap=len(tap_ids), n_moe=n_moe, n_exp=n_exp).to(dev)
    with torch.no_grad():
        res_scale = (2.0 * max(1, args.layers)) ** -0.5
        for blk in drafter.layers:
            blk.o.weight.data.mul_(res_scale)
            blk.d.weight.data.mul_(res_scale)

    has_base_norm = False
    with torch.no_grad():
        base_m = getattr(model, "model", model)
        if hasattr(base_m, "norm") and hasattr(base_m.norm, "weight") and base_m.norm.weight.shape == drafter.norm.weight.shape:
            nw = chf.read_weight(base_m.norm, "weight").float()
            if nw.mean().item() < 0.5:
                nw = 1.0 + nw
            drafter.norm.weight.data.copy_(nw.to(dev, dtype=torch.float32))
            has_base_norm = True
    lm_head = model.get_output_embeddings()
    lm_w = chf.read_weight(lm_head, "weight").to(dev, dtype=torch.bfloat16)
    emb_w = chf.read_weight(model.get_input_embeddings(), "weight").to(dev, dtype=torch.bfloat16)
    decay_params = [p for n, p in drafter.named_parameters() if p.ndim >= 2 and "emb" not in n]
    no_decay_params = [p for n, p in drafter.named_parameters() if p.ndim < 2 or "emb" in n]
    opt_groups = [
        {"params": decay_params, "weight_decay": 0.01},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    try:
        opt = torch.optim.AdamW(opt_groups, lr=args.lr, fused=(dev.type == "cuda"))
    except TypeError:
        opt = torch.optim.AdamW(opt_groups, lr=args.lr)

    C, W, SEQ = 64, args.block, 512
    online_mode = args.online_tokens > 0
    tr_all_online = None
    online_counts = torch.zeros(lm_w.size(0), dtype=torch.long)
    if online_mode:
        data_dir = args.data_dir or os.path.join(os.path.dirname(args.out) or ".", f"dflash_data_{args.family}")
        if world > 1:
            if rank == 0:
                evals_dict, tr_all_online, _ = chf.build_multidomain_corpus(
                    tok, args.family, data_dir=data_dir, seq_len=SEQ, train_tokens=args.online_tokens, n_held=16, seed=42
                )
            dist.barrier()
            if rank != 0:
                evals_dict, tr_all_online, _ = chf.build_multidomain_corpus(
                    tok, args.family, data_dir=data_dir, seq_len=SEQ, train_tokens=args.online_tokens, n_held=16, seed=42,
                    readonly_data_dir=True,
                )
        else:
            evals_dict, tr_all_online, _ = chf.build_multidomain_corpus(
                tok, args.family, data_dir=data_dir, seq_len=SEQ, train_tokens=args.online_tokens, n_held=16, seed=42
            )
        flat_all = tr_all_online.reshape(-1).long()
        online_counts += torch.bincount(flat_all[flat_all < lm_w.size(0)], minlength=lm_w.size(0))
        eval_s = []
        for p_name, p_ten in evals_dict.items():
            for row in p_ten[:16].tolist():
                eval_s.append([int(x) for x in row])
        train_s = [list(map(int, r)) for r in tr_all_online[:min(64, len(tr_all_online))].tolist()]
        prompt_pool = [list(map(int, r)) for r in tr_all_online[:min(max(64, args.rollout_seqs), len(tr_all_online))].tolist()]
        if world > 1:
            tr_all_online = tr_all_online[rank::world]
        if rank == 0:
            print(f"Online 5-domain corpus ready: rank_windows={len(tr_all_online)} ({len(tr_all_online)*SEQ*world:,} total tokens), eval_seqs={len(eval_s)}", flush=True)
    else:
        n_tr_seqs = args.train_seqs if args.train_seqs > 0 else max(64, (args.train_windows + 15) // 16)
        n_ev_seqs = args.eval_seqs if args.eval_seqs > 0 else max(8, (args.eval_windows + 3) // 4)
        train_s, eval_s = build_multidomain_sequences(tok, SEQ, n_tr_seqs, n_ev_seqs, args.data_pt, args.wikitext)
        prompt_pool = train_s
    tr_prompts = build_rollout_prompts(tok, prompt_pool, args.rollout_seqs, args.rollout_prompt_len, is_eval=False)
    ev_prompts = build_rollout_prompts(tok, eval_s, args.eval_rollout_seqs, args.rollout_prompt_len, is_eval=True)
    tr_prompts_rank = tr_prompts[rank::world] if world > 1 else tr_prompts
    ev_prompts_rank = ev_prompts if rank == 0 else []
    roll_cache_dir = args.data_dir or os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(roll_cache_dir, exist_ok=True)
    roll_tr_cache = os.path.join(roll_cache_dir, f"rollouts_tr_r{rank}_w{world}_n{args.rollout_seqs}.pt")
    roll_ev_cache = os.path.join(roll_cache_dir, f"rollouts_ev_n{args.eval_rollout_seqs}.pt")
    t_gen0 = time.time()
    if args.rollout_seqs > 0 and os.path.exists(roll_tr_cache):
        roll_tr_s = torch.load(roll_tr_cache, map_location="cpu", weights_only=False)
    else:
        roll_tr_s = generate_onpolicy_rollouts(model, tok, tr_prompts_rank, new_tokens=args.rollout_new_tokens, batch_size=args.gen_batch)
        if args.rollout_seqs > 0:
            torch.save(roll_tr_s, roll_tr_cache + ".tmp")
            os.replace(roll_tr_cache + ".tmp", roll_tr_cache)
    if rank == 0 and args.eval_rollout_seqs > 0 and os.path.exists(roll_ev_cache):
        roll_ev_s = torch.load(roll_ev_cache, map_location="cpu", weights_only=False)
    else:
        roll_ev_s = generate_onpolicy_rollouts(model, tok, ev_prompts_rank, new_tokens=args.rollout_new_tokens, batch_size=args.gen_batch)
        if rank == 0 and args.eval_rollout_seqs > 0:
            torch.save(roll_ev_s, roll_ev_cache + ".tmp")
            os.replace(roll_ev_cache + ".tmp", roll_ev_cache)
    if rank == 0:
        print(f"On-policy rollouts ready in {time.time()-t_gen0:.1f}s: rank_train={len(roll_tr_s)} eval={len(roll_ev_s)} "
              f"(len={len(roll_tr_s[0]) if roll_tr_s else 0})", flush=True)
        print(f"Precomputing teacher cache: roll_tr={len(roll_tr_s)} wiki_tr={len(train_s)} roll_ev={len(roll_ev_s)} "
              f"wiki_ev={len(eval_s)} H={H} L={args.layers} taps={tap_ids} union={n_moe}x{n_exp}...", flush=True)
    t0 = time.time()
    topk_u = getattr(cfg, "num_experts_per_tok", 8)
    pb = max(1, args.precompute_batch_size)
    tr_wiki = precompute_teacher_seqs(model, train_s, tap_ids, batch_size=pb, with_union=args.with_union,
                                      n_moe=n_moe, n_exp=n_exp, topk=topk_u, soft_k=32, hidden_size=H)
    ev_wiki = precompute_teacher_seqs(model, eval_s, tap_ids, batch_size=pb, with_union=False, soft_k=32, hidden_size=H) if rank == 0 else (None,)*7
    tr_roll = precompute_teacher_seqs(model, roll_tr_s, tap_ids, batch_size=pb, with_union=args.with_union,
                                      n_moe=n_moe, n_exp=n_exp, topk=topk_u, soft_k=32, hidden_size=H)
    ev_roll = precompute_teacher_seqs(model, roll_ev_s, tap_ids, batch_size=pb, with_union=False, soft_k=32, hidden_size=H) if rank == 0 else (None,)*7
    if world > 1:
        dist.barrier()
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    tr_taps, tr_ids, tr_tgt, tr_th, tr_tkid, tr_tklp, tr_rout = tr_wiki
    ev_taps, ev_ids, ev_tgt, ev_th, _, _, _ = ev_wiki
    if rank == 0:
        print(f"Teacher cache ready in {time.time()-t0:.1f}s (wiki={tr_taps.shape}, roll={tr_roll[0].shape if tr_roll[0] is not None else None})", flush=True)
    if not online_mode:
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    with torch.no_grad():
        th_ref = ev_th if rank == 0 else tr_th
        tgt_ref = ev_tgt if rank == 0 else tr_tgt
        th_lg = F.linear(th_ref[:2, :32].to(dev, dtype=torch.bfloat16), lm_w).argmax(-1).cpu()
        match = float((th_lg == tgt_ref[:2, :32]).float().mean().item())
        rms_th = float(th_ref.float().pow(2).mean().sqrt().item())
        if not has_base_norm:
            drafter.norm.weight.data.fill_(max(0.5, rms_th))
        sub = (tr_roll[0] if tr_roll[0] is not None else tr_taps)[:min(64, tr_taps.size(0))].float()
        drafter.tap_proj.weight.data.zero_()
        eye = torch.eye(H, device=dev, dtype=torch.float32)
        n_tap = len(tap_ids)
        rms_list = []
        for ti in range(n_tap):
            sl = sub[:, :, ti * H:(ti + 1) * H]
            rms = float(sl.pow(2).mean().sqrt().item())
            rms_list.append(rms)
            scale = (1.0 if n_tap == 1 else (0.8 if ti == n_tap - 1 else 0.05)) / max(rms, 1e-3)
            drafter.tap_proj.weight.data[:, ti * H:(ti + 1) * H].copy_(eye * scale)
        if rank == 0:
            print(f"Teacher head sanity check: lm_head(th)==tgt match={match:.4f} rms_th={rms_th:.3f} (norm_from_base={has_base_norm})", flush=True)
            print(f"RMS-balanced tap_proj init: rms={[round(r, 4) for r in rms_list]}", flush=True)

    shortlist_ids = None
    if rank == 0 and args.shortlist_vocab > 0 and args.shortlist_vocab < lm_w.size(0):
        if online_mode:
            counts = online_counts.clone()
            if roll_tr_s:
                r_toks = torch.cat([torch.as_tensor(t, dtype=torch.long).reshape(-1) for t in roll_tr_s])
                counts += torch.bincount(r_toks[r_toks < lm_w.size(0)], minlength=lm_w.size(0))
        else:
            all_toks = torch.cat([torch.as_tensor(t, dtype=torch.long).reshape(-1) for t in (train_s + roll_tr_s)])
            counts = torch.bincount(all_toks[all_toks < lm_w.size(0)], minlength=lm_w.size(0))
        shortlist_ids = torch.topk(counts, k=args.shortlist_vocab).indices.tolist()
        print(f"Computed frequency shortlist: V_short={len(shortlist_ids)}/{lm_w.size(0)} "
              f"(coverage={counts[shortlist_ids].sum().item()/max(1, counts.sum().item()):.4f}) "
              f"top15={[tok.decode([tid]) for tid in shortlist_ids[:15]]}", flush=True)

    ckpt_path = os.path.join(args.data_dir, os.path.basename(args.out) + ".ckpt.pt") if args.data_dir else (args.out + ".ckpt.pt")
    start_step = 0
    best_tau = -1.0
    best_state = None
    online_cursor = 0
    resume_sched_state = None
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        drafter.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"])
        best_tau = float(ckpt.get("best_tau", -1.0))
        best_state = ckpt.get("best_state")
        online_cursor = int(ckpt.get("online_cursor", 0))
        resume_sched_state = ckpt.get("sched")
        if rank == 0:
            print(f"Resumed DFlash from {ckpt_path} at step={start_step} best_tau={best_tau:.3f}", flush=True)

    drafter_run = DDP(drafter, device_ids=[base_gpu], output_device=base_gpu) if world > 1 else (torch.compile(drafter) if getattr(args, "compile", False) else drafter)

    ev_wiki_pairs = None
    ev_roll_pairs = None
    has_roll_ev = False
    if rank == 0:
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
    if online_mode and args.steps <= 0:
        total_steps = max(2000, (len(tr_all_online) * 4))
    warmup_steps = max(100, int(0.04 * total_steps))
    min_lr_ratio = 2e-5 / max(args.lr, 1e-6)
    def lr_lambda(st):
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        import math
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if resume_sched_state is not None:
        sched.load_state_dict(resume_sched_state)

    def _save_ckpt(cur_step: int):
        if rank != 0:
            return
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)) or ".", exist_ok=True)
        payload = {
            "step": cur_step,
            "state_dict": {k: v.detach().cpu() for k, v in drafter.state_dict().items()},
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "best_tau": best_tau,
            "best_state": best_state,
            "online_cursor": online_cursor,
        }
        torch.save(payload, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    bs = args.batch_size
    has_roll_tr = tr_roll[0] is not None and tr_roll[0].size(1) > C + W
    tr_roll_seq_len = tr_roll[0].size(1) if has_roll_tr else SEQ
    tr_roll_lo = max(C, args.rollout_prompt_len)
    t1 = time.time()
    running_loss = 0.0
    import random
    rng_s = random.Random(7)
    online_chunk_seqs = max(pb, 8)
    online_steps_per_chunk = max(16, (online_chunk_seqs * 64) // bs)
    online_cache = tr_wiki
    for step in range(start_step + 1, total_steps + 1):
        if online_mode and (step - 1) % online_steps_per_chunk == 0:
            if online_cursor >= len(tr_all_online):
                perm_on = torch.randperm(len(tr_all_online), generator=torch.Generator().manual_seed(step + rank * 997))
                tr_all_online = tr_all_online[perm_on]
                online_cursor = 0
            end_c = min(len(tr_all_online), online_cursor + online_chunk_seqs)
            chunk_seqs = [[int(x) for x in r] for r in tr_all_online[online_cursor:end_c].tolist()]
            online_cursor = end_c
            online_cache = precompute_teacher_seqs(
                model, chunk_seqs, tap_ids, batch_size=pb, with_union=args.with_union,
                n_moe=n_moe, n_exp=n_exp, topk=topk_u, soft_k=32, hidden_size=H
            )
            if dev.type == "cuda":
                torch.cuda.set_device(dev)
        drafter_run.train()
        use_roll = has_roll_tr and (step % 2 == 0)
        src = tr_roll if use_roll else (online_cache if online_mode else tr_wiki)
        s_taps, s_ids, s_tgt, s_th, s_tkid, s_tklp, s_rout = src
        si = torch.randint(0, s_taps.size(0), (bs,))
        ai = torch.randint(tr_roll_lo if use_roll else C, (tr_roll_seq_len if use_roll else SEQ) - W + 1, (bs,))
        t_cpu, aids, tg_cpu, th_cpu, tkid_cpu, tklp_cpu, um_cpu, pm_cpu = _gather_windows(
            si, ai, C, W, s_taps, s_ids, s_tgt, s_th, s_tkid, s_tklp, s_rout, n_exp)
        if step % 10 < 3:
            s_ctx = rng_s.randint(16, C)
            t_cpu = t_cpu[:, -s_ctx:, :]
        t = t_cpu.to(dev, dtype=torch.bfloat16)
        e = emb_w[aids.to(dev).long()].unsqueeze(1)
        tg = tg_cpu.to(dev)
        th = th_cpu.to(dev, dtype=torch.float32) if th_cpu is not None else None
        tkid = tkid_cpu.to(dev)
        tklp = tklp_cpu.to(dev, dtype=torch.float32)
        um = um_cpu.to(dev) if um_cpu is not None else None
        pm = None if use_roll else pm_cpu.to(dev)
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, ulg = drafter_run(e, [t], W)
            lg = F.linear(h, lm_w)
        loss, _, _ = dflash_loss(lg.float(), tg, union_logits=ulg.float() if ulg is not None else None,
                                 target_union_mask=um, alpha_router=0.1, draft_h=h.float(), target_h=th,
                                 alpha_h=0.2 if th is not None else 0.0, topk_ids=tkid, topk_lp=tklp,
                                 pos_mask=pm)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(drafter_run.parameters(), 1.0)
        finite_ok = torch.tensor(
            [1 if (torch.isfinite(loss).item() and torch.isfinite(grad_norm).item()) else 0],
            device=dev, dtype=torch.int32,
        )
        if world > 1:
            dist.all_reduce(finite_ok, op=dist.ReduceOp.MIN)
        if int(finite_ok.item()) == 1:
            opt.step()
            sched.step()
            running_loss += loss.item()
        else:
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                print(f"[warn] Step {step}: skipped non-finite step (loss={loss.item()}, gnorm={float(grad_norm)})", flush=True)
        if rank == 0 and (step == 10 or (step % 100 == 0 and step % 500 != 0 and step != total_steps)):
            print(f"[progress] Step {step}/{total_steps}: loss={loss.item():.4f} ({time.time()-t1:.1f}s)", flush=True)
        if (step % 500 == 0 or step == total_steps) and rank == 0:
            tr_acc0 = float((lg[:, 0].argmax(-1) == tg[:, 0]).float().mean().item())
            if has_roll_ev:
                r_tau, r_acc0, r_acc1, r_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_roll_pairs, C, W, ev_roll[0], ev_roll[1], ev_roll[2])
                w_tau, w_acc0, w_acc1, w_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
                score = 0.5 * r_tau + 0.5 * w_tau
            else:
                r_tau, r_acc0, r_acc1, r_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
                w_tau, w_acc0, w_acc1, w_acc2 = r_tau, r_acc0, r_acc1, r_acc2
                score = r_tau
            if score >= best_tau:
                best_tau = score
                best_state = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
                export_dmdf1(drafter, tap_ids, W, args.out + ".tmp", with_union=args.with_union, shortlist_ids=shortlist_ids)
                os.replace(args.out + ".tmp", args.out)
                _save_ckpt(step)
            avg_l = running_loss / (500 if step % 500 == 0 else (step % 500))
            running_loss = 0.0
            print(f"Step {step}/{total_steps}: loss={avg_l:.4f} tr_acc@0={tr_acc0:.3f} "
                  f"roll_tau={r_tau:.2f}/{W} ({r_acc0:.3f}/{r_acc1:.3f}/{r_acc2:.3f}) "
                  f"wiki_tau={w_tau:.2f}/{W} ({w_acc0:.3f}/{w_acc1:.3f}/{w_acc2:.3f}) ({time.time()-t1:.1f}s)", flush=True)
        if step % 2000 == 0 and rank == 0:
            _save_ckpt(step)
        if step % 25 == 0:
            stop_flag = torch.tensor([1 if GOT_SIGTERM else 0], device=dev, dtype=torch.int32)
            if world > 1:
                dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            if int(stop_flag.item()) > 0:
                if rank == 0:
                    _save_ckpt(step)
                    print(f"[dflash] Saved checkpoint at step={step} on SIGTERM; exiting cleanly.", flush=True)
                break

    if rank == 0:
        if best_state is not None:
            drafter.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            print(f"Restored best blended_tau={best_tau:.2f}/{W} checkpoint for export", flush=True)

        if has_roll_ev:
            final_tau, final_acc0, final_acc1, final_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_roll_pairs, C, W, ev_roll[0], ev_roll[1], ev_roll[2])
            final_w_tau, final_wiki_acc0, _, _ = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
        else:
            final_tau, final_acc0, final_acc1, final_acc2 = eval_cached_tau(drafter, lm_w, emb_w, ev_wiki_pairs, C, W, ev_taps, ev_ids, ev_tgt)
            final_w_tau, final_wiki_acc0 = final_tau, final_acc0
        export_dmdf1(drafter, tap_ids, W, args.out, with_union=args.with_union, shortlist_ids=shortlist_ids)
        print(f"EXPORTED DMDF1 {args.out} ({os.path.getsize(args.out)} B) final_tau={final_tau:.2f}/{W} "
              f"acc@0={final_acc0:.3f} acc@1={final_acc1:.3f} acc@2={final_acc2:.3f} wiki_acc@0={final_wiki_acc0:.3f}", flush=True)
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump({"family": args.family, "model": args.model, "hidden": H, "heads": NH, "inter": inter,
                           "layers": args.layers, "block": W, "tap_ids": tap_ids, "with_union": bool(args.with_union and n_moe > 0),
                           "n_moe": n_moe, "n_exp": n_exp, "final_tau": round(final_tau, 3),
                           "acc0": round(final_acc0, 4), "acc1": round(final_acc1, 4), "acc2": round(final_acc2, 4),
                           "bytes": os.path.getsize(args.out)}, f, indent=2)
    if world > 1:
        dist.barrier()
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        dist.destroy_process_group()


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
    ap.add_argument("--shortlist-vocab", type=int, default=32768)
    ap.add_argument("--online-tokens", type=int, default=0)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--gpus-per-rank", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--lr", type=float, default=8e-4)
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
    else:
        train_hf(args)


if __name__ == "__main__":
    main()
