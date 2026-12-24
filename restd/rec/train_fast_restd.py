#!/usr/bin/env python3
"""Accelerated ResTD trainer and GPU-vectorized catalog-trie evaluator for TIGER.

- TIGER architecture: 6+6 T5 layers, d_model=128, d_ff=512, num_heads=4, d_kv=64, vocab=1025.
- Frozen 3-level RQ-VAE with a 4th collision-disambiguation suffix (H=L=3; suffix excluded from L_RT).
- Multi-horizon ResTD objective with catalog-entropy calibration and collision-aware teacher correction.
- Triton-fused FP32 squared-distance KL, torch.compile, BF16 autocast, and fused CUDA AdamW.
- Full-catalog GPU-vectorized trie beam search with seen-history filtering retaining repeated targets.
- Validation NDCG@10 checkpoint selection before a single frozen test evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration

from ..triton_restd import (
    apply_paper_collision_correction,
    calibrate_catalog_temperatures,
    sqdist_fp32,
    sqdist_kl_per_sample,
)

PRESETS = {
    "beauty": (200, 25, 20, 22363),
    "instruments": (150, 25, 20, 24772),
    "yelp": (260, 30, 80, 30431),
}


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path: Path, mapping: dict[str, int]):
    histories: list[list[int]] = []
    targets: list[int] = []
    users: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            h = [mapping[str(x)] for x in row["inter_history"]]
            t = mapping[str(row["target_id"])]
            u = next(
                (str(row[k]) for k in ("user_id", "user", "uid") if k in row), str(idx)
            )
            histories.append(h)
            targets.append(t)
            users.append(u)
    return histories, targets, users


class FastFlatSeqDataset:
    """Contiguous CPU tensor store for instant variable-length batching with zero DataLoader overhead."""

    def __init__(
        self,
        histories: list[list[int]],
        targets: list[int],
        codes: np.ndarray,
        max_history: int = 50,
    ):
        n = len(targets)
        self.n = n
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.labels = torch.from_numpy(codes[np.asarray(targets, dtype=np.int64)]).long()
        lens = np.array([min(len(h), max_history) for h in histories], dtype=np.int32)
        self.lens = lens
        max_h = int(lens.max())
        padded_items = np.zeros((n, max_h), dtype=np.int32)
        for i, h in enumerate(histories):
            sub = h[-max_history:]
            padded_items[i, : len(sub)] = sub
        self.padded_items = torch.from_numpy(padded_items).long()
        self.max_h = max_h

    def get_batch(
        self, indices: torch.Tensor, codes_gpu: torch.Tensor, device: torch.device
    ):
        items = self.padded_items.index_select(0, indices)
        batch_max_h = int(self.lens[indices.numpy()].max())
        items = items[:, :batch_max_h].to(device, non_blocking=True)
        toks = codes_gpu[items].reshape(items.shape[0], batch_max_h * 4)
        attn = toks.ne(0)
        labels = self.labels.index_select(0, indices).to(device, non_blocking=True)
        targets = self.targets.index_select(0, indices).to(device, non_blocking=True)
        return toks, attn, labels, targets


class FastCatalogTrie:
    """GPU-resident flat-tensor 4-level trie with exact seen-history blocking."""

    def __init__(self, codes: np.ndarray, device: torch.device):
        self.codes = codes
        self.num_items = codes.shape[0] - 1
        self.device = device
        node_map: dict[tuple[int, ...], int] = {(): 0}
        children_dict: dict[int, dict[int, int]] = defaultdict(dict)
        subtree_size: list[int] = [0]
        leaf_item: list[int] = [0]
        item_ancestors = np.zeros((codes.shape[0], 4), dtype=np.int32)

        for item in range(1, codes.shape[0]):
            row = codes[item].tolist()
            parent = 0
            subtree_size[0] += 1
            for d in range(4):
                tok = row[d]
                local = tok - (1 + 256 * d)
                assert 0 <= local < 256, f"Bad token {tok} at depth {d}"
                prefix = tuple(row[: d + 1])
                nid = node_map.get(prefix)
                if nid is None:
                    nid = len(subtree_size)
                    node_map[prefix] = nid
                    subtree_size.append(0)
                    leaf_item.append(0)
                    children_dict[parent][local] = nid
                subtree_size[nid] += 1
                if d == 3:
                    leaf_item[nid] = item
                item_ancestors[item, d] = nid
                parent = nid

        n_nodes = len(subtree_size)
        next_node = np.full((n_nodes, 256), -1, dtype=np.int32)
        first_child_local = np.zeros((n_nodes,), dtype=np.int64)
        for p, ch in children_dict.items():
            for loc, cid in ch.items():
                next_node[p, loc] = cid
            first_child_local[p] = next(iter(ch.keys()))

        self.n_nodes = n_nodes
        self.subtree_size = np.asarray(subtree_size, dtype=np.int32)
        self.item_ancestors = item_ancestors
        self.next_node_gpu = torch.from_numpy(next_node).to(device)
        self.first_child_local_gpu = torch.from_numpy(first_child_local).to(device)
        self.leaf_item_gpu = torch.from_numpy(
            np.asarray(leaf_item, dtype=np.int32)
        ).to(device)

    def precompute_user_blocks(
        self, histories: list[list[int]], targets: list[int]
    ):
        """Exact per-user fully-blocked node IDs at each depth d in {0,1,2,3}."""
        n_users = len(targets)
        blocked_lists: list[list[list[int]]] = [
            [[] for _ in range(n_users)] for _ in range(4)
        ]
        anc = self.item_ancestors
        sub_sz = self.subtree_size

        for u, (hist, tgt) in enumerate(zip(histories, targets)):
            blk = set(hist)
            blk.discard(tgt)
            if not blk:
                continue
            blk_arr = np.fromiter(blk, dtype=np.int64, count=len(blk))
            d3_nodes = anc[blk_arr, 3]
            d3_nodes.sort()
            blocked_lists[3][u] = d3_nodes.tolist()
            for d in (2, 1, 0):
                nodes = anc[blk_arr, d]
                uniq, cnts = np.unique(nodes, return_counts=True)
                full = uniq[cnts == sub_sz[uniq]]
                if full.size > 0:
                    full.sort()
                    blocked_lists[d][u] = full.tolist()

        SENTINEL = 1 << 30
        packed = []
        for d in range(4):
            max_m = max((len(x) for x in blocked_lists[d]), default=0)
            if max_m == 0:
                packed.append(None)
            else:
                arr = np.full((n_users, max_m), SENTINEL, dtype=np.int32)
                for u, lst in enumerate(blocked_lists[d]):
                    if lst:
                        arr[u, : len(lst)] = lst
                packed.append(torch.from_numpy(arr))
        return packed


class PureResTDHeads(nn.Module):
    """Multi-horizon ResTD projection heads (H=L=3, suffix excluded)."""

    def __init__(
        self,
        codebooks: torch.Tensor,
        d_model: int = 128,
        head_hidden: int = 64,
        head_style: str = "esci",
        tau_students: list[float] | None = None,
        rho: float = 0.7,
        use_triton: bool = True,
    ):
        super().__init__()
        self.register_buffer(
            "books", codebooks.detach().float().contiguous(), persistent=False
        )
        self.register_buffer(
            "cb_norm2",
            codebooks.detach().float().square().sum(dim=-1).contiguous(),
            persistent=False,
        )
        rq_dim = int(codebooks.shape[-1])
        self.tau_students = tau_students or [0.2, 0.2, 0.2]
        self.rho = float(rho)
        self.use_triton = bool(use_triton)
        heads = []
        for _ in range(3):
            if head_style == "prenorm":
                heads.append(
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, head_hidden),
                        nn.GELU(),
                        nn.Linear(head_hidden, rq_dim),
                    )
                )
            elif head_style in ("esci", "postnorm"):
                heads.append(
                    nn.Sequential(
                        nn.Linear(d_model, head_hidden),
                        nn.GELU(),
                        nn.LayerNorm(head_hidden),
                        nn.Linear(head_hidden, rq_dim),
                    )
                )
            else:
                raise ValueError(f"Unknown head_style={head_style}")
        self.heads = nn.ModuleList(heads)
        self.norm_factor = sum((3 - h) * (self.rho**h) for h in range(3))

    def forward(self, hidden: torch.Tensor, teacher: torch.Tensor):
        h_sem = hidden[:, :3, :].float()
        total = h_sem.sum() * 0.0
        h_kls = []
        for horizon in range(3):
            n_pos = 3 - horizon
            proj = self.heads[horizon](h_sem[:, :n_pos, :])
            weight = self.rho**horizon
            pos_sum = h_sem.sum() * 0.0
            for pos in range(n_pos):
                level = pos + horizon
                kl_vec = sqdist_kl_per_sample(
                    proj[:, pos, :],
                    self.books[level],
                    self.cb_norm2[level],
                    teacher[:, level, :],
                    self.tau_students[level],
                    use_triton=self.use_triton,
                )
                pos_sum = pos_sum + kl_vec.mean()
            total = total + weight * pos_sum
            h_kls.append((pos_sum / n_pos).detach())
        return total / self.norm_factor, h_kls


def make_tiger_model(dropout: float = 0.1) -> T5ForConditionalGeneration:
    return T5ForConditionalGeneration(
        T5Config(
            vocab_size=1025,
            num_layers=6,
            num_decoder_layers=6,
            d_model=128,
            d_ff=512,
            num_heads=4,
            d_kv=64,
            dropout_rate=dropout,
            feed_forward_proj="relu",
            pad_token_id=0,
            decoder_start_token_id=0,
            eos_token_id=None,
            use_cache=True,
        )
    )


@torch.no_grad()
def build_teachers(
    cache: dict,
    codes: torch.Tensor,
    *,
    tau_mode: str,
    tau_teacher: float,
    target_entropy: float,
    epsilon_floor: float,
    target_margin: float,
    device: torch.device,
):
    books = cache["codebooks"].float().to(device)
    residuals = cache["residuals"].float().to(device)
    codes_dev = codes.to(device)
    numeric = codes_dev[:, :3] - 1 - torch.arange(3, device=device) * 256
    numeric[0] = 0
    assert residuals.shape[:2] == (len(codes), 4) and books.shape[:2] == (3, 256)

    if tau_mode == "calibrated":
        taus = calibrate_catalog_temperatures(
            residuals,
            [books[l] for l in range(3)],
            target_entropy=target_entropy,
            skip_zero_row=True,
        )
    elif tau_mode == "fixed":
        taus = [float(tau_teacher)] * 3
    else:
        raise ValueError(f"Unknown tau_mode={tau_mode}")

    out_q, out_eps, raw_ent, corr_ent = [], [], [], []
    for level in range(3):
        d2 = sqdist_fp32(residuals[:, level], books[level])
        raw_q = F.softmax(-d2 / taus[level], dim=-1)
        re = float(
            -(raw_q[1:] * raw_q[1:].clamp_min(1e-12).log()).sum(-1).mean().item()
        )
        q, eps = apply_paper_collision_correction(
            raw_q,
            numeric[:, level],
            epsilon_floor=epsilon_floor,
            target_margin=target_margin,
        )
        assert bool(
            (q[1:].argmax(-1) == numeric[1:, level]).all()
        ), f"Collision correction failed at level {level}"
        ce = float(-(q[1:] * q[1:].clamp_min(1e-12).log()).sum(-1).mean().item())
        out_q.append(q)
        out_eps.append(eps)
        raw_ent.append(re)
        corr_ent.append(ce)

    teacher = torch.stack(out_q, dim=1)
    teacher[0] = 0.0
    audit = {
        "tau_mode": tau_mode,
        "tau_teachers": taus,
        "raw_entropy": raw_ent,
        "corrected_entropy": corr_ent,
        "mean_eps": [float(e[1:].mean().item()) for e in out_eps],
    }
    return teacher.detach(), books.detach(), audit


@torch.inference_mode()
def evaluate_fast(
    model: T5ForConditionalGeneration,
    dataset: FastFlatSeqDataset,
    codes_gpu: torch.Tensor,
    trie: FastCatalogTrie,
    blocked_packed: list[torch.Tensor | None],
    beams: int,
    eval_batch: int,
    device: torch.device,
    compiled_encoder=None,
):
    """Exact 4-step GPU-vectorized trie beam search (100% parity with standard TIGER evaluation)."""
    model.eval()
    n_users = dataset.n
    order = np.argsort(dataset.lens, kind="stable")
    ranks_out = np.zeros(n_users, dtype=np.int32)
    top10_out = np.zeros((n_users, 10), dtype=np.int32)

    enc_fn = compiled_encoder if compiled_encoder is not None else model.encoder
    next_node_tbl = trie.next_node_gpu
    first_child_tbl = trie.first_child_local_gpu
    leaf_item_tbl = trie.leaf_item_gpu
    neg_inf = float("-inf")
    use_cuda_bf16 = device.type == "cuda"

    for start in range(0, n_users, eval_batch):
        end = min(start + eval_batch, n_users)
        idx_np = order[start:end]
        idx_t = torch.from_numpy(idx_np)
        B = len(idx_np)

        toks, attn, _, targets = dataset.get_batch(idx_t, codes_gpu, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
            enc_out = enc_fn(input_ids=toks, attention_mask=attn, return_dict=True)
            dec_in0 = torch.zeros((B, 1), dtype=torch.long, device=device)
            out0 = model(
                encoder_outputs=enc_out,
                attention_mask=attn,
                decoder_input_ids=dec_in0,
                use_cache=True,
                return_dict=True,
            )
            pkv = out0.past_key_values
            logits0 = out0.logits[:, 0, :].float()

        lp0 = F.log_softmax(logits0, dim=-1)[:, 1:257]
        cur_nodes = torch.zeros((B, 1), dtype=torch.long, device=device)
        child0 = next_node_tbl[cur_nodes]
        valid0 = child0 >= 0
        if blocked_packed[0] is not None:
            blk0 = blocked_packed[0].index_select(0, idx_t).to(device, non_blocking=True)
            m0 = blk0.shape[1]
            c_flat = child0.reshape(B, 256)
            pos = torch.searchsorted(blk0, c_flat).clamp_max(m0 - 1)
            is_blk = (blk0.gather(1, pos) == c_flat).unsqueeze(1)
            valid0 = valid0 & (~is_blk)
        empty0 = ~valid0.any(dim=-1)
        if bool(empty0.any()):
            fb = first_child_tbl[cur_nodes]
            valid0.scatter_(
                2,
                fb.unsqueeze(-1),
                valid0.gather(2, fb.unsqueeze(-1)) | empty0.unsqueeze(-1),
            )

        scores0 = torch.where(valid0.squeeze(1), lp0, neg_inf)
        beam_scores, top_loc0 = torch.topk(scores0, k=beams, dim=-1)
        cur_nodes = child0.squeeze(1).gather(1, top_loc0).long()
        cur_nodes_safe = cur_nodes.clamp_min(0)
        next_toks = (1 + top_loc0).reshape(B * beams, 1)

        pkv.batch_repeat_interleave(beams)
        attn_k = attn.repeat_interleave(beams, dim=0)
        enc_k = type(enc_out)(
            last_hidden_state=enc_out.last_hidden_state.repeat_interleave(beams, dim=0)
        )

        batch_offsets = (torch.arange(B, device=device) * beams).unsqueeze(1)
        for d in range(1, 4):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
                out_d = model(
                    encoder_outputs=enc_k,
                    attention_mask=attn_k,
                    decoder_input_ids=next_toks,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = out_d.past_key_values
                logits_d = out_d.logits[:, 0, :].float()

            offset_d = 1 + 256 * d
            lp_d = (
                F.log_softmax(logits_d, dim=-1)[:, offset_d : offset_d + 256]
                .reshape(B, beams, 256)
            )
            child_d = next_node_tbl[cur_nodes_safe]
            valid_d = (child_d >= 0) & (cur_nodes.unsqueeze(-1) >= 0)

            if blocked_packed[d] is not None:
                blk_d = (
                    blocked_packed[d].index_select(0, idx_t).to(device, non_blocking=True)
                )
                md = blk_d.shape[1]
                c_flat = child_d.reshape(B, beams * 256)
                pos = torch.searchsorted(blk_d, c_flat).clamp_max(md - 1)
                is_blk = (blk_d.gather(1, pos) == c_flat).reshape(B, beams, 256)
                valid_d = valid_d & (~is_blk)

            empty_d = ~valid_d.any(dim=-1) & (cur_nodes >= 0)
            if bool(empty_d.any()):
                fb = first_child_tbl[cur_nodes_safe]
                valid_d.scatter_(
                    2,
                    fb.unsqueeze(-1),
                    valid_d.gather(2, fb.unsqueeze(-1)) | empty_d.unsqueeze(-1),
                )

            cand_scores = beam_scores.unsqueeze(-1) + torch.where(
                valid_d, lp_d, neg_inf
            )
            flat_scores = cand_scores.reshape(B, beams * 256)
            beam_scores, top_flat = torch.topk(flat_scores, k=beams, dim=-1)
            parent_beam = top_flat // 256
            local_tok = top_flat % 256

            parent_nodes = cur_nodes_safe.gather(1, parent_beam)
            cur_nodes = next_node_tbl[parent_nodes, local_tok].long()
            cur_nodes_safe = cur_nodes.clamp_min(0)
            next_toks = (offset_d + local_tok).reshape(B * beams, 1)

            if d < 3:
                flat_beam_idx = (batch_offsets + parent_beam).reshape(-1)
                pkv.self_attention_cache.batch_select_indices(flat_beam_idx)

        leaf_items = leaf_item_tbl[cur_nodes_safe]
        finite_mask = torch.isfinite(beam_scores) & (cur_nodes >= 0) & (leaf_items > 0)
        if blocked_packed[3] is not None:
            blk3 = blocked_packed[3].index_select(0, idx_t).to(device, non_blocking=True)
            m3 = blk3.shape[1]
            pos = torch.searchsorted(blk3, cur_nodes_safe.int()).clamp_max(m3 - 1)
            is_blk_leaf = blk3.gather(1, pos) == cur_nodes_safe.int()
            finite_mask = finite_mask & (~is_blk_leaf)

        leaf_cpu = leaf_items.cpu().numpy()
        valid_cpu = finite_mask.cpu().numpy()
        tgt_cpu = targets.cpu().numpy()

        for j in range(B):
            orig_u = int(idx_np[j])
            tgt = int(tgt_cpu[j])
            row_items = leaf_cpu[j][valid_cpu[j]]
            seen = set()
            clean = []
            rank = 0
            for it in row_items:
                it_i = int(it)
                if it_i not in seen:
                    seen.add(it_i)
                    clean.append(it_i)
                    if it_i == tgt and rank == 0:
                        rank = len(clean)
            ranks_out[orig_u] = rank
            k_take = min(10, len(clean))
            if k_take > 0:
                top10_out[orig_u, :k_take] = clean[:k_take]

    hit = (ranks_out > 0) & (ranks_out <= 10)
    r10 = float(100.0 * hit.mean())
    n10 = float(
        100.0
        * np.where(hit, 1.0 / np.log2(np.maximum(ranks_out, 1) + 1.0), 0.0).mean()
    )
    return {"recall@10": r10, "ndcg@10": n10}, ranks_out, top10_out


def build_cosine_schedule(
    optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0
):
    min_r = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * cos_val

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Fast GPU FP32 Exponential Moving Average of model parameters (single-model weight averaging)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.params = [p.detach().float().clone() for p in model.parameters()]
        self.backup: list[torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        cur = [p.detach().float() for p in model.parameters()]
        torch._foreach_mul_(self.params, self.decay)
        torch._foreach_add_(self.params, cur, alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> None:
        self.backup = [p.detach().clone() for p in model.parameters()]
        for p, ep in zip(model.parameters(), self.params):
            p.data.copy_(ep.to(dtype=p.dtype))

    @torch.no_grad()
    def swap_out(self, model: nn.Module) -> None:
        assert self.backup is not None
        for p, bp in zip(model.parameters(), self.backup):
            p.data.copy_(bp)
        self.backup = None


def resolve_rec_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    data_root = args.data_root
    tok_root = args.tokenizer_root
    if args.manifest is not None:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if data_root is None:
            data_root = Path(manifest["data_root"])
        if tok_root is None:
            tok_root = Path(manifest["tokenizer_root"])
    if data_root is None:
        data_root = Path("data/rec")
    if tok_root is None:
        tok_root = Path("data/rec_tokenizers")
    return Path(data_root) / args.dataset, Path(tok_root) / args.dataset


def run(args: argparse.Namespace) -> None:
    t0_wall = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; pass --device cpu only for tiny tests")
    use_cuda_bf16 = device.type == "cuda"

    seed_all(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    data_dir, tok_dir = resolve_rec_dirs(args)
    mapping = json.loads(
        (data_dir / f"{args.dataset}.emb_map.json").read_text(encoding="utf-8")
    )
    codes_np = np.load(tok_dir / "item_codes.npy").astype(np.int64)
    codes_t = torch.from_numpy(codes_np).long()
    codes_gpu = codes_t.to(device)

    tr_h, tr_t, _ = load_split(data_dir / f"{args.dataset}.train.jsonl", mapping)
    va_h, va_t, va_u = load_split(data_dir / f"{args.dataset}.valid.jsonl", mapping)
    train_ds = FastFlatSeqDataset(tr_h, tr_t, codes_np, max_history=args.max_history)
    valid_ds = FastFlatSeqDataset(va_h, va_t, codes_np, max_history=args.max_history)

    trie = FastCatalogTrie(codes_np, device)
    valid_blocks = trie.precompute_user_blocks(va_h, va_t)

    model = make_tiger_model(dropout=args.dropout).to(device)
    if args.init_checkpoint:
        ckpt_obj = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=False
        )
        sd = (
            ckpt_obj["model"]
            if isinstance(ckpt_obj, dict) and "model" in ckpt_obj
            else ckpt_obj
        )
        model.load_state_dict(sd, strict=True)
        print(f"LOADED_INIT_CHECKPOINT={args.init_checkpoint}", flush=True)
    cache = torch.load(tok_dir / "teacher.pt", map_location="cpu", weights_only=False)
    teacher, books, teacher_audit = build_teachers(
        cache,
        codes_t,
        tau_mode=args.tau_mode,
        tau_teacher=args.tau_teacher,
        target_entropy=args.target_entropy,
        epsilon_floor=args.epsilon_floor,
        target_margin=args.target_margin,
        device=device,
    )
    del cache

    tau_students = [t * args.student_tau_mult for t in teacher_audit["tau_teachers"]]
    if args.tau_mode == "fixed" and args.tau_student > 0:
        tau_students = [float(args.tau_student)] * 3

    rt = None
    if args.condition == "restd":
        fork_devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(args.seed + 9173)
            rt = PureResTDHeads(
                books,
                d_model=128,
                head_hidden=args.head_hidden,
                head_style=args.head_style,
                tau_students=tau_students,
                rho=args.rho,
                use_triton=not args.no_triton,
            ).to(device)
    del books

    def split_decay(named_params, lr_val: float):
        decay_p, nodecay_p = [], []
        for n, param in named_params:
            if not param.requires_grad:
                continue
            is_norm_or_bias = (param.ndim < 2) or ("layer_norm" in n) or ("bias" in n)
            is_embed = ("shared" in n) or ("embed" in n)
            if (args.no_decay_norms and is_norm_or_bias) or (
                args.no_decay_embed and is_embed
            ):
                nodecay_p.append(param)
            else:
                decay_p.append(param)
        groups = []
        if decay_p:
            groups.append(
                {"params": decay_p, "lr": lr_val, "weight_decay": args.weight_decay}
            )
        if nodecay_p:
            groups.append({"params": nodecay_p, "lr": lr_val, "weight_decay": 0.0})
        return groups

    param_groups = split_decay(model.named_parameters(), args.lr)
    if rt is not None:
        param_groups.extend(
            split_decay(rt.named_parameters(), args.lr * args.head_lr_mult)
        )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )
    steps_per_epoch = math.ceil(train_ds.n / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    schedule = build_cosine_schedule(
        optimizer, args.lr_warmup_steps, total_steps, min_lr_ratio=args.min_lr_ratio
    )
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0.0 else None
    ema_start_step = (
        args.ema_start_step if args.ema_start_step >= 0 else args.lr_warmup_steps
    )

    train_model = model
    compiled_enc = None
    if not args.no_compile and device.type == "cuda":
        train_model = torch.compile(model, dynamic=True)
        compiled_enc = torch.compile(model.encoder, dynamic=True)

    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dump["teacher_audit"] = teacher_audit
    cfg_dump["tau_students"] = tau_students
    cfg_dump["steps_per_epoch"] = steps_per_epoch
    cfg_dump["model_params"] = sum(p.numel() for p in model.parameters())
    cfg_dump["aux_params"] = (
        sum(p.numel() for p in rt.parameters()) if rt is not None else 0
    )
    atomic_json(output / "config.json", cfg_dump)
    print("CONFIG=" + json.dumps(cfg_dump), flush=True)

    rng_gen = torch.Generator()
    rng_gen.manual_seed(args.seed)

    best_val = -math.inf
    best_epoch = -1
    stale = 0
    best_state = None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        if stale >= args.patience:
            break
        t_ep = time.time()
        model.train()
        if rt is not None:
            rt.train()

        perm = torch.randperm(train_ds.n, generator=rng_gen)
        sum_ce = 0.0
        sum_aux = 0.0
        sum_waux = 0.0
        n_batches = 0

        for start in range(0, train_ds.n, args.batch_size):
            batch_idx = perm[start : start + args.batch_size]
            toks, attn, labels, targets = train_ds.get_batch(
                batch_idx, codes_gpu, device
            )
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
                pred = train_model(
                    input_ids=toks,
                    attention_mask=attn,
                    labels=labels,
                    output_hidden_states=(rt is not None),
                    use_cache=False,
                )

            ce = (
                F.cross_entropy(
                    pred.logits.float().reshape(-1, 1025),
                    labels.reshape(-1),
                    reduction="none",
                    label_smoothing=args.label_smoothing,
                )
                .reshape(-1, 4)
                .sum(dim=-1)
                .mean()
            )
            aux = ce.new_zeros(())
            if rt is not None:
                aux, _ = rt(pred.decoder_hidden_states[-1], teacher[targets])

            coeff = args.lambda_max * min(
                1.0, global_step / max(1, args.aux_warmup_steps)
            )
            if args.cap > 0.0 and rt is not None:
                cap_scale = torch.minimum(
                    ce.new_tensor(1.0),
                    args.cap * ce.detach() / (coeff * aux.detach()).clamp_min(1e-12),
                ).detach()
            else:
                cap_scale = 1.0
            waux = coeff * cap_scale * aux
            loss = ce + waux

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"Non-finite loss at epoch={epoch} step={global_step}"
                )

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters())
                    + (list(rt.parameters()) if rt is not None else []),
                    args.grad_clip,
                )
            optimizer.step()
            schedule.step()
            global_step += 1
            if ema is not None:
                if global_step == ema_start_step:
                    ema = ModelEMA(model, args.ema_decay)
                elif global_step > ema_start_step:
                    ema.update(model)

            sum_ce += float(ce.detach())
            sum_aux += float(aux.detach())
            sum_waux += float(waux.detach())
            n_batches += 1

        train_sec = time.time() - t_ep

        do_eval = (epoch >= args.val_start_epoch) and (
            (epoch % args.eval_every == 0) or (epoch == args.epochs)
        )
        if not do_eval:
            rec = {
                "epoch": epoch,
                "global_step": global_step,
                "train_sec": round(train_sec, 2),
                "ce": round(sum_ce / n_batches, 4),
                "aux": round(sum_aux / n_batches, 4),
                "waux": round(sum_waux / n_batches, 4),
                "lr": schedule.get_last_lr()[0],
            }
            if epoch % 10 == 0 or epoch == 1:
                print("EPOCH_SKIPVAL=" + json.dumps(rec), flush=True)
            continue

        t_val = time.time()
        val_metrics, _, _ = evaluate_fast(
            model,
            valid_ds,
            codes_gpu,
            trie,
            valid_blocks,
            args.beams,
            args.eval_batch,
            device,
            compiled_encoder=compiled_enc,
        )
        ema_metrics = None
        if ema is not None and global_step > ema_start_step:
            ema.swap_in(model)
            ema_metrics, _, _ = evaluate_fast(
                model,
                valid_ds,
                codes_gpu,
                trie,
                valid_blocks,
                args.beams,
                args.eval_batch,
                device,
                compiled_encoder=compiled_enc,
            )
            ema.swap_out(model)
        val_sec = time.time() - t_val
        raw_score = val_metrics["ndcg@10"]
        ema_score = ema_metrics["ndcg@10"] if ema_metrics is not None else -math.inf
        use_ema_best = ema_score > raw_score
        score = ema_score if use_ema_best else raw_score
        improved = score > best_val
        if improved:
            best_val = score
            best_epoch = epoch
            stale = 0
            if use_ema_best:
                ema.swap_in(model)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                ema.swap_out(model)
            else:
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            torch.save(
                {
                    "model": best_state,
                    "best_epoch": best_epoch,
                    "best_val_n10": best_val,
                    "best_is_ema": use_ema_best,
                    "config": cfg_dump,
                },
                output / "best.pt",
            )
        else:
            stale += 1

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_sec": round(train_sec, 2),
            "val_sec": round(val_sec, 2),
            "ce": round(sum_ce / n_batches, 4),
            "aux": round(sum_aux / n_batches, 4),
            "waux": round(sum_waux / n_batches, 4),
            "val_r10": round(val_metrics["recall@10"], 4),
            "val_n10": round(val_metrics["ndcg@10"], 4),
            "best_epoch": best_epoch,
            "best_val_n10": round(best_val, 4),
            "stale": stale,
        }
        if ema_metrics is not None:
            rec["ema_val_r10"] = round(ema_metrics["recall@10"], 4)
            rec["ema_val_n10"] = round(ema_metrics["ndcg@10"], 4)
        with (output / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("EPOCH=" + json.dumps(rec), flush=True)

    assert best_state is not None, "No validation checkpoint selected"
    torch.save(
        {
            "model": best_state,
            "best_epoch": best_epoch,
            "best_val_n10": best_val,
            "config": cfg_dump,
        },
        output / "best.pt",
    )

    model.load_state_dict(best_state)
    te_h, te_t, te_u = load_split(data_dir / f"{args.dataset}.test.jsonl", mapping)
    if not args.allow_custom_data:
        assert len(te_t) == PRESETS[args.dataset][3] and te_u == va_u
    test_ds = FastFlatSeqDataset(te_h, te_t, codes_np, max_history=args.max_history)
    test_blocks = trie.precompute_user_blocks(te_h, te_t)
    t_te = time.time()
    test_metrics, test_ranks, test_top10 = evaluate_fast(
        model,
        test_ds,
        codes_gpu,
        trie,
        test_blocks,
        args.beams,
        args.eval_batch,
        device,
        compiled_encoder=compiled_enc,
    )
    test_sec = time.time() - t_te
    np.savez_compressed(
        output / "per_user_test.npz",
        user_id=np.asarray(te_u),
        ranks=test_ranks,
        top10=test_top10,
    )
    summary = {
        "dataset": args.dataset,
        "condition": args.condition,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_n10": best_val,
        "test": test_metrics,
        "test_sec": round(test_sec, 2),
        "total_wall_sec": round(time.time() - t0_wall, 2),
        "global_step": global_step,
        "tau_teachers": teacher_audit["tau_teachers"],
        "tau_students": tau_students,
    }
    atomic_json(output / "test_summary.json", summary)
    print("SUCCEEDED=" + json.dumps(summary), flush=True)


def _load_rec_config(dataset: str | None, config_path: str | None) -> dict[str, Any]:
    if config_path is not None:
        return json.loads(Path(config_path).read_text(encoding="utf-8"))
    if dataset is not None:
        default_cfg = (
            Path(__file__).resolve().parents[2] / "configs" / "rec" / f"{dataset}.json"
        )
        if default_cfg.is_file():
            return json.loads(default_cfg.read_text(encoding="utf-8"))
    return {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", choices=list(PRESETS.keys()), default=None)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    d = _load_rec_config(pre_args.dataset, pre_args.config)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(PRESETS.keys()), required=True)
    p.add_argument("--config", type=str, default=None, help="Optional recommendation JSON config")
    p.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON containing data_root and tokenizer_root")
    p.add_argument("--data-root", type=Path, default=None, help="Root directory containing <dataset>/*.jsonl and *.emb_map.json")
    p.add_argument("--tokenizer-root", type=Path, default=None, help="Root directory containing <dataset>/{item_codes.npy,teacher.pt}")
    p.add_argument("--output-root", type=Path, default=Path("outputs/rec"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--condition", choices=("base", "restd"), default=d.get("condition", "restd"))
    p.add_argument("--seed", type=int, default=int(d.get("seed", 42)))
    p.add_argument("--epochs", type=int, default=int(d.get("epochs", 0)))
    p.add_argument("--patience", type=int, default=int(d.get("patience", 0)))
    p.add_argument("--beams", type=int, default=int(d.get("beams", 0)))
    p.add_argument("--batch-size", type=int, default=int(d.get("batch_size", 256)))
    p.add_argument("--eval-batch", type=int, default=int(d.get("eval_batch", 256)))
    p.add_argument("--max-history", type=int, default=int(d.get("max_history", 50)))
    p.add_argument("--lr", type=float, default=float(d.get("lr", 0.002)))
    p.add_argument("--head-lr-mult", type=float, default=float(d.get("head_lr_mult", 1.0)))
    p.add_argument("--weight-decay", type=float, default=float(d.get("weight_decay", 0.05)))
    p.add_argument("--dropout", type=float, default=float(d.get("dropout", 0.1)))
    p.add_argument("--label-smoothing", type=float, default=float(d.get("label_smoothing", 0.0)))
    p.add_argument("--grad-clip", type=float, default=float(d.get("grad_clip", 1.0)))
    p.add_argument("--lr-warmup-steps", type=int, default=int(d.get("lr_warmup_steps", 500)))
    p.add_argument("--aux-warmup-steps", type=int, default=int(d.get("aux_warmup_steps", 1000)))
    p.add_argument("--lambda-max", type=float, default=float(d.get("lambda_max", 0.2)))
    p.add_argument("--cap", type=float, default=float(d.get("cap", 0.0)), help="0.0 = uncapped, >0 = fraction of CE")
    p.add_argument("--rho", type=float, default=float(d.get("rho", 0.7)))
    p.add_argument("--tau-mode", choices=("calibrated", "fixed"), default=d.get("tau_mode", "calibrated"))
    p.add_argument("--tau-teacher", type=float, default=float(d.get("tau_teacher", 0.2)))
    p.add_argument("--tau-student", type=float, default=float(d.get("tau_student", 0.0)))
    p.add_argument("--target-entropy", type=float, default=float(d.get("target_entropy", 1.5)))
    p.add_argument("--student-tau-mult", type=float, default=float(d.get("student_tau_mult", 1.0)))
    p.add_argument("--epsilon-floor", type=float, default=float(d.get("epsilon_floor", 0.1)))
    p.add_argument("--target-margin", type=float, default=float(d.get("target_margin", 0.001)))
    p.add_argument("--head-hidden", type=int, default=int(d.get("head_hidden", 64)))
    p.add_argument("--head-style", choices=("prenorm", "postnorm", "esci"), default=d.get("head_style", "esci"))
    p.add_argument("--val-start-epoch", type=int, default=int(d.get("val_start_epoch", 1)))
    p.add_argument("--eval-every", type=int, default=int(d.get("eval_every", 1)))
    p.add_argument("--init-checkpoint", type=str, default="")
    p.add_argument("--no-decay-norms", dest="no_decay_norms", action="store_true", default=bool(d.get("no_decay_norms", False)))
    p.add_argument("--decay-norms", dest="no_decay_norms", action="store_false")
    p.add_argument("--no-decay-embed", dest="no_decay_embed", action="store_true", default=bool(d.get("no_decay_embed", False)))
    p.add_argument("--decay-embed", dest="no_decay_embed", action="store_false")
    p.add_argument("--beta1", type=float, default=float(d.get("beta1", 0.9)))
    p.add_argument("--beta2", type=float, default=float(d.get("beta2", 0.999)))
    p.add_argument("--adam-eps", type=float, default=float(d.get("adam_eps", 1e-8)))
    p.add_argument("--min-lr-ratio", type=float, default=float(d.get("min_lr_ratio", 0.0)))
    p.add_argument("--ema-decay", type=float, default=float(d.get("ema_decay", 0.0)))
    p.add_argument("--ema-start-step", type=int, default=int(d.get("ema_start_step", -1)))
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--allow-custom-data", action="store_true")
    args = p.parse_args(argv)

    ep, pat, bm, _ = PRESETS[args.dataset]
    if args.epochs <= 0:
        args.epochs = ep
    if args.patience <= 0:
        args.patience = pat
    if args.beams <= 0:
        args.beams = bm
    if args.output is None:
        args.output = Path(args.output_root) / args.dataset / f"seed{args.seed}"
    return args


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
