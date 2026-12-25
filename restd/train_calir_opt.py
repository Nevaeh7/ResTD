#!/usr/bin/env python3
"""Unified single-stage ResTD trainer for ESCI generative retrieval (US, ES, JP).

Trains the latent-category T5/mT5 generative retriever with multi-horizon
collision-aware residual trajectory distillation (ResTD, H=4; auxiliary heads
discarded after training), false-negative-free multi-positive prefix SID
cross-entropy, in-split negative margins, ESCI grade weighting, training-only
multi-view catalog item-to-SID indexing, R-Drop regularization, and EMA.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoConfig, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from .common import config_for
from .esci_data import (
    ESCI_GRADED,
    FastESCICatalogTrie,
    build_esci_queries_test,
    load_locale_bundle,
    load_sid_vocab_table,
    parse_sid_codes,
)
from .eval_fast_esci import evaluate_esci_fast
from .modeling import RetrievalMT5, RetrievalT5
from .triton_restd import (
    apply_paper_collision_correction,
    calibrate_catalog_temperatures,
    sqdist_fp32,
    sqdist_kl_per_sample,
)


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


def _fn_mask_bias(eta: float) -> float:
    if eta <= 0.0:
        return 0.0
    if eta >= 1.0 - 1e-7:
        return -1e9
    return float(math.log(1.0 - eta))


class _ChunkedMaskedWeightedLinearCE(torch.autograd.Function):
    """Exact FP32 linear + FNF-masked + per-token weighted CE in chunks (zero [N, V] storage, mT5 safe)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        tok_weights: torch.Tensor | None,
        mask_ids: torch.Tensor | None,
        mask_bias: float,
        label_smoothing: float,
        chunk_size: int,
    ):
        N, D = hidden.shape
        valid_mask = labels.ne(-100)
        if tok_weights is not None:
            eff_w = torch.where(
                valid_mask,
                tok_weights.float(),
                torch.zeros_like(tok_weights, dtype=torch.float32),
            )
        else:
            eff_w = valid_mask.to(torch.float32)
        denom = eff_w.sum().clamp_min(1e-8)

        total_loss = hidden.new_zeros((), dtype=torch.float32)
        h_mat = hidden.detach()
        w_mat = weight.detach()
        mm_dtype = (
            h_mat.dtype if h_mat.dtype in (torch.bfloat16, torch.float16) else w_mat.dtype
        )
        w_mm = w_mat.to(mm_dtype)
        use_mask = (mask_ids is not None) and (mask_bias != 0.0)

        with torch.no_grad():
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                logits_c = F.linear(h_mat[s:e].to(mm_dtype), w_mm).float()
                if use_mask:
                    m_c = mask_ids[s:e]
                    m_valid = m_c.ge(0)
                    if m_valid.any():
                        logits_c.scatter_add_(
                            1,
                            m_c.clamp_min(0),
                            torch.where(m_valid, mask_bias, 0.0).to(logits_c.dtype),
                        )
                loss_vec = F.cross_entropy(
                    logits_c,
                    labels[s:e],
                    ignore_index=-100,
                    reduction="none",
                    label_smoothing=label_smoothing,
                )
                total_loss = total_loss + (loss_vec * eff_w[s:e]).sum()

        ctx.save_for_backward(
            hidden,
            weight,
            labels,
            eff_w,
            denom,
            mask_ids
            if use_mask
            else torch.empty(0, device=hidden.device, dtype=torch.long),
        )
        ctx.use_mask = use_mask
        ctx.mask_bias = float(mask_bias)
        ctx.label_smoothing = float(label_smoothing)
        ctx.chunk_size = int(chunk_size)
        return total_loss / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, labels, eff_w, denom, mask_ids = ctx.saved_tensors
        use_mask = ctx.use_mask
        mask_bias = ctx.mask_bias
        ls = ctx.label_smoothing
        chunk_size = ctx.chunk_size
        N, D = hidden.shape
        V = weight.shape[0]
        scale = grad_output.float() / denom

        mm_dtype = (
            hidden.dtype
            if hidden.dtype in (torch.bfloat16, torch.float16)
            else weight.dtype
        )
        w_mm = weight.detach().to(mm_dtype)
        grad_h = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_w = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )

        with torch.no_grad():
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                h_c = hidden[s:e].detach().to(mm_dtype)
                y_c = labels[s:e]
                w_c = eff_w[s:e]
                valid = y_c.ne(-100)
                logits_c = F.linear(h_c, w_mm).float()
                if use_mask:
                    m_c = mask_ids[s:e]
                    m_valid = m_c.ge(0)
                    if m_valid.any():
                        logits_c.scatter_add_(
                            1,
                            m_c.clamp_min(0),
                            torch.where(m_valid, mask_bias, 0.0).to(logits_c.dtype),
                        )
                probs = F.softmax(logits_c, dim=-1)
                if ls > 0.0:
                    probs.sub_(ls / V)
                    safe_y = y_c.masked_fill(~valid, 0)
                    probs.scatter_add_(
                        1,
                        safe_y.unsqueeze(1),
                        torch.where(valid, -(1.0 - ls), 0.0)
                        .unsqueeze(1)
                        .to(probs.dtype),
                    )
                else:
                    safe_y = y_c.masked_fill(~valid, 0)
                    probs.scatter_add_(
                        1,
                        safe_y.unsqueeze(1),
                        torch.where(valid, -1.0, 0.0).unsqueeze(1).to(probs.dtype),
                    )
                probs.mul_((w_c * scale).unsqueeze(1))
                d_logits = probs.to(mm_dtype)
                if grad_h is not None:
                    grad_h[s:e] = (d_logits @ w_mm).to(hidden.dtype)
                if grad_w is not None:
                    grad_w.add_((d_logits.T @ h_c).float())

        if grad_w is not None:
            grad_w = grad_w.to(weight.dtype)
        return grad_h, grad_w, None, None, None, None, None, None


def chunked_masked_weighted_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    tok_weights: torch.Tensor | None = None,
    mask_ids: torch.Tensor | None = None,
    mask_bias: float = 0.0,
    label_smoothing: float = 0.0,
    chunk_size: int = 512,
) -> torch.Tensor:
    flat_h = hidden.reshape(-1, hidden.size(-1))
    flat_y = labels.reshape(-1)
    flat_w = tok_weights.reshape(-1) if tok_weights is not None else None
    flat_m = mask_ids.reshape(-1, mask_ids.size(-1)) if mask_ids is not None else None
    return _ChunkedMaskedWeightedLinearCE.apply(
        flat_h,
        weight,
        flat_y,
        flat_w,
        flat_m,
        float(mask_bias),
        float(label_smoothing),
        int(chunk_size),
    )


def unchunked_masked_weighted_ce(
    lm_head: nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    tok_weights: torch.Tensor | None = None,
    mask_ids: torch.Tensor | None = None,
    mask_bias: float = 0.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    logits = lm_head(hidden).float()  # [B, 5, V]
    B, T, V = logits.shape
    flat_logits = logits.reshape(B * T, V)
    flat_y = labels.reshape(B * T)
    if mask_ids is not None and mask_bias != 0.0:
        flat_m = mask_ids.reshape(B * T, -1)
        m_valid = flat_m.ge(0)
        if m_valid.any():
            flat_logits = flat_logits.scatter_add(
                1,
                flat_m.clamp_min(0),
                torch.where(m_valid, mask_bias, 0.0).to(flat_logits.dtype),
            )
    if tok_weights is None:
        return F.cross_entropy(
            flat_logits, flat_y, ignore_index=-100, label_smoothing=label_smoothing
        )
    loss_vec = F.cross_entropy(
        flat_logits,
        flat_y,
        ignore_index=-100,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    valid = flat_y.ne(-100)
    eff_w = torch.where(
        valid, tok_weights.reshape(B * T).float(), torch.zeros_like(loss_vec)
    )
    return (loss_vec * eff_w).sum() / eff_w.sum().clamp_min(1e-8)


def build_esci_train_val_enriched(
    bundle: dict[str, Any],
    *,
    val_ratio: float = 0.0,
    split_seed: int = 42,
    latent_token_length: int = 3,
    fn_mask_mode: str = "all_pos",
    max_sib_mask: int = 36,
    max_neg_cats: int = 16,
    mined_hn_file: str = "",
    mined_hn_same_max: int = 12,
    mined_hn_diff_max: int = 8,
    mined_hn_cat_max: int = 6,
):
    """Build enriched ESCI training rows with FNF sibling masks + official in-split I hard negatives."""
    droot = bundle["droot"]
    ds = bundle["dataset"]
    indices = bundle["indices"]
    pid2idx = bundle["product_id_to_index"]
    idx2cat = bundle["index_to_category"]

    with (droot / f"{ds}.train.json").open("r", encoding="utf-8") as f:
        train_raw = json.load(f)

    all_queries = sorted(train_raw.keys())
    val_q_set: set[str] = set()
    if val_ratio > 0.0:
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(len(all_queries))
        n_val = max(1, int(round(len(all_queries) * val_ratio)))
        val_q_set = {all_queries[i] for i in perm[:n_val]}

    train_rows: list[dict[str, Any]] = []
    val_queries: list[dict[str, Any]] = []

    mined_by_q: dict[str, dict[str, Any]] = {}
    if mined_hn_file:
        m_blob = torch.load(mined_hn_file, map_location="cpu", weights_only=False)
        mined_by_q = m_blob.get("by_query", {})

    q_same_cat_negs: list[list[tuple[int, int, int, int]]] = []
    q_diff_cat_negs: list[list[tuple[int, int, int, int]]] = []
    q_neg_leaf_cats: list[list[int]] = []
    q_lower_grade_sids: list[list[tuple[int, int, int, int]]] = []

    stats = {
        "train_queries": 0,
        "q_with_sid_hn": 0,
        "q_with_same_cat_hn": 0,
        "q_with_diff_cat_hn": 0,
        "q_with_neg_cat_hn": 0,
        "q_with_grade_pref": 0,
        "total_same_cat_hn": 0,
        "total_diff_cat_hn": 0,
        "mined_queries_matched": 0,
    }

    for query, docs in train_raw.items():
        rel_items = []
        neg_items = []
        cates_group = []
        pos_leaf_set: set[int] = set()
        pos_binary: set[str] = set()
        pos_graded: dict[str, float] = {}
        first_cate = None

        for pid, label in docs:
            item_idx = int(pid2idx[str(pid)])
            sid_toks = indices[str(item_idx)]
            sid_str = "".join(sid_toks)
            cate = idx2cat.get(sid_str, [])
            if label in ESCI_GRADED:
                if first_cate is None:
                    first_cate = cate
                codes = parse_sid_codes(sid_toks)
                c3 = cate[:latent_token_length]
                rel_items.append((item_idx, codes, sid_str, c3, ESCI_GRADED[label]))
                if c3 and c3 not in cates_group:
                    cates_group.append(c3)
                if len(c3) >= latent_token_length:
                    pos_leaf_set.add(int(c3[latent_token_length - 1]))
                pos_binary.add(sid_str)
                pos_graded[sid_str] = max(
                    pos_graded.get(sid_str, 0.0), float(ESCI_GRADED[label])
                )
            elif label == "I":
                codes = parse_sid_codes(sid_toks)
                leaf_c = (
                    int(cate[latent_token_length - 1])
                    if len(cate) >= latent_token_length
                    else -1
                )
                neg_items.append((codes, sid_str, leaf_c))

        if not rel_items:
            continue
        if query in val_q_set:
            if first_cate is not None and len(first_cate) >= latent_token_length:
                val_queries.append(
                    {
                        "query": "<retrieval>" + query,
                        "raw_query": query,
                        "pos_binary": pos_binary,
                        "pos_graded": pos_graded,
                    }
                )
            continue

        q_id = len(q_same_cat_negs)
        stats["train_queries"] += 1

        same_negs: list[tuple[int, int, int, int]] = []
        diff_negs: list[tuple[int, int, int, int]] = []
        neg_lc_set: list[int] = []
        seen_neg_codes: set[tuple[int, int, int, int]] = set()
        for codes, sid_str, leaf_c in neg_items:
            if sid_str in pos_binary:
                continue
            if codes not in seen_neg_codes:
                seen_neg_codes.add(codes)
                if leaf_c in pos_leaf_set:
                    same_negs.append(codes)
                else:
                    diff_negs.append(codes)
            if (
                leaf_c >= 0
                and leaf_c not in pos_leaf_set
                and leaf_c not in neg_lc_set
            ):
                if len(neg_lc_set) < max_neg_cats:
                    neg_lc_set.append(leaf_c)

        # Optionally merge train-query self-mined catalog hard negatives (strictly excluding positives).
        if mined_by_q:
            m_rec = mined_by_q.get(query)
            if m_rec:
                stats["mined_queries_matched"] += 1
                pos_codes_set = {codes for _, codes, _, _, _ in rel_items}
                for codes in m_rec.get("same", [])[:mined_hn_same_max]:
                    c_t = tuple(int(x) for x in codes)
                    if c_t not in pos_codes_set and c_t not in seen_neg_codes:
                        seen_neg_codes.add(c_t)
                        same_negs.append(c_t)
                for codes in m_rec.get("diff", [])[:mined_hn_diff_max]:
                    c_t = tuple(int(x) for x in codes)
                    if c_t not in pos_codes_set and c_t not in seen_neg_codes:
                        seen_neg_codes.add(c_t)
                        diff_negs.append(c_t)
                for lc in m_rec.get("neg_cats", [])[:mined_hn_cat_max]:
                    lci = int(lc)
                    if lci >= 0 and lci not in pos_leaf_set and lci not in neg_lc_set:
                        if len(neg_lc_set) < max_neg_cats:
                            neg_lc_set.append(lci)

        # Per-query lower-grade (S/C, rel_grade < 3) positive SIDs for gentle E > S/C preference.
        has_exact = any(gr == 3 for _, _, _, _, gr in rel_items)
        low_sids: list[tuple[int, int, int, int]] = []
        if has_exact:
            seen_low: set[tuple[int, int, int, int]] = set()
            exact_codes = {codes for _, codes, _, _, gr in rel_items if gr == 3}
            for _, codes, _, _, gr in rel_items:
                if gr < 3 and codes not in exact_codes and codes not in seen_low:
                    seen_low.add(codes)
                    low_sids.append(codes)
        q_lower_grade_sids.append(low_sids)
        if low_sids:
            stats["q_with_grade_pref"] += 1

        q_same_cat_negs.append(same_negs)
        q_diff_cat_negs.append(diff_negs)
        q_neg_leaf_cats.append(neg_lc_set)
        if same_negs or diff_negs:
            stats["q_with_sid_hn"] += 1
        if same_negs:
            stats["q_with_same_cat_hn"] += 1
            stats["total_same_cat_hn"] += len(same_negs)
        if diff_negs:
            stats["q_with_diff_cat_hn"] += 1
            stats["total_diff_cat_hn"] += len(diff_negs)
        if neg_lc_set:
            stats["q_with_neg_cat_hn"] += 1

        pref_max_grade: list[dict[tuple[int, ...], dict[int, int]]] = [
            defaultdict(dict) for _ in range(4)
        ]
        for _, codes, _, _, gr in rel_items:
            for d in range(4):
                pref = codes[:d]
                prev = pref_max_grade[d][pref].get(codes[d], 0)
                if gr > prev:
                    pref_max_grade[d][pref][codes[d]] = gr

        for item_idx, codes, sid_str, cate, rel_grade in rel_items:
            sibs = []
            for d in range(4):
                pref = codes[:d]
                code_grades = pref_max_grade[d][pref]
                if fn_mask_mode == "geq_grade":
                    s_list = [
                        c
                        for c, g in code_grades.items()
                        if c != codes[d] and g >= rel_grade
                    ]
                else:
                    s_list = [c for c in code_grades.keys() if c != codes[d]]
                if len(s_list) > max_sib_mask:
                    s_list = s_list[:max_sib_mask]
                sibs.append(s_list)

            train_rows.append(
                {
                    "query": "<retrieval>" + query,
                    "q_id": q_id,
                    "item_idx": item_idx,
                    "sid_codes": codes,
                    "cate": cate,
                    "group_cates": cates_group,
                    "rel_grade": rel_grade,
                    "sib_codes": sibs,
                }
            )

    hn_pools = {
        "same_cat_negs": q_same_cat_negs,
        "diff_cat_negs": q_diff_cat_negs,
        "neg_leaf_cats": q_neg_leaf_cats,
        "lower_grade_sids": q_lower_grade_sids,
        "stats": stats,
    }
    return train_rows, val_queries, hn_pools


class FastESCICalirOptDataset:
    """GPU-resident store for enriched ESCI query pairs + optional DSI catalog indexing pool."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        hn_pools: dict[str, Any],
        tokenizer,
        sid_vocab_table: np.ndarray,
        *,
        grade_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        max_q_len: int = 96,
        max_group: int = 32,
        max_sib_mask: int = 36,
        max_neg_cats: int = 16,
        need_fnf: bool = False,
        need_hn_sid: bool = False,
        need_hn_cat: bool = False,
        need_grade_pref: bool = False,
        hn_same_cat_prob: float = 0.75,
    ):
        n = len(rows)
        self.n = n
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.retrieval_id = tokenizer.encode("<retrieval>", add_special_tokens=False)[0]
        self.sid_vocab_table = sid_vocab_table
        self.need_fnf = need_fnf
        self.need_hn_sid = need_hn_sid
        self.need_hn_cat = need_hn_cat
        self.need_grade_pref = need_grade_pref
        self.hn_same_cat_prob = float(hn_same_cat_prob)
        self.max_sib_mask = max_sib_mask

        unique_q = list({r["query"] for r in rows})
        q_enc_map: dict[str, list[int]] = {}
        for q in unique_q:
            q_enc_map[q] = tokenizer.encode(q, max_length=max_q_len, truncation=True)

        lens = np.array([len(q_enc_map[r["query"]]) for r in rows], dtype=np.int32)
        actual_max_len = int(lens.max())
        input_ids = np.full((n, actual_max_len), self.pad_id, dtype=np.int32)
        labels = np.empty((n, 5), dtype=np.int32)
        sid_codes = np.empty((n, 4), dtype=np.int16)
        cat_labels = np.full((n, 3), -100, dtype=np.int32)
        grp_labels = np.full((n, 3, max_group), -100, dtype=np.int32)
        item_idx = np.empty((n,), dtype=np.int32)
        q_ids = np.empty((n,), dtype=np.int32)
        is_exact = np.zeros((n,), dtype=np.bool_)
        sample_w = np.ones((n,), dtype=np.float32)

        gw_map = {
            3: float(grade_weights[0]),
            2: float(grade_weights[1]),
            1: float(grade_weights[2]),
        }
        sib_codes_arr = (
            np.full((n, 4, max_sib_mask), -1, dtype=np.int16) if need_fnf else None
        )

        for i, r in enumerate(rows):
            toks = q_enc_map[r["query"]]
            input_ids[i, : len(toks)] = toks
            c0, c1, c2, c3 = r["sid_codes"]
            sid_codes[i] = (c0, c1, c2, c3)
            labels[i, 0] = sid_vocab_table[0, c0]
            labels[i, 1] = sid_vocab_table[1, c1]
            labels[i, 2] = sid_vocab_table[2, c2]
            labels[i, 3] = sid_vocab_table[3, c3]
            labels[i, 4] = self.eos_id
            cat = r["cate"]
            for s in range(min(3, len(cat))):
                cat_labels[i, s] = cat[s]
            gc = r["group_cates"]
            for s in range(3):
                vals = []
                for g in gc:
                    if len(g) > s and g[s] not in vals:
                        vals.append(g[s])
                        if len(vals) >= max_group:
                            break
                if vals:
                    grp_labels[i, s, : len(vals)] = vals
            item_idx[i] = r["item_idx"]
            q_ids[i] = r["q_id"]
            is_exact[i] = int(r["rel_grade"]) == 3
            sample_w[i] = gw_map.get(int(r["rel_grade"]), 1.0)
            if sib_codes_arr is not None:
                for d in range(4):
                    sc = r["sib_codes"][d]
                    if sc:
                        sib_codes_arr[i, d, : len(sc)] = sc

        if float(sample_w.mean()) > 0:
            sample_w = sample_w / float(sample_w.mean())

        self.lens = lens
        self.input_ids = torch.from_numpy(input_ids).to(torch.int32)
        self.labels = torch.from_numpy(labels).to(torch.int32)
        self.sid_codes = torch.from_numpy(sid_codes).to(torch.int16)
        self.cat_labels = torch.from_numpy(cat_labels).to(torch.int32)
        self.grp_labels = torch.from_numpy(grp_labels).to(torch.int32)
        self.item_idx = torch.from_numpy(item_idx).to(torch.int32)
        self.q_ids = torch.from_numpy(q_ids).to(torch.int32)
        self.is_exact = torch.from_numpy(is_exact)
        self.sample_w = torch.from_numpy(sample_w).to(torch.float32)
        self.sib_codes = (
            torch.from_numpy(sib_codes_arr).to(torch.int16)
            if sib_codes_arr is not None
            else None
        )

        n_q = len(hn_pools["same_cat_negs"])
        if need_hn_sid:
            same_list = hn_pools["same_cat_negs"]
            diff_list = hn_pools["diff_cat_negs"]
            same_off = np.zeros(n_q, dtype=np.int32)
            same_cnt = np.zeros(n_q, dtype=np.int32)
            diff_off = np.zeros(n_q, dtype=np.int32)
            diff_cnt = np.zeros(n_q, dtype=np.int32)
            same_flat: list[tuple[int, int, int, int]] = []
            diff_flat: list[tuple[int, int, int, int]] = []
            for qi in range(n_q):
                same_off[qi] = len(same_flat)
                same_cnt[qi] = len(same_list[qi])
                same_flat.extend(same_list[qi])
                diff_off[qi] = len(diff_flat)
                diff_cnt[qi] = len(diff_list[qi])
                diff_flat.extend(diff_list[qi])
            if not same_flat:
                same_flat = [(0, 0, 0, 0)]
            if not diff_flat:
                diff_flat = [(0, 0, 0, 0)]
            self.hn_same_off = torch.from_numpy(same_off)
            self.hn_same_cnt = torch.from_numpy(same_cnt)
            self.hn_same_pool = torch.tensor(same_flat, dtype=torch.int16)
            self.hn_diff_off = torch.from_numpy(diff_off)
            self.hn_diff_cnt = torch.from_numpy(diff_cnt)
            self.hn_diff_pool = torch.tensor(diff_flat, dtype=torch.int16)
        else:
            self.hn_same_off = None

        if need_hn_cat:
            nlc = np.full((n_q, max_neg_cats), -1, dtype=np.int32)
            for qi, lst in enumerate(hn_pools["neg_leaf_cats"]):
                if lst:
                    nlc[qi, : len(lst)] = lst
            self.q_neg_leaf_cats = torch.from_numpy(nlc)
        else:
            self.q_neg_leaf_cats = None

        if need_grade_pref and "lower_grade_sids" in hn_pools:
            low_list = hn_pools["lower_grade_sids"]
            gp_off = np.zeros(n_q, dtype=np.int32)
            gp_cnt = np.zeros(n_q, dtype=np.int32)
            gp_flat: list[tuple[int, int, int, int]] = []
            for qi in range(n_q):
                gp_off[qi] = len(gp_flat)
                gp_cnt[qi] = len(low_list[qi])
                gp_flat.extend(low_list[qi])
            if not gp_flat:
                gp_flat = [(0, 0, 0, 0)]
            self.gp_off = torch.from_numpy(gp_off)
            self.gp_cnt = torch.from_numpy(gp_cnt)
            self.gp_pool = torch.tensor(gp_flat, dtype=torch.int16)
        else:
            self.gp_off = None

        self._on_gpu = False

    def to_device(self, device: torch.device) -> None:
        self.input_ids = self.input_ids.to(device)
        self.labels = self.labels.to(device)
        self.sid_codes = self.sid_codes.to(device)
        self.cat_labels = self.cat_labels.to(device)
        self.grp_labels = self.grp_labels.to(device)
        self.item_idx = self.item_idx.to(device)
        self.q_ids = self.q_ids.to(device)
        self.is_exact = self.is_exact.to(device)
        self.sample_w = self.sample_w.to(device)
        if self.sib_codes is not None:
            self.sib_codes = self.sib_codes.to(device)
        if self.hn_same_off is not None:
            self.hn_same_off = self.hn_same_off.to(device)
            self.hn_same_cnt = self.hn_same_cnt.to(device)
            self.hn_same_pool = self.hn_same_pool.to(device)
            self.hn_diff_off = self.hn_diff_off.to(device)
            self.hn_diff_cnt = self.hn_diff_cnt.to(device)
            self.hn_diff_pool = self.hn_diff_pool.to(device)
        if self.q_neg_leaf_cats is not None:
            self.q_neg_leaf_cats = self.q_neg_leaf_cats.to(device)
        if self.gp_off is not None:
            self.gp_off = self.gp_off.to(device)
            self.gp_cnt = self.gp_cnt.to(device)
            self.gp_pool = self.gp_pool.to(device)
        self._on_gpu = True

    def sample_hn_sids(
        self, q_ids_b: torch.Tensor, same_cat_prob: float = 0.75
    ) -> torch.Tensor:
        """Vectorized O(1) GPU sampling of 1 official I hard-negative SID per row (-1 if query has none)."""
        B = q_ids_b.shape[0]
        device = q_ids_b.device
        sc = self.hn_same_cnt.index_select(0, q_ids_b)  # [B]
        dc = self.hn_diff_cnt.index_select(0, q_ids_b)  # [B]
        has_s = sc > 0
        has_d = dc > 0
        has_any = has_s | has_d
        pick_s = has_s & ((~has_d) | (torch.rand(B, device=device) < same_cat_prob))

        u_s = torch.floor(torch.rand(B, device=device) * sc.clamp_min(1).float()).long()
        idx_s = self.hn_same_off.index_select(0, q_ids_b).long() + u_s
        codes_s = self.hn_same_pool.index_select(
            0, idx_s.clamp_max(self.hn_same_pool.shape[0] - 1)
        ).long()

        u_d = torch.floor(torch.rand(B, device=device) * dc.clamp_min(1).float()).long()
        idx_d = self.hn_diff_off.index_select(0, q_ids_b).long() + u_d
        codes_d = self.hn_diff_pool.index_select(
            0, idx_d.clamp_max(self.hn_diff_pool.shape[0] - 1)
        ).long()

        chosen = torch.where(pick_s.unsqueeze(1), codes_s, codes_d)
        neg_codes = torch.where(has_any.unsqueeze(1), chosen, torch.full_like(chosen, -1))
        return neg_codes  # [B, 4]

    def get_batch(self, idx: torch.Tensor, device: torch.device):
        raw_l = int(self.lens[idx.numpy()].max())
        max_l = min(self.input_ids.shape[1], ((raw_l + 15) // 16) * 16)
        idx_d = idx.to(device, non_blocking=True) if self._on_gpu else idx
        inp = (
            self.input_ids.index_select(0, idx_d)[:, :max_l]
            .to(device, non_blocking=True)
            .long()
        )
        attn = inp.ne(self.pad_id).long()
        lbl = self.labels.index_select(0, idx_d).to(device, non_blocking=True).long()
        scodes = (
            self.sid_codes.index_select(0, idx_d).to(device, non_blocking=True).long()
        )
        cat = self.cat_labels.index_select(0, idx_d).to(device, non_blocking=True).long()
        grp = self.grp_labels.index_select(0, idx_d).to(device, non_blocking=True).long()
        iid = self.item_idx.index_select(0, idx_d).to(device, non_blocking=True).long()
        sw = self.sample_w.index_select(0, idx_d).to(device, non_blocking=True)
        sib = (
            self.sib_codes.index_select(0, idx_d).to(device, non_blocking=True).long()
            if self.sib_codes is not None
            else None
        )
        q_b = self.q_ids.index_select(0, idx_d).to(device, non_blocking=True).long()
        neg_sid = (
            self.sample_hn_sids(q_b, same_cat_prob=self.hn_same_cat_prob)
            if self.hn_same_off is not None
            else None
        )
        neg_cat = (
            self.q_neg_leaf_cats.index_select(0, q_b)
            .to(device, non_blocking=True)
            .long()
            if self.q_neg_leaf_cats is not None
            else None
        )
        gp_sid = None
        if self.gp_off is not None:
            ex_b = self.is_exact.index_select(0, idx_d).to(device, non_blocking=True)
            gc = self.gp_cnt.index_select(0, q_b)
            ok = ex_b & (gc > 0)
            u_g = torch.floor(
                torch.rand(q_b.shape[0], device=device) * gc.clamp_min(1).float()
            ).long()
            idx_g = self.gp_off.index_select(0, q_b).long() + u_g
            codes_g = self.gp_pool.index_select(
                0, idx_g.clamp_max(self.gp_pool.shape[0] - 1)
            ).long()
            gp_sid = torch.where(ok.unsqueeze(1), codes_g, torch.full_like(codes_g, -1))
        return inp, attn, lbl, scodes, cat, grp, iid, sw, sib, neg_sid, neg_cat, gp_sid


class FastCatalogIndexPool:
    """GPU-resident catalog (esci_{locale}.item.json) with multi-view item phrases and disk cache.

    view_mode="v1": original 4-view whole-word cache.
    view_mode="lower6": 6-view lowercased, punctuation-normalized, short-query + bullet-attribute cache
      aligning catalog text with predominantly lowercase user queries on case-sensitive tokenizers.
    """

    _PUNCT_RE = re.compile(r"[,|()\[\];\{\}\u00ae\u2122\u2022\u00b7\u2013\u2014:\"!?*~`]+")
    _WS_RE = re.compile(r"\s+")

    def __init__(
        self,
        bundle: dict[str, Any],
        tokenizer,
        sid_vocab_table: np.ndarray,
        *,
        max_item_tokens: int = 40,
        max_group: int = 32,
        latent_token_length: int = 3,
        cache_dir: Path | None = None,
        view_mode: str = "v1",
    ):
        droot = bundle["droot"]
        ds = bundle["dataset"]
        indices = bundle["indices"]
        idx2cat = bundle["index_to_category"]
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
        self.max_item_tokens = int(max_item_tokens)
        self.max_group = int(max_group)
        self.view_mode = str(view_mode)

        if cache_dir is None:
            cache_dir = droot / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        sid_tag = bundle["contract"]["sid_sha256"][:12]
        if self.view_mode == "lower6":
            cache_path = (
                cache_dir
                / f"catalog_6view_lower_{ds}_L{self.max_item_tokens}_{sid_tag}.pt"
            )
        else:
            cache_path = (
                cache_dir / f"catalog_4view_{ds}_L{self.max_item_tokens}_{sid_tag}.pt"
            )

        if cache_path.exists():
            blob = torch.load(cache_path, map_location="cpu", weights_only=True)
            self.n = int(blob["n"])
            self.valid_cat_cnt = int(blob["valid_cat_cnt"])
            self.view_ids = blob["view_ids"]
            self.view_lens = blob["view_lens"]
            self.num_views = int(self.view_ids.shape[1])
            self.labels = blob["labels"]
            self.sid_codes = blob["sid_codes"]
            self.cat_labels = blob["cat_labels"]
            self.item_idx = blob["item_idx"]
            return

        with (droot / f"{ds}.item.json").open("r", encoding="utf-8") as f:
            raw_items: dict[str, dict[str, Any]] = json.load(f)

        item_keys = sorted(raw_items.keys(), key=lambda x: int(x))
        n = len(item_keys)
        self.n = n

        valid_cat_cnt = 0
        labels = np.empty((n, 5), dtype=np.int32)
        sid_codes = np.empty((n, 4), dtype=np.int16)
        cat_labels = np.full((n, 3), -100, dtype=np.int32)
        item_idx_arr = np.empty((n,), dtype=np.int32)

        def _clean(val: Any) -> str:
            if val is None:
                return ""
            s = str(val).strip()
            return "" if s.lower() in ("none", "null", "nan") else s

        n_views = 6 if self.view_mode == "lower6" else 4
        views_txt: list[list[str]] = [[] for _ in range(n_views)]
        rng = np.random.default_rng(42)

        def _norm_q(s: str) -> str:
            s = s.lower()
            s = self._PUNCT_RE.sub(" ", s)
            s = s.replace("/", " ").replace(" - ", " ")
            return self._WS_RE.sub(" ", s).strip()

        for i, k in enumerate(item_keys):
            obj = raw_items[k]
            title = _clean(obj.get("product_title"))
            brand = _clean(obj.get("product_brand"))
            color = _clean(obj.get("product_color"))

            if self.view_mode == "lower6":
                t_lo = _norm_q(title)
                b_lo = _norm_q(brand)
                c_lo = _norm_q(color)
                parts = []
                if b_lo and b_lo not in t_lo:
                    parts.append(b_lo)
                if t_lo:
                    parts.append(t_lo)
                if c_lo and c_lo not in t_lo:
                    parts.append(c_lo)
                full_txt = " ".join(parts).strip() or t_lo or "product"
                words = full_txt.split()
                nw = len(words)

                b_toks = set(b_lo.split()) if b_lo else set()
                t_words = t_lo.split() if t_lo else words
                nb_words = [w for w in t_words if w not in b_toks]
                if len(nb_words) < 2:
                    nb_words = t_words
                nnb = len(nb_words)

                v0 = "<retrieval>" + full_txt
                if nw >= 4:
                    k1 = int(rng.integers(3, min(7, nw + 1)))
                    v1 = "<retrieval>" + " ".join(words[:k1])
                else:
                    v1 = v0

                if nnb >= 3:
                    k2 = int(rng.integers(2, min(7, nnb + 1)))
                    s2 = int(rng.integers(0, max(1, nnb - k2 + 1)))
                    v2_str = " ".join(nb_words[s2 : s2 + k2])
                    if c_lo and c_lo not in v2_str and rng.random() < 0.4:
                        v2_str = v2_str + " " + c_lo
                    v2 = "<retrieval>" + v2_str
                else:
                    v2 = v0

                if nw >= 5:
                    n_lead = int(rng.integers(1, 3))
                    lead = words[:n_lead]
                    rest = words[n_lead:]
                    take = min(len(rest), int(rng.integers(2, 5)))
                    pick_idx = sorted(
                        rng.choice(len(rest), size=take, replace=False).tolist()
                    )
                    v3 = "<retrieval>" + " ".join(lead + [rest[j] for j in pick_idx])
                else:
                    v3 = v1

                if nnb >= 3:
                    k4 = int(rng.integers(2, min(5, nnb + 1)))
                    s4_lo = max(0, (nnb - k4) // 2)
                    s4 = int(rng.integers(s4_lo, max(s4_lo + 1, nnb - k4 + 1)))
                    v4 = "<retrieval>" + " ".join(nb_words[s4 : s4 + k4])
                else:
                    v4 = v2

                bullet_raw = _clean(obj.get("product_bullet_point")) or _clean(
                    obj.get("product_description")
                )
                b_attr = _norm_q(bullet_raw[:240]) if bullet_raw else ""
                b_words = b_attr.split()
                if len(b_words) >= 4:
                    head_core = nb_words[: min(3, nnb)]
                    kb = int(rng.integers(3, min(7, len(b_words) + 1)))
                    sb = int(rng.integers(0, max(1, min(20, len(b_words) - kb + 1))))
                    v5 = "<retrieval>" + " ".join(head_core + b_words[sb : sb + kb])
                else:
                    v5 = v3

                views_txt[0].append(v0)
                views_txt[1].append(v1)
                views_txt[2].append(v2)
                views_txt[3].append(v3)
                views_txt[4].append(v4)
                views_txt[5].append(v5)
            else:
                parts = []
                if brand and brand.lower() not in title.lower():
                    parts.append(brand)
                if title:
                    parts.append(title)
                if color and color.lower() not in title.lower():
                    parts.append(color)
                full_txt = " ".join(parts).strip() or title or "product"
                words = full_txt.split()
                nw = len(words)

                # View 0: Full clean title (with brand + color)
                v0 = "<retrieval>" + full_txt

                # View 1: Lead product phrase (brand + first 4..8 whole words)
                if nw >= 6:
                    k1 = int(rng.integers(4, min(9, nw + 1)))
                    v1 = "<retrieval>" + " ".join(words[:k1])
                else:
                    v1 = v0

                # View 2: Query-style contiguous whole-word middle/tail phrase (3..7 words, optionally + color)
                if nw >= 5:
                    k2 = int(rng.integers(3, min(8, nw)))
                    s2 = int(rng.integers(1, max(2, nw - k2 + 1)))
                    v2_str = " ".join(words[s2 : s2 + k2])
                    if (
                        color
                        and color.lower() not in v2_str.lower()
                        and rng.random() < 0.5
                    ):
                        v2_str = v2_str + " " + color
                    v2 = "<retrieval>" + v2_str
                elif len(full_txt) >= 16:
                    half = len(full_txt) // 2
                    v2 = "<retrieval>" + full_txt[: max(8, half)]
                else:
                    v2 = v0

                # View 3: Brand/lead 2 words + compact whole-word subset
                if nw >= 6:
                    lead = words[:2]
                    rest = words[2:]
                    take = min(len(rest), int(rng.integers(2, 6)))
                    pick_idx = sorted(
                        rng.choice(len(rest), size=take, replace=False).tolist()
                    )
                    v3_words = lead + [rest[j] for j in pick_idx]
                    v3 = "<retrieval>" + " ".join(v3_words)
                elif len(full_txt) >= 16:
                    half = len(full_txt) // 2
                    v3 = "<retrieval>" + full_txt[half:]
                else:
                    v3 = v0

                views_txt[0].append(v0)
                views_txt[1].append(v1)
                views_txt[2].append(v2)
                views_txt[3].append(v3)

            idx_i = int(k)
            item_idx_arr[i] = idx_i
            sid_toks = indices[k]
            c0, c1, c2, c3 = parse_sid_codes(sid_toks)
            sid_codes[i] = (c0, c1, c2, c3)
            labels[i, 0] = sid_vocab_table[0, c0]
            labels[i, 1] = sid_vocab_table[1, c1]
            labels[i, 2] = sid_vocab_table[2, c2]
            labels[i, 3] = sid_vocab_table[3, c3]
            labels[i, 4] = self.eos_id
            sid_str = "".join(sid_toks)
            cate = idx2cat.get(sid_str, [])
            if len(cate) >= latent_token_length:
                valid_cat_cnt += 1
                for s in range(latent_token_length):
                    cat_labels[i, s] = int(cate[s])

        view_ids = np.full(
            (n, n_views, self.max_item_tokens), self.pad_id, dtype=np.int32
        )
        view_lens = np.ones((n, n_views), dtype=np.int16)
        self.num_views = n_views
        bs_tok = 8192
        for v in range(n_views):
            txts = views_txt[v]
            for s in range(0, n, bs_tok):
                enc = tokenizer(
                    txts[s : s + bs_tok],
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_item_tokens,
                )["input_ids"]
                for j, ids in enumerate(enc):
                    L = min(len(ids), self.max_item_tokens)
                    view_ids[s + j, v, :L] = ids[:L]
                    view_lens[s + j, v] = L

        self.valid_cat_cnt = valid_cat_cnt
        self.view_ids = torch.from_numpy(view_ids).to(torch.int32)
        self.view_lens = torch.from_numpy(view_lens).to(torch.int16)
        self.labels = torch.from_numpy(labels).to(torch.int32)
        self.sid_codes = torch.from_numpy(sid_codes).to(torch.int16)
        self.cat_labels = torch.from_numpy(cat_labels).to(torch.int32)
        self.item_idx = torch.from_numpy(item_idx_arr).to(torch.int32)

        tmp_p = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        torch.save(
            {
                "n": self.n,
                "valid_cat_cnt": self.valid_cat_cnt,
                "view_ids": self.view_ids,
                "view_lens": self.view_lens,
                "labels": self.labels,
                "sid_codes": self.sid_codes,
                "cat_labels": self.cat_labels,
                "item_idx": self.item_idx,
            },
            tmp_p,
        )
        os.replace(tmp_p, cache_path)

    def to_device(self, device: torch.device) -> None:
        self.view_ids = self.view_ids.to(device)
        self.view_lens = self.view_lens.to(device)
        self.labels = self.labels.to(device)
        self.sid_codes = self.sid_codes.to(device)
        self.cat_labels = self.cat_labels.to(device)
        self.item_idx = self.item_idx.to(device)

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        item_loss_weight: float = 1.0,
        two_views: bool = False,
    ):
        idx = torch.randint(0, self.n, (batch_size,), device=device)
        nv = self.num_views
        v1 = torch.randint(0, nv, (batch_size,), device=device)
        rows_ar = torch.arange(batch_size, device=device)
        sub_v = self.view_ids.index_select(0, idx)
        sub_l = self.view_lens.index_select(0, idx)
        raw1 = sub_v[rows_ar, v1]
        max_l1 = min(
            self.max_item_tokens,
            ((int(sub_l[rows_ar, v1].max().item()) + 15) // 16) * 16,
        )
        inp1 = raw1[:, :max_l1].long()
        attn1 = inp1.ne(self.pad_id).long()

        inp2, attn2 = None, None
        if two_views:
            v2 = (v1 + torch.randint(1, nv, (batch_size,), device=device)) % nv
            raw2 = sub_v[rows_ar, v2]
            max_l2 = min(
                self.max_item_tokens,
                ((int(sub_l[rows_ar, v2].max().item()) + 15) // 16) * 16,
            )
            inp2 = raw2[:, :max_l2].long()
            attn2 = inp2.ne(self.pad_id).long()

        lbl = self.labels.index_select(0, idx).long()
        scodes = self.sid_codes.index_select(0, idx).long()
        cat = self.cat_labels.index_select(0, idx).long()
        grp = torch.full(
            (batch_size, 3, self.max_group), -100, dtype=torch.long, device=device
        )
        grp[:, :, 0] = cat
        iid = self.item_idx.index_select(0, idx).long()
        sw = torch.full(
            (batch_size,), float(item_loss_weight), dtype=torch.float32, device=device
        )
        return inp1, attn1, inp2, attn2, lbl, scodes, cat, grp, iid, sw


def _pad_cat_dim1(a: torch.Tensor, b: torch.Tensor, pad_val: int) -> torch.Tensor:
    la, lb = a.shape[1], b.shape[1]
    if la == lb:
        return torch.cat([a, b], dim=0)
    m = max(la, lb)
    if la < m:
        a = F.pad(a, (0, m - la), value=pad_val)
    if lb < m:
        b = F.pad(b, (0, m - lb), value=pad_val)
    return torch.cat([a, b], dim=0)


def _slice_encoder_decoder_cache(
    pkv: EncoderDecoderCache, idx: torch.Tensor
) -> EncoderDecoderCache:
    """Create a fresh, gradient-preserving EncoderDecoderCache sliced by batch indices."""
    sac = DynamicCache()
    cac = DynamicCache()
    src_sa = pkv.self_attention_cache
    src_ca = pkv.cross_attention_cache
    if hasattr(src_sa, "layers"):
        for l_idx, layer in enumerate(src_sa.layers):
            sac.update(
                layer.keys.index_select(0, idx),
                layer.values.index_select(0, idx),
                l_idx,
            )
        for l_idx, layer in enumerate(src_ca.layers):
            cac.update(
                layer.keys.index_select(0, idx),
                layer.values.index_select(0, idx),
                l_idx,
            )
    else:
        for l_idx in range(len(src_sa.key_cache)):
            sac.update(
                src_sa.key_cache[l_idx].index_select(0, idx),
                src_sa.value_cache[l_idx].index_select(0, idx),
                l_idx,
            )
        for l_idx in range(len(src_ca.key_cache)):
            cac.update(
                src_ca.key_cache[l_idx].index_select(0, idx),
                src_ca.value_cache[l_idx].index_select(0, idx),
                l_idx,
            )
    return EncoderDecoderCache(sac, cac)


class PureResTDESCIHeads(nn.Module):
    """Multi-horizon ResTD projection heads for ESCI (H=4, L=4)."""

    def __init__(
        self,
        codebooks: list[torch.Tensor],
        d_model: int,
        horizon: int = 4,
        tau_students: list[float] | None = None,
        rho: float = 0.7,
        use_triton: bool = False,
        head_style: str = "esci",
    ):
        super().__init__()
        cb_stack = torch.stack(
            [c.detach().float() for c in codebooks], dim=0
        ).contiguous()
        self.register_buffer("books", cb_stack, persistent=False)
        self.register_buffer(
            "cb_norm2", cb_stack.square().sum(dim=-1).contiguous(), persistent=False
        )
        rq_dim = int(cb_stack.shape[-1])
        self.horizon = int(horizon)
        self.tau_students = tau_students or [0.2] * 4
        self.rho = float(rho)
        self.use_triton = bool(use_triton)
        if head_style == "paper":
            hid = max(1, d_model // 2)
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, hid),
                        nn.GELU(),
                        nn.Linear(hid, rq_dim),
                    )
                    for _ in range(self.horizon)
                ]
            )
        else:
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, d_model),
                        nn.GELU(),
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, rq_dim),
                    )
                    for _ in range(self.horizon)
                ]
            )
        self.norm_factor = sum((4 - s) * (self.rho**s) for s in range(self.horizon))

    def forward(self, sid_hidden: torch.Tensor, teacher_q: torch.Tensor):
        h = sid_hidden[:, :4, :].float()
        B = h.shape[0]
        projs = [self.heads[s](h[:, : 4 - s, :]) for s in range(self.horizon)]
        total = h.sum() * 0.0
        for lvl in range(4):
            u_parts = []
            w_list = []
            for s in range(min(self.horizon, lvl + 1)):
                t = lvl - s
                u_parts.append(projs[s][:, t, :])
                w_list.append(self.rho**s)
            if not u_parts:
                continue
            k = len(u_parts)
            u_cat = torch.cat(u_parts, dim=0) if k > 1 else u_parts[0]
            q_cat = (
                teacher_q[:, lvl, :].repeat(k, 1) if k > 1 else teacher_q[:, lvl, :]
            )
            kl_all = (
                sqdist_kl_per_sample(
                    u_cat,
                    self.books[lvl],
                    self.cb_norm2[lvl],
                    q_cat,
                    self.tau_students[lvl],
                    use_triton=self.use_triton,
                )
                .view(k, B)
                .mean(dim=1)
            )
            for idx_w, w in enumerate(w_list):
                total = total + w * kl_all[idx_w]
        return total / self.norm_factor


class CaLIROptResTDWrapper(nn.Module):
    """ResTD training wrapper with multi-positive prefix SID CE, negative margins, and R-Drop."""

    def __init__(
        self,
        backbone: nn.Module,
        rt_heads: PureResTDESCIHeads | None,
        *,
        alpha: float = 0.1,
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        cat_label_smoothing: float = 0.0,
        contra_mode: str = "full_class",
        contra_temp: float = 0.1,
        cat_mp_weight: float = 0.0,
        cat_step_weights: tuple[float, ...] = (1.0, 1.0, 1.0),
        rdrop_cat: float = 0.0,
        rdrop_sid: float = 0.0,
        fn_mask_eta: float = 0.0,
        hard_neg_weight: float = 0.0,
        hard_neg_beta: float = 2.0,
        hard_neg_margin: float = 0.25,
        hard_neg_cat_weight: float = 0.0,
        hard_neg_cat_margin: float = 1.0,
        grade_pref_weight: float = 0.0,
        grade_pref_beta: float = 1.5,
        grade_pref_margin: float = 0.15,
        sid_vocab_table: np.ndarray,
        use_chunked_ce: bool = True,
        ce_chunk_size: int = 512,
    ):
        super().__init__()
        self.backbone = backbone
        self.rt_heads = rt_heads
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.label_smoothing = float(label_smoothing)
        self.cat_label_smoothing = float(cat_label_smoothing)
        self.contra_mode = str(contra_mode)
        self.contra_temp = float(contra_temp)
        self.cat_mp_weight = float(cat_mp_weight)
        self.cat_step_weights = tuple(float(x) for x in cat_step_weights)
        self.rdrop_cat = float(rdrop_cat)
        self.rdrop_sid = float(rdrop_sid)
        self.fn_mask_eta = float(fn_mask_eta)
        self.fn_mask_bias = _fn_mask_bias(self.fn_mask_eta)
        self.hard_neg_weight = float(hard_neg_weight)
        self.hard_neg_beta = float(hard_neg_beta)
        self.hard_neg_margin = float(hard_neg_margin)
        self.hard_neg_cat_weight = float(hard_neg_cat_weight)
        self.hard_neg_cat_margin = float(hard_neg_cat_margin)
        self.grade_pref_weight = float(grade_pref_weight)
        self.grade_pref_beta = float(grade_pref_beta)
        self.grade_pref_margin = float(grade_pref_margin)
        self.register_buffer(
            "sid_vocab_gpu", torch.from_numpy(sid_vocab_table).long(), persistent=False
        )
        self.use_chunked_ce = bool(use_chunked_ce)
        self.ce_chunk_size = int(ce_chunk_size)
        self.tie_scale = (
            (backbone.model_dim**-0.5) if backbone.config.tie_word_embeddings else 1.0
        )

    def _convert_sib_codes_to_vocab_mask(
        self, sib_codes: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Map [B, 4, K] code indices (0..255, -1 pad) -> [B, 5, K] vocab IDs (-1 pad for EOS step 4)."""
        if sib_codes is None or self.fn_mask_bias == 0.0:
            return None
        B, _, K = sib_codes.shape
        out = torch.full((B, 5, K), -1, dtype=torch.long, device=sib_codes.device)
        for d in range(4):
            sc = sib_codes[:, d, :]
            valid = sc.ge(0)
            vids = self.sid_vocab_gpu[d][sc.clamp_min(0)]
            out[:, d, :] = torch.where(valid, vids, torch.full_like(vids, -1))
        return out

    def _single_pass(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        sid_codes: torch.Tensor,
        category_labels: torch.Tensor,
        group_category_labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        sib_codes: torch.Tensor | None = None,
        neg_sid_codes: torch.Tensor | None = None,
        neg_leaf_cats: torch.Tensor | None = None,
        gp_sid_codes: torch.Tensor | None = None,
        hn_scale: float = 0.0,
        compute_full_lm: bool = True,
        lm_slice_b: int = 0,
        hn_slice_b: int = 0,
    ):
        bb = self.backbone
        use_cuda_bf16 = input_ids.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
            dec_input_ids = bb._shift_right(labels)
            dec_embeds = bb.shared(dec_input_ids)
            cat_loss = input_ids.new_zeros((), dtype=torch.float32)
            contra_loss = input_ids.new_zeros((), dtype=torch.float32)
            hn_sid_loss = input_ids.new_zeros((), dtype=torch.float32)
            hn_cat_loss = input_ids.new_zeros((), dtype=torch.float32)
            gp_loss = input_ids.new_zeros((), dtype=torch.float32)
            hn_acc = input_ids.new_zeros((), dtype=torch.float32)
            hn_gap = input_ids.new_zeros((), dtype=torch.float32)

            enc_out = bb.encoder(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=True
            )
            enc_h = enc_out.last_hidden_state

            cur_embeds = dec_embeds[:, 0:1, :]
            pkv = None
            step_states = []
            for step_i in range(bb.num_latent_steps):
                dec_out = bb.decoder(
                    inputs_embeds=cur_embeds,
                    past_key_values=pkv,
                    encoder_hidden_states=enc_h,
                    encoder_attention_mask=attention_mask,
                    use_cache=True,
                    return_dict=True,
                )
                last_h = dec_out.last_hidden_state
                pkv = dec_out.past_key_values
                step_states.append(last_h.squeeze(1))
                cur_embeds = last_h
            first_sid_h = cur_embeds  # [B_all, 1, D]

            # Slice a fresh cache for hard-negative + E>S/C preference scoring before rem_out mutates pkv.
            pkv_pair = None
            pair_idx = None
            pair_codes = None
            n_hn_rows = 0
            n_gp_rows = 0
            n_hn_scope = hn_slice_b if hn_slice_b > 0 else input_ids.shape[0]
            hn_idx_t = None
            neg_codes_sub = None
            if (
                self.training
                and self.hard_neg_weight > 0.0
                and hn_scale > 0.0
                and neg_sid_codes is not None
            ):
                valid_hn = neg_sid_codes[:n_hn_scope, 0].ge(0)
                if valid_hn.any():
                    hn_idx_t = valid_hn.nonzero(as_tuple=True)[0]
                    neg_codes_sub = neg_sid_codes[:n_hn_scope].index_select(0, hn_idx_t)
                    n_hn_rows = int(hn_idx_t.shape[0])
            gp_idx_t = None
            gp_codes_sub = None
            if (
                self.training
                and self.grade_pref_weight > 0.0
                and hn_scale > 0.0
                and gp_sid_codes is not None
            ):
                valid_gp = gp_sid_codes[:n_hn_scope, 0].ge(0)
                if valid_gp.any():
                    gp_idx_t = valid_gp.nonzero(as_tuple=True)[0]
                    gp_codes_sub = gp_sid_codes[:n_hn_scope].index_select(0, gp_idx_t)
                    n_gp_rows = int(gp_idx_t.shape[0])
            if n_hn_rows > 0 and n_gp_rows > 0:
                pair_idx = torch.cat([hn_idx_t, gp_idx_t], dim=0)
                pair_codes = torch.cat([neg_codes_sub, gp_codes_sub], dim=0)
                pkv_pair = _slice_encoder_decoder_cache(pkv, pair_idx)
            elif n_hn_rows > 0:
                pair_idx = hn_idx_t
                pair_codes = neg_codes_sub
                pkv_pair = _slice_encoder_decoder_cache(pkv, pair_idx)
            elif n_gp_rows > 0:
                pair_idx = gp_idx_t
                pair_codes = gp_codes_sub
                pkv_pair = _slice_encoder_decoder_cache(pkv, pair_idx)

            rem_out = bb.decoder(
                inputs_embeds=dec_embeds[:, 1:, :],
                past_key_values=pkv,
                encoder_hidden_states=enc_h,
                encoder_attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            sid_hidden = torch.cat(
                [first_sid_h, rem_out.last_hidden_state], dim=1
            )  # [B_all, 5, D]

            last_step_logits = None
            for step_i in range(bb.num_latent_steps):
                cur_state = step_states[step_i]
                step_logits, step_q_emb = bb.category_heads[step_i](cur_state)
                if step_i == bb.num_latent_steps - 1:
                    last_step_logits = step_logits
                sw = (
                    self.cat_step_weights[step_i]
                    if step_i < len(self.cat_step_weights)
                    else 1.0
                )
                if self.alpha > 0.0 and sw > 0.0:
                    logits_f = step_logits.float()
                    cat_tgt = category_labels[:, step_i]
                    if self.cat_mp_weight > 0.0:
                        lp_cat = F.log_softmax(logits_f, dim=-1)
                        g_ids_c = group_category_labels[:, step_i, :]
                        valid_gc = g_ids_c.ne(-100)
                        safe_gc = g_ids_c.masked_fill(~valid_gc, 0)
                        valid_fc = valid_gc.to(lp_cat.dtype)
                        cnt_gc = valid_fc.sum(dim=1)
                        has_gc = cnt_gc > 0
                        mp_per_q = -(lp_cat.gather(1, safe_gc) * valid_fc).sum(
                            dim=1
                        ) / cnt_gc.clamp_min(1.0)
                        if self.cat_label_smoothing > 0.0:
                            mp_per_q = (
                                1.0 - self.cat_label_smoothing
                            ) * mp_per_q - self.cat_label_smoothing * lp_cat.mean(
                                dim=-1
                            )
                        has_gc_f = has_gc.to(lp_cat.dtype)
                        mp_ce = (mp_per_q * has_gc_f).sum() / has_gc_f.sum().clamp_min(
                            1.0
                        )
                        if self.cat_mp_weight < 1.0:
                            sp_ce = torch.nan_to_num(
                                F.cross_entropy(
                                    logits_f,
                                    cat_tgt,
                                    ignore_index=-100,
                                    label_smoothing=self.cat_label_smoothing,
                                ),
                                nan=0.0,
                            )
                            step_cat_loss = (
                                1.0 - self.cat_mp_weight
                            ) * sp_ce + self.cat_mp_weight * mp_ce
                        else:
                            step_cat_loss = mp_ce
                        cat_loss = cat_loss + sw * torch.nan_to_num(
                            step_cat_loss, nan=0.0
                        )
                    else:
                        cat_ce = F.cross_entropy(
                            logits_f,
                            cat_tgt,
                            ignore_index=-100,
                            label_smoothing=self.cat_label_smoothing,
                        )
                        cat_loss = cat_loss + sw * torch.nan_to_num(cat_ce, nan=0.0)
                if self.beta > 0.0 and sw > 0.0:
                    g_ids = group_category_labels[:, step_i, :]
                    valid_g = g_ids.ne(-100)
                    q_norm = F.normalize(step_q_emb.float(), dim=-1)
                    if self.contra_mode == "full_class":
                        w_norm = F.normalize(
                            bb.category_heads[step_i].classifier.weight.float(), dim=-1
                        )
                        sim_all = (q_norm @ w_norm.T) / self.contra_temp
                        safe_g = g_ids.masked_fill(~valid_g, 0)
                        lp = F.log_softmax(sim_all, dim=1)
                        valid_f = valid_g.to(lp.dtype)
                        contra_loss = (
                            contra_loss
                            - sw
                            * (lp.gather(1, safe_g) * valid_f).sum()
                            / valid_f.sum().clamp_min(1.0)
                        )
                    else:
                        w_norm = F.normalize(
                            bb.category_heads[step_i].classifier.weight.float(), dim=-1
                        )
                        sim_all = (q_norm @ w_norm.T) / self.contra_temp
                        row_idx, col_idx = valid_g.nonzero(as_tuple=True)
                        if row_idx.numel() > 0:
                            cids = g_ids[row_idx, col_idx]
                            logits_v = sim_all[:, cids]
                            lp = F.log_softmax(logits_v, dim=1)
                            pos_lp = lp[
                                row_idx,
                                torch.arange(row_idx.numel(), device=row_idx.device),
                            ]
                            contra_loss = contra_loss - sw * pos_lp.mean()

            if (
                self.training
                and self.hard_neg_cat_weight > 0.0
                and hn_scale > 0.0
                and neg_leaf_cats is not None
                and last_step_logits is not None
            ):
                n_cat_scope = hn_slice_b if hn_slice_b > 0 else input_ids.shape[0]
                nlc = neg_leaf_cats[:n_cat_scope]
                valid_nc = nlc.ge(0)
                cat_tgt_leaf = category_labels[:n_cat_scope, bb.num_latent_steps - 1]
                row_ok = valid_nc.any(dim=1) & cat_tgt_leaf.ge(0)
                if row_ok.any():
                    z_leaf = last_step_logits[:n_cat_scope][row_ok].float()
                    tgt_ok = cat_tgt_leaf[row_ok]
                    nlc_ok = nlc[row_ok]
                    vnc_ok = valid_nc[row_ok]
                    z_pos = z_leaf.gather(1, tgt_ok.unsqueeze(1)).squeeze(1)
                    z_neg = z_leaf.gather(1, nlc_ok.clamp_min(0)).masked_fill(
                        ~vnc_ok, -1e9
                    )
                    z_neg_hard = torch.logsumexp(z_neg, dim=1)
                    hn_cat_loss = F.softplus(
                        z_neg_hard - z_pos + self.hard_neg_cat_margin
                    ).mean()

            scaled_h = sid_hidden * self.tie_scale if self.tie_scale != 1.0 else sid_hidden

            if pkv_pair is not None and pair_idx is not None and pair_codes is not None:
                pair_tok_012 = torch.stack(
                    [
                        self.sid_vocab_gpu[0][pair_codes[:, 0]],
                        self.sid_vocab_gpu[1][pair_codes[:, 1]],
                        self.sid_vocab_gpu[2][pair_codes[:, 2]],
                    ],
                    dim=1,
                )
                pair_dec_emb = bb.shared(pair_tok_012)
                pair_rem = bb.decoder(
                    inputs_embeds=pair_dec_emb,
                    past_key_values=pkv_pair,
                    encoder_hidden_states=enc_h.index_select(0, pair_idx),
                    encoder_attention_mask=attention_mask.index_select(0, pair_idx),
                    use_cache=False,
                    return_dict=True,
                )
                pair_sid_h = torch.cat(
                    [first_sid_h.index_select(0, pair_idx), pair_rem.last_hidden_state],
                    dim=1,
                )
                if self.tie_scale != 1.0:
                    pair_sid_h = pair_sid_h * self.tie_scale
                pos_sid_h = scaled_h.index_select(0, pair_idx)[:, :4, :]
                pos_codes_sub = sid_codes.index_select(0, pair_idx)

                w_lm = bb.lm_head.weight
                s_pos = pos_sid_h.new_zeros((pair_idx.shape[0],), dtype=torch.float32)
                s_alt = pos_sid_h.new_zeros((pair_idx.shape[0],), dtype=torch.float32)
                for d in range(4):
                    w_d = w_lm.index_select(0, self.sid_vocab_gpu[d]).float()  # [256, D]
                    lp_p = F.log_softmax(F.linear(pos_sid_h[:, d, :].float(), w_d), dim=-1)
                    lp_a = F.log_softmax(
                        F.linear(pair_sid_h[:, d, :].float(), w_d), dim=-1
                    )
                    s_pos = s_pos + lp_p.gather(1, pos_codes_sub[:, d : d + 1]).squeeze(1)
                    s_alt = s_alt + lp_a.gather(1, pair_codes[:, d : d + 1]).squeeze(1)
                diff_all = 0.25 * (s_pos - s_alt)
                if n_hn_rows > 0:
                    diff_hn = diff_all[:n_hn_rows]
                    hn_sid_loss = -F.logsigmoid(
                        self.hard_neg_beta * (diff_hn - self.hard_neg_margin)
                    ).mean()
                    hn_acc = (diff_hn > 0).float().mean().detach()
                    hn_gap = diff_hn.mean().detach()
                if n_gp_rows > 0:
                    diff_gp = diff_all[n_hn_rows : n_hn_rows + n_gp_rows]
                    gp_loss = -F.logsigmoid(
                        self.grade_pref_beta * (diff_gp - self.grade_pref_margin)
                    ).mean()

            lm_loss = None
            if compute_full_lm:
                lm_h = scaled_h[:lm_slice_b] if lm_slice_b > 0 else scaled_h
                lm_lbl = labels[:lm_slice_b] if lm_slice_b > 0 else labels
                lm_sw = None
                if sample_weights is not None:
                    sw_s = (
                        sample_weights[:lm_slice_b] if lm_slice_b > 0 else sample_weights
                    )
                    lm_sw = sw_s.unsqueeze(1).expand(-1, lm_lbl.shape[1])
                lm_mask = None
                if sib_codes is not None and self.fn_mask_bias != 0.0:
                    sc_s = sib_codes[:lm_slice_b] if lm_slice_b > 0 else sib_codes
                    lm_mask = self._convert_sib_codes_to_vocab_mask(sc_s)

                if self.use_chunked_ce:
                    lm_loss = chunked_masked_weighted_ce(
                        lm_h,
                        bb.lm_head.weight,
                        lm_lbl,
                        tok_weights=lm_sw,
                        mask_ids=lm_mask,
                        mask_bias=self.fn_mask_bias,
                        label_smoothing=self.label_smoothing,
                        chunk_size=self.ce_chunk_size,
                    )
                else:
                    lm_loss = unchunked_masked_weighted_ce(
                        bb.lm_head,
                        lm_h,
                        lm_lbl,
                        tok_weights=lm_sw,
                        mask_ids=lm_mask,
                        mask_bias=self.fn_mask_bias,
                        label_smoothing=self.label_smoothing,
                    )

        return (
            lm_loss,
            cat_loss,
            contra_loss,
            hn_sid_loss,
            hn_cat_loss,
            gp_loss,
            hn_acc,
            hn_gap,
            sid_hidden,
            scaled_h,
            last_step_logits,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        sid_codes: torch.Tensor,
        category_labels: torch.Tensor,
        group_category_labels: torch.Tensor,
        teacher_q: torch.Tensor | None,
        lambda_rt: float,
        cap_ratio: float,
        rdrop_scale: float = 1.0,
        hn_scale: float = 1.0,
        sample_weights: torch.Tensor | None = None,
        sib_codes: torch.Tensor | None = None,
        neg_sid_codes: torch.Tensor | None = None,
        neg_leaf_cats: torch.Tensor | None = None,
        gp_sid_codes: torch.Tensor | None = None,
        input_ids_v2: torch.Tensor | None = None,
        attention_mask_v2: torch.Tensor | None = None,
    ):
        use_rdrop = (
            self.training
            and rdrop_scale > 0.0
            and (self.rdrop_cat > 0.0 or self.rdrop_sid > 0.0)
        )
        do_lm2 = int(self.backbone.config.vocab_size) <= 65536
        B = input_ids.shape[0]

        if use_rdrop and self.contra_mode == "full_class":
            if input_ids_v2 is not None and attention_mask_v2 is not None:
                inp2 = _pad_cat_dim1(
                    input_ids,
                    input_ids_v2,
                    pad_val=int(self.backbone.config.pad_token_id or 0),
                )
                attn2 = _pad_cat_dim1(attention_mask, attention_mask_v2, pad_val=0)
            else:
                inp2 = torch.cat([input_ids, input_ids], dim=0)
                attn2 = torch.cat([attention_mask, attention_mask], dim=0)
            lbl2 = torch.cat([labels, labels], dim=0)
            sc2 = torch.cat([sid_codes, sid_codes], dim=0)
            cat2_l = torch.cat([category_labels, category_labels], dim=0)
            grp2_l = torch.cat([group_category_labels, group_category_labels], dim=0)
            sw2 = (
                torch.cat([sample_weights, sample_weights], dim=0)
                if sample_weights is not None
                else None
            )
            sib2 = (
                torch.cat([sib_codes, sib_codes], dim=0)
                if sib_codes is not None
                else None
            )

            (
                lm_loss,
                cat_loss,
                contra_loss,
                hn_sid_loss,
                hn_cat_loss,
                gp_loss,
                hn_acc,
                hn_gap,
                sid_h_2b,
                scaled_h_2b,
                last_cat_2b,
            ) = self._single_pass(
                inp2,
                attn2,
                lbl2,
                sc2,
                cat2_l,
                grp2_l,
                sample_weights=sw2,
                sib_codes=sib2,
                neg_sid_codes=neg_sid_codes,
                neg_leaf_cats=neg_leaf_cats,
                gp_sid_codes=gp_sid_codes,
                hn_scale=hn_scale,
                compute_full_lm=True,
                lm_slice_b=(0 if do_lm2 else B),
                hn_slice_b=B,
            )
            rt_loss = lm_loss.new_zeros(())
            if self.rt_heads is not None and teacher_q is not None and lambda_rt > 0.0:
                tq2 = torch.cat([teacher_q, teacher_q], dim=0)
                rt_loss = self.rt_heads(sid_h_2b[:, :4, :], tq2)

            rdrop_loss = lm_loss.new_zeros(())
            if self.rdrop_cat > 0.0 and last_cat_2b is not None:
                last_cat1, last_cat2 = last_cat_2b.chunk(2, dim=0)
                lp1 = F.log_softmax(last_cat1.float(), dim=-1)
                lp2 = F.log_softmax(last_cat2.float(), dim=-1)
                kl_cat = 0.5 * (
                    F.kl_div(lp1, lp2, log_target=True, reduction="batchmean")
                    + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean")
                )
                rdrop_loss = rdrop_loss + (self.rdrop_cat * rdrop_scale) * kl_cat
            if self.rdrop_sid > 0.0:
                w_lm = self.backbone.lm_head.weight
                kl_sid = lm_loss.new_zeros(())
                for d in range(4):
                    w_d = w_lm.index_select(0, self.sid_vocab_gpu[d])
                    z_2b = F.linear(scaled_h_2b[:, d, :].float(), w_d.float())
                    z1, z2 = z_2b.chunk(2, dim=0)
                    lp1 = F.log_softmax(z1, dim=-1)
                    lp2 = F.log_softmax(z2, dim=-1)
                    kl_sid = kl_sid + 0.5 * (
                        F.kl_div(lp1, lp2, log_target=True, reduction="batchmean")
                        + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean")
                    )
                rdrop_loss = rdrop_loss + (self.rdrop_sid * rdrop_scale) * (0.25 * kl_sid)
        else:
            (
                lm_loss,
                cat_loss,
                contra_loss,
                hn_sid_loss,
                hn_cat_loss,
                gp_loss,
                hn_acc,
                hn_gap,
                sid_hidden,
                scaled_h,
                last_cat1,
            ) = self._single_pass(
                input_ids,
                attention_mask,
                labels,
                sid_codes,
                category_labels,
                group_category_labels,
                sample_weights=sample_weights,
                sib_codes=sib_codes,
                neg_sid_codes=neg_sid_codes,
                neg_leaf_cats=neg_leaf_cats,
                gp_sid_codes=gp_sid_codes,
                hn_scale=hn_scale,
                compute_full_lm=True,
            )
            rt_loss = lm_loss.new_zeros(())
            if self.rt_heads is not None and teacher_q is not None and lambda_rt > 0.0:
                rt_loss = self.rt_heads(sid_hidden[:, :4, :], teacher_q)
            rdrop_loss = lm_loss.new_zeros(())
            if use_rdrop:
                inp_b = input_ids_v2 if input_ids_v2 is not None else input_ids
                attn_b = (
                    attention_mask_v2 if attention_mask_v2 is not None else attention_mask
                )
                lm2, cat2, con2, _, _, _, _, _, sid_h2, scaled_h2, last_cat2 = (
                    self._single_pass(
                        inp_b,
                        attn_b,
                        labels,
                        sid_codes,
                        category_labels,
                        group_category_labels,
                        sample_weights=sample_weights,
                        sib_codes=sib_codes,
                        compute_full_lm=do_lm2,
                    )
                )
                if do_lm2 and lm2 is not None:
                    lm_loss = 0.5 * (lm_loss + lm2)
                cat_loss = 0.5 * (cat_loss + cat2)
                contra_loss = 0.5 * (contra_loss + con2)
                if (
                    self.rt_heads is not None
                    and teacher_q is not None
                    and lambda_rt > 0.0
                ):
                    rt2 = self.rt_heads(sid_h2[:, :4, :], teacher_q)
                    rt_loss = 0.5 * (rt_loss + rt2)
                if (
                    self.rdrop_cat > 0.0
                    and last_cat1 is not None
                    and last_cat2 is not None
                ):
                    lp1 = F.log_softmax(last_cat1.float(), dim=-1)
                    lp2 = F.log_softmax(last_cat2.float(), dim=-1)
                    kl_cat = 0.5 * (
                        F.kl_div(lp1, lp2, log_target=True, reduction="batchmean")
                        + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean")
                    )
                    rdrop_loss = rdrop_loss + (self.rdrop_cat * rdrop_scale) * kl_cat
                if self.rdrop_sid > 0.0:
                    w_lm = self.backbone.lm_head.weight
                    kl_sid = lm_loss.new_zeros(())
                    for d in range(4):
                        w_d = w_lm.index_select(0, self.sid_vocab_gpu[d])
                        z1 = F.linear(scaled_h[:, d, :].float(), w_d.float())
                        z2 = F.linear(scaled_h2[:, d, :].float(), w_d.float())
                        lp1 = F.log_softmax(z1, dim=-1)
                        lp2 = F.log_softmax(z2, dim=-1)
                        kl_sid = kl_sid + 0.5 * (
                            F.kl_div(lp1, lp2, log_target=True, reduction="batchmean")
                            + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean")
                        )
                    rdrop_loss = rdrop_loss + (self.rdrop_sid * rdrop_scale) * (
                        0.25 * kl_sid
                    )

        gr_loss = (
            lm_loss
            + self.alpha * cat_loss
            + self.beta * contra_loss
            + rdrop_loss
            + (self.hard_neg_weight * hn_scale) * hn_sid_loss
            + (self.hard_neg_cat_weight * hn_scale) * hn_cat_loss
            + (self.grade_pref_weight * hn_scale) * gp_loss
        )

        w_rt = lm_loss.new_zeros(())
        if self.rt_heads is not None and teacher_q is not None and lambda_rt > 0.0:
            if cap_ratio > 0.0:
                cap = (
                    cap_ratio
                    * lm_loss.detach().clamp_min(0.0)
                    / (lambda_rt * rt_loss.detach()).clamp_min(1e-12)
                )
                eff_lam = lambda_rt * torch.minimum(lm_loss.new_tensor(1.0), cap).detach()
            else:
                eff_lam = lambda_rt
            w_rt = eff_lam * rt_loss

        total_loss = gr_loss + w_rt
        return (
            total_loss,
            lm_loss.detach(),
            cat_loss.detach(),
            contra_loss.detach(),
            rt_loss.detach(),
            w_rt.detach(),
            hn_sid_loss.detach(),
            hn_cat_loss.detach(),
            gp_loss.detach(),
            hn_acc,
            hn_gap,
        )


@torch.no_grad()
def build_esci_teachers(
    cache_dir: Path,
    *,
    tau_mode: str,
    tau_teacher: float,
    target_entropy: float,
    epsilon_floor: float,
    target_margin: float,
    device: torch.device,
):
    res_np = np.load(cache_dir / "residual_trace.fp16.npy")
    sid_np = np.load(cache_dir / "sid_numeric.int16.npy")
    cb_raw = torch.load(cache_dir / "codebooks.pt", map_location="cpu", weights_only=True)
    if isinstance(cb_raw, dict):
        cb_raw = cb_raw["codebooks"]
    codebooks = [
        c.detach().float().contiguous()
        for c in (cb_raw.unbind(0) if isinstance(cb_raw, torch.Tensor) else cb_raw)
    ]
    residuals = torch.from_numpy(np.array(res_np, dtype=np.float32))
    sids = torch.from_numpy(np.array(sid_np, dtype=np.int64))
    assert len(codebooks) == 4 and residuals.shape[1] == 5

    if tau_mode == "calibrated":
        taus = calibrate_catalog_temperatures(
            residuals.to(device),
            [c.to(device) for c in codebooks],
            target_entropy=target_entropy,
            skip_zero_row=False,
        )
    elif tau_mode == "fixed":
        taus = [float(tau_teacher)] * 4
    else:
        raise ValueError(f"Unknown tau_mode={tau_mode}")

    n_items = residuals.shape[0]
    teachers_fp16 = torch.empty((n_items, 4, 256), dtype=torch.float16, device=device)
    raw_ent, corr_ent, mean_eps = [0.0] * 4, [0.0] * 4, [0.0] * 4
    chunk = 16384
    cb_gpu = [c.to(device) for c in codebooks]
    for s in range(0, n_items, chunk):
        e = min(s + chunk, n_items)
        r_b = residuals[s:e].to(device)
        sid_b = sids[s:e].to(device)
        for lvl in range(4):
            d2 = sqdist_fp32(r_b[:, lvl], cb_gpu[lvl])
            raw_q = F.softmax(-d2 / taus[lvl], dim=-1)
            raw_ent[lvl] += float(
                -(raw_q * raw_q.clamp_min(1e-12).log()).sum(-1).sum().item()
            )
            q, eps = apply_paper_collision_correction(
                raw_q,
                sid_b[:, lvl],
                epsilon_floor=epsilon_floor,
                target_margin=target_margin,
            )
            corr_ent[lvl] += float(-(q * q.clamp_min(1e-12).log()).sum(-1).sum().item())
            mean_eps[lvl] += float(eps.sum().item())
            teachers_fp16[s:e, lvl, :] = q.half()

    audit = {
        "tau_mode": tau_mode,
        "tau_teachers": taus,
        "raw_entropy": [x / n_items for x in raw_ent],
        "corrected_entropy": [x / n_items for x in corr_ent],
        "mean_eps": [x / n_items for x in mean_eps],
    }
    return teachers_fp16, codebooks, audit


def _read_local_config_json(source: str) -> dict[str, Any]:
    src_path = Path(source)
    cfg_file = src_path / "config.json"
    if src_path.is_dir() and cfg_file.is_file():
        return json.loads(cfg_file.read_text(encoding="utf-8"))
    return {}


def build_backbone_and_tokenizer(
    args: argparse.Namespace, bundle: dict[str, Any], device: torch.device
):
    asset = bundle["asset"]
    cls = RetrievalT5 if args.locale == "us" else RetrievalMT5
    if args.init_mode == "calir":
        if not args.init_checkpoint:
            raise ValueError("--init-checkpoint is required when --init-mode calir")
        src = str(args.init_checkpoint)
        raw_cfg = _read_local_config_json(src)
        config = AutoConfig.from_pretrained(src)
        if "tie_word_embeddings" in raw_cfg:
            config.tie_word_embeddings = bool(raw_cfg["tie_word_embeddings"])
        if args.dropout >= 0:
            config.dropout_rate = args.dropout
        tokenizer = AutoTokenizer.from_pretrained(src, model_max_length=512)
        if len(tokenizer) < int(config.vocab_size):
            tokenizer.add_tokens(bundle["new_tokens"])
        model = cls.from_pretrained(
            src,
            config=config,
            latent_token_length=3,
            num_categories_list=bundle["num_categories_list"],
            alpha=args.alpha,
            beta=args.beta,
        ).to(device)
    elif args.init_mode == "pretrained":
        src = str(args.base_model or asset["pretrained"])
        raw_cfg = _read_local_config_json(src)
        config = AutoConfig.from_pretrained(src)
        if args.force_tie_embeddings:
            config.tie_word_embeddings = True
        elif "tie_word_embeddings" in raw_cfg:
            config.tie_word_embeddings = bool(raw_cfg["tie_word_embeddings"])
        if args.dropout >= 0:
            config.dropout_rate = args.dropout
        tokenizer = AutoTokenizer.from_pretrained(src, model_max_length=512)
        tokenizer.add_tokens(bundle["new_tokens"])
        model = cls.from_pretrained(
            src,
            config=config,
            latent_token_length=3,
            num_categories_list=bundle["num_categories_list"],
            alpha=args.alpha,
            beta=args.beta,
        )
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        if config.tie_word_embeddings:
            model.tie_weights()
        model = model.to(device)
    else:
        raise ValueError(args.init_mode)

    if args.cat_dropout >= 0:
        for ch in model.category_heads:
            for mod in ch.modules():
                if isinstance(mod, nn.Dropout):
                    mod.p = args.cat_dropout
    if args.enc_dropout >= 0:
        for mod in model.encoder.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = args.enc_dropout
    if args.dec_dropout >= 0:
        for mod in model.decoder.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = args.dec_dropout
    return model, tokenizer


class ESCIModelEMA:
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


def run(args: argparse.Namespace) -> Path:
    t0_wall = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    is_main = local_rank == 0
    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for training; pass --device cpu only for tiny tests")
        device = torch.device("cuda", local_rank)

    # Keep effective global batch matched when running on fewer GPUs unless --grad-accum was explicit.
    if args.grad_accum <= 0:
        target_gb = int(getattr(args, "target_global_batch", 0) or 0)
        denom = args.batch_size * world_size
        if target_gb > 0 and denom > 0:
            args.grad_accum = max(1, round(target_gb / denom))
            actual_gb = denom * args.grad_accum
            if is_main and actual_gb != target_gb:
                print(
                    f"[warn] target_global_batch={target_gb} is not divisible by "
                    f"batch_size*world_size={denom}; using grad_accum={args.grad_accum} "
                    f"(effective global_batch={actual_gb})",
                    flush=True,
                )
        else:
            args.grad_accum = 1

    seed_all(args.seed)
    output = Path(args.output)
    if is_main:
        output.mkdir(parents=True, exist_ok=True)

    bundle = load_locale_bundle(
        args.locale,
        data_root=args.data_root,
        index_file=args.index_file,
        residual_cache=args.residual_cache,
        base_model=args.base_model,
    )
    model, tokenizer = build_backbone_and_tokenizer(args, bundle, device)
    sid_vocab_table, _ = load_sid_vocab_table(tokenizer, bundle["indices"])

    grade_w = tuple(float(x.strip()) for x in args.grade_weights.split(",") if x.strip())
    assert len(grade_w) == 3, f"--grade-weights must have 3 values (E,S,C), got {grade_w}"

    need_fnf = args.fn_mask_eta > 0.0
    need_hn_sid = args.hard_neg_weight > 0.0
    need_hn_cat = args.hard_neg_cat_weight > 0.0
    need_grade_pref = args.grade_pref_weight > 0.0

    train_rows, val_queries, hn_pools = build_esci_train_val_enriched(
        bundle,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        fn_mask_mode=args.fn_mask_mode,
        max_sib_mask=args.max_sib_mask,
        mined_hn_file=args.mined_hn_file,
        mined_hn_same_max=args.mined_hn_same_max,
        mined_hn_diff_max=args.mined_hn_diff_max,
        mined_hn_cat_max=args.mined_hn_cat_max,
    )
    sample_weights = None
    if args.query_balance_gamma > 0.0:
        q_counts = Counter(r["query"] for r in train_rows)
        sample_weights = torch.tensor(
            [
                1.0 / (float(q_counts[r["query"]]) ** args.query_balance_gamma)
                for r in train_rows
            ],
            dtype=torch.float64,
        )

    train_ds = FastESCICalirOptDataset(
        train_rows,
        hn_pools,
        tokenizer,
        sid_vocab_table,
        grade_weights=grade_w,
        max_q_len=args.max_q_len,
        max_group=args.max_group,
        max_sib_mask=args.max_sib_mask,
        need_fnf=need_fnf,
        need_hn_sid=need_hn_sid,
        need_hn_cat=need_hn_cat,
        need_grade_pref=need_grade_pref,
        hn_same_cat_prob=args.hard_neg_same_cat_prob,
    )
    train_ds.to_device(device)

    catalog_pool = None
    if args.item_index_ratio > 0.0:
        cat_cache_dir = Path(args.catalog_cache_dir) if args.catalog_cache_dir else None
        if is_ddp:
            # Rank 0 builds the deterministic catalog view cache once; other ranks load after barrier.
            if is_main:
                catalog_pool = FastCatalogIndexPool(
                    bundle,
                    tokenizer,
                    sid_vocab_table,
                    max_item_tokens=args.item_max_tokens,
                    max_group=args.max_group,
                    cache_dir=cat_cache_dir,
                    view_mode=args.catalog_view_mode,
                )
            dist.barrier()
            if not is_main:
                catalog_pool = FastCatalogIndexPool(
                    bundle,
                    tokenizer,
                    sid_vocab_table,
                    max_item_tokens=args.item_max_tokens,
                    max_group=args.max_group,
                    cache_dir=cat_cache_dir,
                    view_mode=args.catalog_view_mode,
                )
        else:
            catalog_pool = FastCatalogIndexPool(
                bundle,
                tokenizer,
                sid_vocab_table,
                max_item_tokens=args.item_max_tokens,
                max_group=args.max_group,
                cache_dir=cat_cache_dir,
                view_mode=args.catalog_view_mode,
            )
        catalog_pool.to_device(device)

    trie = FastESCICatalogTrie(bundle, device) if is_main else None

    teachers_fp16, codebooks, teacher_audit = build_esci_teachers(
        Path(bundle["asset"]["cache"]),
        tau_mode=args.tau_mode,
        tau_teacher=args.tau_teacher,
        target_entropy=args.target_entropy,
        epsilon_floor=args.epsilon_floor,
        target_margin=args.target_margin,
        device=device,
    )
    tau_students = [t * args.student_tau_mult for t in teacher_audit["tau_teachers"]]
    if args.tau_mode == "fixed" and args.tau_student > 0:
        tau_students = [float(args.tau_student)] * 4

    rt_heads = None
    if args.condition == "restd":
        fork_devices = [local_rank] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(args.seed + 9173)
            rt_heads = PureResTDESCIHeads(
                codebooks,
                d_model=int(model.config.d_model),
                horizon=args.horizon,
                tau_students=tau_students,
                rho=args.rho,
                use_triton=False,
                head_style=args.head_style,
            ).to(device)

    auto_chunked = (not args.no_chunked_ce) and (int(model.config.vocab_size) > 65536)
    cat_sw = tuple(
        float(x.strip()) for x in args.cat_step_weights.split(",") if x.strip()
    )
    wrapper = CaLIROptResTDWrapper(
        model,
        rt_heads,
        alpha=args.alpha,
        beta=args.beta,
        label_smoothing=args.label_smoothing,
        cat_label_smoothing=args.cat_label_smoothing,
        contra_mode=args.contra_mode,
        contra_temp=args.contra_temp,
        cat_mp_weight=args.cat_mp_weight,
        cat_step_weights=cat_sw,
        rdrop_cat=args.rdrop_cat,
        rdrop_sid=args.rdrop_sid,
        fn_mask_eta=args.fn_mask_eta,
        hard_neg_weight=args.hard_neg_weight,
        hard_neg_beta=args.hard_neg_beta,
        hard_neg_margin=args.hard_neg_margin,
        hard_neg_cat_weight=args.hard_neg_cat_weight,
        hard_neg_cat_margin=args.hard_neg_cat_margin,
        grade_pref_weight=args.grade_pref_weight,
        grade_pref_beta=args.grade_pref_beta,
        grade_pref_margin=args.grade_pref_margin,
        sid_vocab_table=sid_vocab_table,
        use_chunked_ce=auto_chunked,
        ce_chunk_size=args.ce_chunk_size,
    ).to(device)

    enc_d, enc_nd, cat_d, cat_nd, emb_d, emb_nd, dec_d, dec_nd = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    use_emb_mult = args.embed_lr_mult >= 0.0
    for n, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_emb_param = (
            (n == "shared.weight")
            or n.startswith("shared.")
            or (n == "lm_head.weight")
            or ("embed_tokens" in n)
        )
        is_nd = (
            args.no_decay_norms
            and ((param.ndim < 2) or ("layer_norm" in n) or ("bias" in n))
        ) or (args.no_decay_embeds and is_emb_param)
        if use_emb_mult and (n == "shared.weight" or n.startswith("shared.")):
            (emb_nd if is_nd else emb_d).append(param)
        elif n.startswith("encoder."):
            (enc_nd if is_nd else enc_d).append(param)
        elif n.startswith("category_heads."):
            (cat_nd if is_nd else cat_d).append(param)
        else:
            (dec_nd if is_nd else dec_d).append(param)
    bb_params = enc_d + enc_nd + dec_d + dec_nd + cat_d + cat_nd + emb_d + emb_nd
    rt_d, rt_nd = [], []
    if rt_heads is not None:
        for n, param in rt_heads.named_parameters():
            if not param.requires_grad:
                continue
            is_nd = args.no_decay_norms and (
                (param.ndim < 2) or ("norm" in n) or ("bias" in n)
            )
            (rt_nd if is_nd else rt_d).append(param)
    rt_params = rt_d + rt_nd

    param_groups = []
    for plist, lr_m, wd_v in [
        (dec_d, 1.0, args.weight_decay),
        (dec_nd, 1.0, 0.0),
        (enc_d, args.encoder_lr_mult, args.weight_decay * args.enc_wd_mult),
        (enc_nd, args.encoder_lr_mult, 0.0),
        (cat_d, args.cat_lr_mult, args.weight_decay * args.cat_wd_mult),
        (cat_nd, args.cat_lr_mult, 0.0),
        (emb_d, args.embed_lr_mult if use_emb_mult else 1.0, args.weight_decay),
        (emb_nd, args.embed_lr_mult if use_emb_mult else 1.0, 0.0),
        (rt_d, args.head_lr_mult, args.weight_decay),
        (rt_nd, args.head_lr_mult, 0.0),
    ]:
        if plist:
            param_groups.append(
                {"params": plist, "lr": args.lr * lr_m, "weight_decay": wd_v}
            )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        betas=(0.9, args.beta2),
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    item_end_r = (
        args.item_index_end_ratio
        if args.item_index_end_ratio >= 0.0
        else args.item_index_ratio
    )
    avg_item_r = (
        0.5 * (args.item_index_ratio + item_end_r) if args.item_index_ratio > 0.0 else 0.0
    )
    global_batch = args.batch_size * world_size * args.grad_accum
    steps_per_epoch = math.ceil(
        (train_ds.n / max(1.0 - avg_item_r, 0.25)) / global_batch
    )
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    lr_warmup = (
        args.lr_warmup_steps
        if args.lr_warmup_steps >= 0
        else max(1, int(total_steps * args.warmup_ratio))
    )
    aux_warmup = (
        args.aux_warmup_steps
        if args.aux_warmup_steps >= 0
        else max(1, int(total_steps * args.aux_warmup_ratio))
    )
    hn_warmup = max(1, int(total_steps * args.hard_neg_warmup_ratio))

    if args.min_lr_ratio > 0.0:
        min_r = float(args.min_lr_ratio)

        def _cos_with_floor(cur_step: int) -> float:
            if cur_step < lr_warmup:
                return float(cur_step) / float(max(1, lr_warmup))
            prog = min(
                max(
                    float(cur_step - lr_warmup) / float(max(1, total_steps - lr_warmup)),
                    0.0,
                ),
                1.0,
            )
            return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, _cos_with_floor)
    else:
        schedule = get_cosine_schedule_with_warmup(optimizer, lr_warmup, total_steps)

    ema_eff_decay = (
        (args.ema_decay ** max(1, args.ema_every)) if args.ema_decay > 0.0 else 0.0
    )
    ema = ESCIModelEMA(model, ema_eff_decay) if (is_main and args.ema_decay > 0.0) else None
    ema_start_step = (
        max(lr_warmup, int(total_steps * args.ema_start_ratio))
        if args.ema_start_ratio >= 0.0
        else lr_warmup
    )

    train_mod: nn.Module = wrapper
    if is_ddp:
        train_mod = DDP(
            wrapper,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=100,
        )
        if args.bf16_ddp_comm:
            from torch.distributed.algorithms.ddp_comm_hooks import (
                default_hooks as ddp_hooks,
            )

            train_mod.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)

    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dump.update(
        {
            "world_size": world_size,
            "global_batch": global_batch,
            "train_pairs": train_ds.n,
            "catalog_items": catalog_pool.n if catalog_pool is not None else 0,
            "catalog_valid_cat": (
                catalog_pool.valid_cat_cnt if catalog_pool is not None else 0
            ),
            "hn_stats": hn_pools["stats"],
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "lr_warmup": lr_warmup,
            "aux_warmup": aux_warmup,
            "teacher_audit": teacher_audit,
            "tau_students": tau_students,
        }
    )
    if is_main:
        atomic_json(output / "config.json", cfg_dump)
        print("CONFIG=" + json.dumps(cfg_dump), flush=True)

    rng_gen = torch.Generator()
    rng_gen.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + 1009 * local_rank)

    global_step = 0
    max_epochs = (
        args.epochs
        if args.max_steps <= 0
        else math.ceil(total_steps / max(steps_per_epoch, 1)) + 1
    )
    use_rdrop_cfg = args.rdrop_cat > 0.0 or args.rdrop_sid > 0.0

    for epoch in range(1, max_epochs + 1):
        if global_step >= total_steps:
            break
        t_ep = time.time()
        train_mod.train()

        if catalog_pool is not None and args.item_index_ratio > 0.0:
            prog_ep = min(1.0, max(0.0, (epoch - 1) / float(max(1, max_epochs - 1))))
            if prog_ep <= 0.5:
                cur_item_r = args.item_index_ratio
            else:
                t_a = (prog_ep - 0.5) / 0.5
                cur_item_r = item_end_r + (args.item_index_ratio - item_end_r) * 0.5 * (
                    1.0 + math.cos(math.pi * t_a)
                )
            b_item = min(
                args.batch_size - 4, max(0, int(round(args.batch_size * cur_item_r)))
            )
        else:
            cur_item_r = 0.0
            b_item = 0
        b_query = args.batch_size - b_item

        n_micro_target = steps_per_epoch * args.grad_accum
        need_q_global = n_micro_target * b_query * world_size
        q_chunks = []
        while sum(len(c) for c in q_chunks) < need_q_global:
            if sample_weights is not None:
                p_cur = torch.multinomial(
                    sample_weights, train_ds.n, replacement=True, generator=rng_gen
                )
            else:
                p_cur = torch.randperm(train_ds.n, generator=rng_gen)
            q_chunks.append(p_cur)
        perm = torch.cat(q_chunks, dim=0)[:need_q_global]

        if args.length_bucket and b_query >= 4:
            gb_q = b_query * world_size
            mb_size = max(gb_q * 16, 4096)
            lens_t = torch.from_numpy(train_ds.lens)
            full_chunks, rem_chunks = [], []
            for s_mb in range(0, len(perm), mb_size):
                sub = perm[s_mb : s_mb + mb_size]
                order_mb = torch.argsort(lens_t.index_select(0, sub), stable=True)
                sub = sub.index_select(0, order_mb)
                for b_s in range(0, len(sub), gb_q):
                    ch = sub[b_s : b_s + gb_q]
                    (full_chunks if len(ch) == gb_q else rem_chunks).append(ch)
            c_perm = torch.randperm(len(full_chunks), generator=rng_gen).tolist()
            perm = torch.cat([full_chunks[ci] for ci in c_perm] + rem_chunks, dim=0)

        if is_ddp:
            perm = perm[local_rank::world_size]

        sum_lm_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_cat_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_con_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_rt_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_wrt_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_hns_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_hnc_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_gp_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_hna_t = torch.zeros((), device=device, dtype=torch.float32)
        sum_hng_t = torch.zeros((), device=device, dtype=torch.float32)
        n_micro = 0
        optimizer.zero_grad(set_to_none=True)
        micro_in_step = 0

        for m_i in range(n_micro_target):
            if global_step >= total_steps:
                break
            b_idx = perm[m_i * b_query : (m_i + 1) * b_query]
            if len(b_idx) < 2:
                continue
            (
                inp,
                attn,
                lbl,
                scodes,
                cat,
                grp,
                iid,
                sw,
                sib,
                neg_sid,
                neg_cat,
                gp_sid,
            ) = train_ds.get_batch(b_idx, device)
            inp_v2, attn_v2 = None, None

            if b_item > 0 and catalog_pool is not None:
                (
                    c_inp1,
                    c_attn1,
                    c_inp2,
                    c_attn2,
                    c_lbl,
                    c_sc,
                    c_cat,
                    c_grp,
                    c_iid,
                    c_sw,
                ) = catalog_pool.sample_batch(
                    b_item,
                    device,
                    item_loss_weight=args.item_index_loss_weight,
                    two_views=use_rdrop_cfg,
                )
                if use_rdrop_cfg and c_inp2 is not None:
                    inp_v2 = _pad_cat_dim1(inp, c_inp2, pad_val=train_ds.pad_id)
                    attn_v2 = _pad_cat_dim1(attn, c_attn2, pad_val=0)
                inp = _pad_cat_dim1(inp, c_inp1, pad_val=train_ds.pad_id)
                attn = _pad_cat_dim1(attn, c_attn1, pad_val=0)
                lbl = torch.cat([lbl, c_lbl], dim=0)
                scodes = torch.cat([scodes, c_sc], dim=0)
                cat = torch.cat([cat, c_cat], dim=0)
                grp = torch.cat([grp, c_grp], dim=0)
                iid = torch.cat([iid, c_iid], dim=0)
                sw = torch.cat([sw, c_sw], dim=0)
                if sib is not None:
                    sib = torch.cat(
                        [
                            sib,
                            torch.full(
                                (b_item, 4, sib.shape[2]),
                                -1,
                                dtype=sib.dtype,
                                device=device,
                            ),
                        ],
                        dim=0,
                    )
                if neg_sid is not None:
                    neg_sid = torch.cat(
                        [
                            neg_sid,
                            torch.full(
                                (b_item, 4), -1, dtype=neg_sid.dtype, device=device
                            ),
                        ],
                        dim=0,
                    )
                if neg_cat is not None:
                    neg_cat = torch.cat(
                        [
                            neg_cat,
                            torch.full(
                                (b_item, neg_cat.shape[1]),
                                -1,
                                dtype=neg_cat.dtype,
                                device=device,
                            ),
                        ],
                        dim=0,
                    )
                if gp_sid is not None:
                    gp_sid = torch.cat(
                        [
                            gp_sid,
                            torch.full(
                                (b_item, 4), -1, dtype=gp_sid.dtype, device=device
                            ),
                        ],
                        dim=0,
                    )

            tq = (
                teachers_fp16[iid].float()
                if (rt_heads is not None and args.lambda_max > 0)
                else None
            )
            if rt_heads is not None:
                if (global_step + 1) <= max(1, aux_warmup):
                    lam = args.lambda_max * ((global_step + 1) / max(1, aux_warmup))
                elif args.lambda_end_ratio < 1.0:
                    start_ann = max(
                        aux_warmup, int(total_steps * args.lambda_anneal_start)
                    )
                    if global_step < start_ann:
                        lam = args.lambda_max
                    else:
                        prog = min(
                            1.0,
                            (global_step - start_ann)
                            / float(max(1, total_steps - start_ann)),
                        )
                        scale = args.lambda_end_ratio + (
                            1.0 - args.lambda_end_ratio
                        ) * 0.5 * (1.0 + math.cos(math.pi * prog))
                        lam = args.lambda_max * scale
                else:
                    lam = args.lambda_max
            else:
                lam = 0.0

            rdrop_s = min(1.0, (global_step + 1) / float(max(1, aux_warmup)))
            hn_s = min(1.0, (global_step + 1) / float(max(1, hn_warmup)))

            use_sw = (grade_w != (1.0, 1.0, 1.0)) or (
                b_item > 0 and args.item_index_loss_weight != 1.0
            )
            (
                loss,
                l_lm,
                l_cat,
                l_con,
                l_rt,
                l_wrt,
                l_hns,
                l_hnc,
                l_gp,
                h_acc,
                h_gap,
            ) = train_mod(
                inp,
                attn,
                lbl,
                scodes,
                cat,
                grp,
                tq,
                lam,
                args.cap,
                rdrop_scale=rdrop_s,
                hn_scale=hn_s,
                sample_weights=(sw if use_sw else None),
                sib_codes=sib,
                neg_sid_codes=neg_sid,
                neg_leaf_cats=neg_cat,
                gp_sid_codes=gp_sid,
                input_ids_v2=inp_v2,
                attention_mask_v2=attn_v2,
            )
            (loss / args.grad_accum).backward()
            micro_in_step += 1

            sum_lm_t += l_lm
            sum_cat_t += l_cat
            sum_con_t += l_con
            sum_rt_t += l_rt
            sum_wrt_t += l_wrt
            sum_hns_t += l_hns
            sum_hnc_t += l_hnc
            sum_gp_t += l_gp
            sum_hna_t += h_acc
            sum_hng_t += h_gap
            n_micro += 1

            if micro_in_step == args.grad_accum:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        bb_params + rt_params, args.grad_clip
                    )
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if ema is not None:
                    if global_step == ema_start_step:
                        ema = ESCIModelEMA(model, ema_eff_decay)
                    elif global_step > ema_start_step:
                        if (
                            args.ema_every <= 1
                            or (global_step % args.ema_every == 0)
                            or (global_step >= total_steps)
                        ):
                            ema.update(model)
                micro_in_step = 0

        if micro_in_step > 0 and global_step < total_steps:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(bb_params + rt_params, args.grad_clip)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if ema is not None and global_step > ema_start_step:
                ema.update(model)

        train_sec = time.time() - t_ep
        if is_main:
            nm = max(n_micro, 1)
            rec = {
                "epoch": epoch,
                "step": global_step,
                "train_sec": round(train_sec, 2),
                "lm": round(float(sum_lm_t.item()) / nm, 4),
                "cat": round(float(sum_cat_t.item()) / nm, 4),
                "con": round(float(sum_con_t.item()) / nm, 4),
                "rt": round(float(sum_rt_t.item()) / nm, 4),
                "wrt": round(float(sum_wrt_t.item()) / nm, 4),
                "hn_sid": round(float(sum_hns_t.item()) / nm, 4),
                "hn_cat": round(float(sum_hnc_t.item()) / nm, 4),
                "gp": round(float(sum_gp_t.item()) / nm, 4),
                "hn_acc": round(float(sum_hna_t.item()) / nm, 4),
                "hn_gap": round(float(sum_hng_t.item()) / nm, 4),
                "item_r": round(cur_item_r, 3),
                "lr": schedule.get_last_lr()[0],
            }
            with (output / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if epoch % 5 == 0 or epoch == 1 or global_step >= total_steps:
                print("EPOCH=" + json.dumps(rec), flush=True)

    ckpt_dir = output / "checkpoint"
    selected_label = f"final_step_{global_step}"
    if is_main:
        if ema is not None and global_step > ema_start_step:
            ema.swap_in(model)
            selected_label = f"final_ema_step_{global_step}"

        # Record portable contract metadata so restd.evaluate / restd.export_bundle work seamlessly.
        model.config.restd_contract = bundle["contract"]
        model.config.restd_locale = args.locale
        model.config.restd_enabled = False
        model.config.architectures = [
            "RetrievalT5" if args.locale == "us" else "RetrievalMT5"
        ]

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        try:
            st_file = ckpt_dir / "model.safetensors"
            if st_file.exists():
                os.chmod(st_file, 0o644)
        except OSError:
            pass

    # Shut down DDP cleanly before single-rank post-training evaluation to avoid NCCL timeouts.
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return ckpt_dir

    if not args.skip_evaluation:
        if args.decoding == "guided" or args.eval_backend == "hf":
            from .data import Catalog
            from .evaluate import evaluate as evaluate_retrieval

            cfg_eval = config_for(args.locale, args.config).get("evaluation", {})
            catalog = Catalog(
                Path(args.data_root) / f"esci_{args.locale}",
                str(args.index_file) if args.index_file is not None else None,
            )
            exp_q = (
                None
                if (args.custom_population or args.eval_queries)
                else cfg_eval.get("expected_queries")
            )
            # Release training tensors and optimizer states before evaluation loads ckpt_dir.
            del train_mod, optimizer, schedule, ema, rt_heads, teachers_fp16, catalog_pool, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            report = evaluate_retrieval(
                ckpt_dir,
                catalog,
                output / "metrics.json",
                device=str(device),
                num_beams=int(cfg_eval.get("num_beams", 100)),
                category_width=int(cfg_eval.get("category_width", args.category_width)),
                limit=args.eval_queries,
                expected_queries=exp_q,
                decoding=args.decoding,
                relevance=args.relevance,
                constraint_weight=float(cfg_eval.get("constraint_weight", 2.0)),
                lexical_weight=float(cfg_eval.get("lexical_weight", 0.25)),
                max_lexical_features=int(cfg_eval.get("max_lexical_features", 2)),
                max_lexical_df_ratio=float(cfg_eval.get("max_lexical_df_ratio", 0.02)),
                backend=args.eval_backend,
                eval_batch=args.eval_batch,
            )
            summary = {
                "locale": args.locale,
                "condition": args.condition,
                "init_mode": args.init_mode,
                "seed": args.seed,
                "selected": selected_label,
                "global_step": global_step,
                "decoding": args.decoding,
                "eval_backend": report["protocol"]["backend"],
                "relevance": args.relevance,
                "queries": report["queries"],
                "metrics": report["metrics"],
                "total_wall_sec": round(time.time() - t0_wall, 2),
                "tau_teachers": teacher_audit["tau_teachers"],
                "tau_students": tau_students,
            }
            atomic_json(output / "test_summary.json", summary)
            print("SUCCEEDED=" + json.dumps(summary), flush=True)
        else:
            del train_mod, optimizer, schedule, ema, rt_heads, teachers_fp16, catalog_pool
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            test_queries = build_esci_queries_test(
                bundle, check_expected_queries=not args.custom_population
            )
            if args.eval_queries:
                test_queries = test_queries[: args.eval_queries]
            eval_widths = [
                int(x.strip()) for x in args.eval_cat_widths.split(",") if x.strip()
            ]
            if args.category_width not in eval_widths:
                eval_widths = [args.category_width] + eval_widths

            eval_by_width: dict[str, Any] = {}
            primary_res = None
            for cw in eval_widths:
                tres = evaluate_esci_fast(
                    model,
                    tokenizer,
                    test_queries,
                    trie,
                    sid_vocab_table,
                    num_beams=100,
                    category_width=cw,
                    eval_batch=args.eval_batch,
                    device=device,
                    use_bf16=(device.type == "cuda"),
                )
                eval_by_width[f"cw{cw}"] = {
                    "cat_width": cw,
                    "test_sec": tres["elapsed_sec"],
                    "cat_oracle_recall": tres["cat_oracle_recall"],
                    "short_of_100": tres["short_of_100"],
                    "graded": tres["graded"],
                    "binary": tres["binary"],
                }
                if cw == args.category_width:
                    primary_res = tres
                    with (output / "test_rankings.jsonl").open(
                        "w", encoding="utf-8"
                    ) as f:
                        for q, ranked in zip(test_queries, tres["ranked_lists"]):
                            f.write(
                                json.dumps(
                                    {
                                        "query_id": q["raw_query"],
                                        "source_exhausted": False,
                                        "candidates": [
                                            {"reference_sid": s} for s in ranked
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                else:
                    with (output / f"test_rankings_cw{cw}.jsonl").open(
                        "w", encoding="utf-8"
                    ) as f:
                        for q, ranked in zip(test_queries, tres["ranked_lists"]):
                            f.write(
                                json.dumps(
                                    {
                                        "query_id": q["raw_query"],
                                        "source_exhausted": False,
                                        "candidates": [
                                            {"reference_sid": s} for s in ranked
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

            assert primary_res is not None
            summary = {
                "locale": args.locale,
                "condition": args.condition,
                "init_mode": args.init_mode,
                "seed": args.seed,
                "selected": selected_label,
                "global_step": global_step,
                "decoding": "standard",
                "queries": primary_res["queries"],
                "test_sec": primary_res["elapsed_sec"],
                "total_wall_sec": round(time.time() - t0_wall, 2),
                "cat_width": args.category_width,
                "cat_oracle_recall": primary_res["cat_oracle_recall"],
                "short_of_100": primary_res["short_of_100"],
                "graded": primary_res["graded"],
                "binary": primary_res["binary"],
                "eval_by_width": eval_by_width,
                "tau_teachers": teacher_audit["tau_teachers"],
                "tau_students": tau_students,
            }
            atomic_json(output / "test_summary.json", summary)
            print("SUCCEEDED=" + json.dumps(summary), flush=True)

    return ckpt_dir


def build_arg_parser(defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    d = defaults or {}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locale", choices=["us", "es", "jp"], required=True)
    p.add_argument("--config", type=str, default=None, help="Optional locale JSON config")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--index-file", type=Path, default=None)
    p.add_argument("--residual-cache", type=Path, default=None)
    p.add_argument("--catalog-cache-dir", type=Path, default=None)
    p.add_argument("--base-model", type=str, default=d.get("base_model", ""))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--condition", choices=["base", "restd"], default=d.get("condition", "restd"))
    p.add_argument("--init-mode", choices=["calir", "pretrained"], default=d.get("init_mode", "pretrained"))
    p.add_argument("--init-checkpoint", "--base-checkpoint", dest="init_checkpoint", type=str, default="")
    p.add_argument("--seed", type=int, default=int(d.get("seed", 42)))
    p.add_argument("--epochs", type=int, default=int(d.get("epochs", 220)))
    p.add_argument("--max-steps", type=int, default=int(d.get("max_steps", 0)))
    p.add_argument("--batch-size", type=int, default=int(d.get("batch_size", 256)))
    p.add_argument("--grad-accum", type=int, default=int(d.get("grad_accum", 0)))
    p.add_argument("--target-global-batch", type=int, default=int(d.get("target_global_batch", 0)))
    p.add_argument("--eval-batch", type=int, default=int(d.get("eval_batch", 64)))
    p.add_argument("--max-q-len", type=int, default=int(d.get("max_q_len", 96)))
    p.add_argument("--max-group", type=int, default=int(d.get("max_group", 32)))
    p.add_argument("--lr", type=float, default=float(d.get("lr", 1e-3)))
    p.add_argument("--head-lr-mult", type=float, default=float(d.get("head_lr_mult", 3.5)))
    p.add_argument("--encoder-lr-mult", type=float, default=float(d.get("encoder_lr_mult", 0.45)))
    p.add_argument("--cat-lr-mult", type=float, default=float(d.get("cat_lr_mult", 0.85)))
    p.add_argument("--embed-lr-mult", type=float, default=float(d.get("embed_lr_mult", -1.0)))
    p.add_argument("--weight-decay", type=float, default=float(d.get("weight_decay", 0.10)))
    p.add_argument("--dropout", type=float, default=float(d.get("dropout", 0.14)))
    p.add_argument("--cat-dropout", type=float, default=float(d.get("cat_dropout", 0.26)))
    p.add_argument("--enc-dropout", type=float, default=float(d.get("enc_dropout", 0.20)))
    p.add_argument("--dec-dropout", type=float, default=float(d.get("dec_dropout", 0.14)))
    p.add_argument("--enc-wd-mult", type=float, default=float(d.get("enc_wd_mult", 1.0)))
    p.add_argument("--cat-wd-mult", type=float, default=float(d.get("cat_wd_mult", 1.0)))
    p.add_argument("--lambda-end-ratio", type=float, default=float(d.get("lambda_end_ratio", 1.0)))
    p.add_argument("--lambda-anneal-start", type=float, default=float(d.get("lambda_anneal_start", 0.5)))
    p.add_argument("--label-smoothing", type=float, default=float(d.get("label_smoothing", 0.0)))
    p.add_argument("--cat-label-smoothing", type=float, default=float(d.get("cat_label_smoothing", 0.10)))
    p.add_argument("--grad-clip", type=float, default=float(d.get("grad_clip", 1.5)))
    p.add_argument("--alpha", type=float, default=float(d.get("alpha", 0.90)))
    p.add_argument("--beta", type=float, default=float(d.get("beta", 0.38)))
    p.add_argument("--contra-mode", choices=["masked_batch", "full_class"], default=d.get("contra_mode", "full_class"))
    p.add_argument("--contra-temp", type=float, default=float(d.get("contra_temp", 0.1)))
    p.add_argument("--cat-mp-weight", type=float, default=float(d.get("cat_mp_weight", 0.0)))
    p.add_argument("--cat-step-weights", type=str, default=str(d.get("cat_step_weights", "0.5,0.8,1.7")))
    p.add_argument("--rdrop-cat", type=float, default=float(d.get("rdrop_cat", 1.2)))
    p.add_argument("--rdrop-sid", type=float, default=float(d.get("rdrop_sid", 0.8)))
    # Retrieval Objective & Multi-View Indexing
    p.add_argument("--fn-mask-eta", type=float, default=float(d.get("fn_mask_eta", 0.85)))
    p.add_argument("--fn-mask-mode", choices=["all_pos", "geq_grade"], default=d.get("fn_mask_mode", "all_pos"))
    p.add_argument("--max-sib-mask", type=int, default=int(d.get("max_sib_mask", 36)))
    p.add_argument("--hard-neg-weight", type=float, default=float(d.get("hard_neg_weight", 0.20)))
    p.add_argument("--hard-neg-beta", type=float, default=float(d.get("hard_neg_beta", 1.5)))
    p.add_argument("--hard-neg-margin", type=float, default=float(d.get("hard_neg_margin", 0.50)))
    p.add_argument("--hard-neg-cat-weight", type=float, default=float(d.get("hard_neg_cat_weight", 0.15)))
    p.add_argument("--hard-neg-cat-margin", type=float, default=float(d.get("hard_neg_cat_margin", 1.0)))
    p.add_argument("--hard-neg-warmup-ratio", type=float, default=float(d.get("hard_neg_warmup_ratio", 0.12)))
    p.add_argument("--hard-neg-same-cat-prob", type=float, default=float(d.get("hard_neg_same_cat_prob", 0.75)))
    p.add_argument("--mined-hn-file", type=str, default=str(d.get("mined_hn_file", "")), help="Optional train-split self-mined hard negatives .pt (disabled by default)")
    p.add_argument("--mined-hn-same-max", type=int, default=int(d.get("mined_hn_same_max", 12)))
    p.add_argument("--mined-hn-diff-max", type=int, default=int(d.get("mined_hn_diff_max", 8)))
    p.add_argument("--mined-hn-cat-max", type=int, default=int(d.get("mined_hn_cat_max", 6)))
    p.add_argument("--grade-pref-weight", type=float, default=float(d.get("grade_pref_weight", 0.0)), help="Gentle in-query E > S/C SimPO preference weight")
    p.add_argument("--grade-pref-beta", type=float, default=float(d.get("grade_pref_beta", 1.5)))
    p.add_argument("--grade-pref-margin", type=float, default=float(d.get("grade_pref_margin", 0.15)))
    p.add_argument("--grade-weights", type=str, default=str(d.get("grade_weights", "1.25,0.95,0.65")))
    p.add_argument("--item-index-ratio", type=float, default=float(d.get("item_index_ratio", 0.35)))
    p.add_argument("--item-index-end-ratio", type=float, default=float(d.get("item_index_end_ratio", 0.10)))
    p.add_argument("--item-index-loss-weight", type=float, default=float(d.get("item_index_loss_weight", 1.0)))
    p.add_argument("--item-max-tokens", type=int, default=int(d.get("item_max_tokens", 40)))
    p.add_argument("--catalog-view-mode", choices=["v1", "lower6"], default=str(d.get("catalog_view_mode", "v1")))
    p.add_argument("--stage2", action="store_true", help="Overlay optional stage2 refinement defaults from locale config (disabled by default)")
    # ResTD & Schedule
    p.add_argument("--force-tie-embeddings", action=argparse.BooleanOptionalAction, default=bool(d.get("force_tie_embeddings", True)))
    p.add_argument("--head-style", choices=["esci", "paper"], default=d.get("head_style", "esci"))
    p.add_argument("--warmup-ratio", type=float, default=float(d.get("warmup_ratio", 0.05)))
    p.add_argument("--aux-warmup-ratio", type=float, default=float(d.get("aux_warmup_ratio", 0.08)))
    p.add_argument("--lr-warmup-steps", type=int, default=int(d.get("lr_warmup_steps", -1)))
    p.add_argument("--aux-warmup-steps", type=int, default=int(d.get("aux_warmup_steps", -1)))
    p.add_argument("--horizon", type=int, default=int(d.get("horizon", 4)))
    p.add_argument("--lambda-max", type=float, default=float(d.get("lambda_max", 1.0)))
    p.add_argument("--cap", type=float, default=float(d.get("cap", 0.0)))
    p.add_argument("--rho", type=float, default=float(d.get("rho", 0.90)))
    p.add_argument("--tau-mode", choices=["calibrated", "fixed"], default=d.get("tau_mode", "fixed"))
    p.add_argument("--tau-teacher", type=float, default=float(d.get("tau_teacher", 0.05)))
    p.add_argument("--tau-student", type=float, default=float(d.get("tau_student", 0.05)))
    p.add_argument("--target-entropy", type=float, default=float(d.get("target_entropy", 1.5)))
    p.add_argument("--student-tau-mult", type=float, default=float(d.get("student_tau_mult", 1.0)))
    p.add_argument("--epsilon-floor", type=float, default=float(d.get("epsilon_floor", 0.1)))
    p.add_argument("--target-margin", type=float, default=float(d.get("target_margin", 0.001)))
    p.add_argument("--category-width", type=int, default=int(d.get("category_width", 3)))
    p.add_argument("--eval-cat-widths", type=str, default=str(d.get("eval_cat_widths", "3,5")))
    p.add_argument("--val-ratio", type=float, default=float(d.get("val_ratio", 0.0)))
    p.add_argument("--split-seed", type=int, default=int(d.get("split_seed", 42)))
    p.add_argument("--no-chunked-ce", dest="no_chunked_ce", action="store_true", default=bool(d.get("no_chunked_ce", False)))
    p.add_argument("--chunked-ce", dest="no_chunked_ce", action="store_false")
    p.add_argument("--ce-chunk-size", type=int, default=int(d.get("ce_chunk_size", 512)))
    p.add_argument("--no-decay-norms", dest="no_decay_norms", action="store_true", default=bool(d.get("no_decay_norms", True)))
    p.add_argument("--decay-norms", dest="no_decay_norms", action="store_false")
    p.add_argument("--no-decay-embeds", dest="no_decay_embeds", action="store_true", default=bool(d.get("no_decay_embeds", True)))
    p.add_argument("--decay-embeds", dest="no_decay_embeds", action="store_false")
    p.add_argument("--query-balance-gamma", type=float, default=float(d.get("query_balance_gamma", 0.20)))
    p.add_argument("--min-lr-ratio", type=float, default=float(d.get("min_lr_ratio", 0.02)))
    p.add_argument("--beta2", type=float, default=float(d.get("beta2", 0.99)))
    p.add_argument("--ema-decay", type=float, default=float(d.get("ema_decay", 0.9995)))
    p.add_argument("--ema-start-ratio", type=float, default=float(d.get("ema_start_ratio", 0.12)))
    p.add_argument("--ema-every", type=int, default=int(d.get("ema_every", 4)))
    p.add_argument("--length-bucket", action=argparse.BooleanOptionalAction, default=bool(d.get("length_bucket", True)))
    p.add_argument("--bf16-ddp-comm", action=argparse.BooleanOptionalAction, default=bool(d.get("bf16_ddp_comm", True)))
    p.add_argument("--decoding", choices=["guided", "standard"], default=str(d.get("decoding", "guided")))
    p.add_argument("--eval-backend", choices=["fast", "hf"], default=str(d.get("eval_backend", "fast")))
    p.add_argument("--relevance", choices=["graded", "binary"], default=str(d.get("relevance", "graded")))
    p.add_argument("--eval-queries", type=int, default=0)
    p.add_argument("--skip-evaluation", action="store_true")
    p.add_argument("--custom-population", action="store_true")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--locale", choices=["us", "es", "jp"], default=None)
    pre.add_argument("--config", type=str, default=None)
    pre.add_argument("--stage2", action="store_true")
    pre_args, _ = pre.parse_known_args(argv)

    defaults: dict[str, Any] = {}
    if pre_args.locale is not None:
        cfg = config_for(pre_args.locale, pre_args.config)
        defaults = dict(cfg.get("gr", {}))
        if pre_args.stage2 and isinstance(cfg.get("stage2"), dict):
            defaults.update(cfg["stage2"])
        defaults.setdefault("base_model", cfg.get("backbone", ""))
        ev = cfg.get("evaluation", {})
        defaults.setdefault("decoding", ev.get("decoding", "guided"))
        defaults.setdefault("relevance", ev.get("relevance", "graded"))
    parser = build_arg_parser(defaults)
    args = parser.parse_args(argv)
    if args.init_checkpoint and args.init_mode == "pretrained":
        args.init_mode = "calir"
    if args.output is None:
        args.output = Path(args.output_root) / args.locale / f"seed{args.seed}"
    return args


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
