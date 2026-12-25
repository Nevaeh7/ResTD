#!/usr/bin/env python3
"""GPU-vectorized batched CaLIR category-trie beam search evaluator for ESCI (US/ES/JP).

Lossless acceleration over step-by-step HF model.generate:
- Batched queries sorted by length to minimize padding.
- Encoder + 3 latent reasoning steps executed once per query and shared between
  category routing and SID step 0.
- GPU-resident flat-tensor 4-level trie + per-category sorted node arrays +
  torch.searchsorted masking.
- Exact 5-step beam search (4 SID tokens + EOS log-prob, full-vocab log_softmax).
- Reports both graded (E=3, S=2, C=1) and binary (E=S=C=1) metrics, plus
  category-width oracle reachability diagnostics.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer

from .common import config_for
from .constraints import LexicalCatalog
from .esci_data import (
    FastESCICatalogTrie,
    build_esci_queries_test,
    compute_dual_metrics,
    load_locale_bundle,
    load_sid_vocab_table,
    parse_sid_codes,
)
from .modeling import RetrievalMT5, RetrievalT5
from .trie import Trie, prefix_allowed_tokens_fn


def load_calir_model_and_tokenizer(
    ckpt_path: str | Path,
    locale: str,
    bundle: dict[str, Any],
    device: torch.device,
):
    ckpt = Path(ckpt_path)
    cfg_file = ckpt / "config.json"
    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    config = AutoConfig.from_pretrained(str(ckpt))
    if "tie_word_embeddings" in raw_cfg:
        config.tie_word_embeddings = bool(raw_cfg["tie_word_embeddings"])
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), model_max_length=512)
    if len(tokenizer) < int(config.vocab_size):
        tokenizer.add_tokens(bundle["new_tokens"])
    cls = RetrievalT5 if locale == "us" else RetrievalMT5
    model = cls.from_pretrained(
        str(ckpt),
        config=config,
        latent_token_length=3,
        num_categories_list=bundle["num_categories_list"],
    ).to(device)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def evaluate_esci_fast(
    model,
    tokenizer,
    queries: list[dict[str, Any]],
    trie: FastESCICatalogTrie,
    sid_vocab_table: np.ndarray,
    *,
    num_beams: int = 100,
    category_width: int = 3,
    eval_batch: int = 32,
    device: torch.device,
    use_bf16: bool = True,
    compiled_encoder=None,
) -> dict[str, Any]:
    """Exact 5-step batched GPU-vectorized CaLIR beam search (4 SID tokens + EOS)."""
    t0 = time.time()
    model.eval()
    n_q = len(queries)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    dec_start_id = (
        model.config.decoder_start_token_id
        if model.config.decoder_start_token_id is not None
        else 0
    )
    sid_vocab_gpu = torch.from_numpy(sid_vocab_table).long().to(device)  # [4, 256]
    next_node_tbl = trie.next_node_gpu  # [N_nodes, 256]
    leaf_sid_str = trie.leaf_sid_str
    enc_fn = compiled_encoder if compiled_encoder is not None else model.encoder
    neg_inf = float("-inf")
    tie_scale = (model.model_dim**-0.5) if model.config.tie_word_embeddings else 1.0

    encoded_q = [
        tokenizer.encode(q["query"], max_length=512, truncation=True) for q in queries
    ]
    q_lens = np.array([len(x) for x in encoded_q], dtype=np.int32)
    order = np.argsort(q_lens, kind="stable")

    ranked_all: list[list[str]] = [[] for _ in range(n_q)]
    cand_counts: list[int] = [0] * n_q
    cat_reach_pos = 0.0
    cat_reach_any = 0
    short_of_100 = 0

    ctx_fn = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if (use_bf16 and device.type == "cuda")
        else (lambda: torch.no_grad())
    )

    for start in range(0, n_q, eval_batch):
        end = min(start + eval_batch, n_q)
        idx_np = order[start:end]
        B = len(idx_np)
        max_len = int(q_lens[idx_np].max())
        inp = torch.full((B, max_len), tokenizer.pad_token_id or 0, dtype=torch.long)
        attn = torch.zeros((B, max_len), dtype=torch.long)
        for i, q_idx in enumerate(idx_np):
            toks = encoded_q[int(q_idx)]
            inp[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            attn[i, : len(toks)] = 1
        inp = inp.to(device, non_blocking=True)
        attn = attn.to(device, non_blocking=True)

        with ctx_fn():
            enc_out = enc_fn(input_ids=inp, attention_mask=attn, return_dict=True)
            dec_in = torch.full((B, 1), dec_start_id, dtype=torch.long, device=device)
            cur_embeds = model.shared(dec_in)
            pkv = None
            cat_logits_last = None
            for step_i in range(model.num_latent_steps):
                dec_out = model.decoder(
                    inputs_embeds=cur_embeds,
                    past_key_values=pkv,
                    encoder_hidden_states=enc_out.last_hidden_state,
                    encoder_attention_mask=attn,
                    use_cache=True,
                    return_dict=True,
                )
                cur_embeds = dec_out.last_hidden_state
                pkv = dec_out.past_key_values
                if step_i == model.num_latent_steps - 1 and category_width > 0:
                    cat_logits_last, _ = model.category_heads[step_i](
                        cur_embeds.squeeze(1)
                    )

            seq_out0 = cur_embeds * tie_scale if tie_scale != 1.0 else cur_embeds
            logits0 = model.lm_head(seq_out0)[:, 0, :].float()  # [B, vocab]

        allowed_nodes = None
        if category_width > 0:
            k_cat = min(category_width, int(cat_logits_last.shape[-1]))
            top_cats = (
                torch.topk(cat_logits_last.float(), k=k_cat, dim=-1)
                .indices.cpu()
                .tolist()
            )
            allowed_nodes = trie.union_allowed_nodes_for_batch(top_cats)
            for i, q_idx in enumerate(idx_np):
                union_sids = set()
                for c in top_cats[i]:
                    union_sids.update(trie.cat_sids.get(c, ()))
                cand_counts[int(q_idx)] = len(union_sids)
                pos_b = queries[int(q_idx)]["pos_binary"]
                hits = sum(1 for s in pos_b if s in union_sids)
                cat_reach_pos += hits / max(len(pos_b), 1)
                if hits > 0:
                    cat_reach_any += 1
        else:
            total_sids = len(trie.sid_str_to_nodes)
            for q_idx in idx_np:
                cand_counts[int(q_idx)] = total_sids

        lp0 = F.log_softmax(logits0, dim=-1).index_select(1, sid_vocab_gpu[0])  # [B, 256]
        child0 = next_node_tbl[0].unsqueeze(0).expand(B, 256)  # [B, 256]
        valid0 = child0 >= 0
        if allowed_nodes is not None:
            al0 = allowed_nodes[0]
            m0 = al0.shape[1]
            pos = torch.searchsorted(al0, child0.contiguous()).clamp_max(m0 - 1)
            valid0 = valid0 & (al0.gather(1, pos) == child0)

        scores0 = torch.where(valid0, lp0, neg_inf)  # [B, 256]
        beam_scores, top_c0 = torch.topk(scores0, k=num_beams, dim=-1)  # [B, K]
        cur_nodes = next_node_tbl[0][top_c0].long()  # [B, K]
        alive = torch.isfinite(beam_scores) & (cur_nodes >= 0)
        cur_nodes = torch.where(alive, cur_nodes, torch.full_like(cur_nodes, -1))
        cur_nodes_safe = cur_nodes.clamp_min(0)
        next_toks = sid_vocab_gpu[0][top_c0].reshape(B * num_beams, 1)

        pkv.batch_repeat_interleave(num_beams)
        attn_k = attn.repeat_interleave(num_beams, dim=0)
        enc_h_k = enc_out.last_hidden_state.repeat_interleave(num_beams, dim=0)
        batch_offsets = (torch.arange(B, device=device) * num_beams).unsqueeze(1)

        for d in range(1, 4):
            with ctx_fn():
                dec_out = model.decoder(
                    input_ids=next_toks,
                    past_key_values=pkv,
                    encoder_hidden_states=enc_h_k,
                    encoder_attention_mask=attn_k,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = dec_out.past_key_values
                seq_out = dec_out.last_hidden_state
                if tie_scale != 1.0:
                    seq_out = seq_out * tie_scale
                logits_d = model.lm_head(seq_out)[:, 0, :].float()  # [B*K, vocab]

            lp_d = (
                F.log_softmax(logits_d, dim=-1)
                .index_select(1, sid_vocab_gpu[d])
                .reshape(B, num_beams, 256)
            )
            child_d = next_node_tbl[cur_nodes_safe]  # [B, K, 256]
            valid_d = (child_d >= 0) & (cur_nodes.unsqueeze(-1) >= 0)
            if allowed_nodes is not None:
                ald = allowed_nodes[d]
                md = ald.shape[1]
                c_flat = child_d.reshape(B, num_beams * 256)
                pos = torch.searchsorted(ald, c_flat).clamp_max(md - 1)
                valid_d = valid_d & (ald.gather(1, pos) == c_flat).reshape(
                    B, num_beams, 256
                )

            cand_scores = beam_scores.unsqueeze(-1) + torch.where(
                valid_d, lp_d, neg_inf
            )
            flat_scores = cand_scores.reshape(B, num_beams * 256)
            beam_scores, top_flat = torch.topk(flat_scores, k=num_beams, dim=-1)
            parent_beam = top_flat // 256
            local_c = top_flat % 256

            parent_nodes = cur_nodes_safe.gather(1, parent_beam)
            cur_nodes = next_node_tbl[parent_nodes, local_c].long()
            alive = torch.isfinite(beam_scores) & (cur_nodes >= 0)
            cur_nodes = torch.where(alive, cur_nodes, torch.full_like(cur_nodes, -1))
            cur_nodes_safe = cur_nodes.clamp_min(0)
            next_toks = sid_vocab_gpu[d][local_c].reshape(B * num_beams, 1)

            flat_beam_idx = (batch_offsets + parent_beam).reshape(-1)
            pkv.self_attention_cache.batch_select_indices(flat_beam_idx)

        with ctx_fn():
            dec_out = model.decoder(
                input_ids=next_toks,
                past_key_values=pkv,
                encoder_hidden_states=enc_h_k,
                encoder_attention_mask=attn_k,
                use_cache=False,
                return_dict=True,
            )
            seq_out = dec_out.last_hidden_state
            if tie_scale != 1.0:
                seq_out = seq_out * tie_scale
            logits_eos = model.lm_head(seq_out)[:, 0, :].float()

        lp_eos = F.log_softmax(logits_eos, dim=-1)[:, eos_id].reshape(B, num_beams)
        final_scores = torch.where(cur_nodes >= 0, beam_scores + lp_eos, neg_inf)
        sorted_scores, sort_idx = torch.sort(final_scores, dim=-1, descending=True)
        final_nodes = cur_nodes.gather(1, sort_idx).cpu().numpy()
        sorted_scores_cpu = sorted_scores.cpu().numpy()

        for i, q_idx in enumerate(idx_np):
            ranked = []
            seen = set()
            for nid, sc in zip(final_nodes[i], sorted_scores_cpu[i]):
                if nid >= 0 and np.isfinite(sc):
                    s = leaf_sid_str[int(nid)]
                    if s and s not in seen:
                        seen.add(s)
                        ranked.append(s)
            if len(ranked) < num_beams:
                short_of_100 += 1
            ranked_all[int(q_idx)] = ranked

    dual = compute_dual_metrics(ranked_all, queries)
    elapsed = time.time() - t0
    return {
        "queries": n_q,
        "elapsed_sec": round(elapsed, 2),
        "queries_per_sec": round(n_q / max(elapsed, 1e-6), 2),
        "graded": dual["graded"],
        "binary": dual["binary"],
        "short_of_100": short_of_100,
        "cat_width": category_width,
        "cat_oracle_recall": (
            round(100.0 * cat_reach_pos / n_q, 3) if category_width > 0 else 100.0
        ),
        "cat_oracle_any_pct": (
            round(100.0 * cat_reach_any / n_q, 3) if category_width > 0 else 100.0
        ),
        "ranked_lists": ranked_all,
        "candidate_counts": cand_counts,
    }


def build_item_to_trie_nodes(
    bundle: dict[str, Any], trie: FastESCICatalogTrie
) -> np.ndarray:
    """Map every catalog item_idx in [0, N_items) to its 4 trie node IDs [n0, n1, n2, n3]."""
    indices = bundle["indices"]
    n_items = len(indices)
    next_node_cpu = trie.next_node_gpu.cpu().numpy()
    item_nodes = np.full((n_items, 4), -1, dtype=np.int32)
    for k, toks in indices.items():
        idx = int(k)
        c0, c1, c2, c3 = parse_sid_codes(toks)
        n0 = int(next_node_cpu[0, c0])
        n1 = int(next_node_cpu[n0, c1]) if n0 >= 0 else -1
        n2 = int(next_node_cpu[n1, c2]) if n1 >= 0 else -1
        n3 = int(next_node_cpu[n2, c3]) if n2 >= 0 else -1
        item_nodes[idx] = (n0, n1, n2, n3)
    return item_nodes


@torch.inference_mode()
def evaluate_esci_guided_fast(
    model,
    tokenizer,
    queries: list[dict[str, Any]],
    trie: FastESCICatalogTrie,
    sid_vocab_table: np.ndarray,
    catalog: LexicalCatalog,
    item_nodes: np.ndarray,
    *,
    num_beams: int = 100,
    category_width: int = 3,
    constraint_weights: list[float] | None = None,
    lexical_weight: float = 0.25,
    eval_batch: int = 64,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """GPU-batched exact guided prefix-score beam search reusing compiled query constraints."""
    t0 = time.time()
    model.eval()
    weights = list(constraint_weights) if constraint_weights else [0.0, 1.0, 2.0]
    n_q = len(queries)
    n_nodes = int(trie.next_node_gpu.shape[0])
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    dec_start_id = (
        model.config.decoder_start_token_id
        if model.config.decoder_start_token_id is not None
        else 0
    )
    sid_vocab_gpu = torch.from_numpy(sid_vocab_table).long().to(device)
    next_node_tbl = trie.next_node_gpu
    leaf_sid_str = trie.leaf_sid_str
    neg_inf = float("-inf")
    tie_scale = (model.model_dim**-0.5) if model.config.tie_word_embeddings else 1.0

    t_c0 = time.time()
    q_nz_nodes: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_q
    n_constrained = 0
    for qi, q in enumerate(queries):
        c = catalog.compile(q["raw_query"])
        if c.count > 0:
            n_constrained += 1
            sc = catalog.item_scores(c, lexical_weight=lexical_weight)
            if float(sc.min()) >= 0.0:
                nz = np.nonzero(sc > 0.0)[0]
                if len(nz) > 0:
                    nf = np.zeros(n_nodes, dtype=np.float32)
                    sc_nz = sc[nz]
                    in_nz = item_nodes[nz]
                    for d in range(4):
                        nd = in_nz[:, d]
                        ok = nd >= 0
                        np.maximum.at(nf, nd[ok], sc_nz[ok])
                    act_ids = np.nonzero(nf != 0.0)[0].astype(np.int32)
                    q_nz_nodes[qi] = (act_ids, nf[act_ids])
            else:
                nf = np.full(n_nodes, -np.inf, dtype=np.float32)
                for d in range(4):
                    nd = item_nodes[:, d]
                    ok = nd >= 0
                    np.maximum.at(nf, nd[ok], sc[ok])
                nf[~np.isfinite(nf)] = 0.0
                act_ids = np.nonzero(nf != 0.0)[0].astype(np.int32)
                q_nz_nodes[qi] = (act_ids, nf[act_ids])
    compile_sec = time.time() - t_c0

    encoded_q = [
        tokenizer.encode(q["query"], max_length=512, truncation=True) for q in queries
    ]
    q_lens = np.array([len(x) for x in encoded_q], dtype=np.int32)
    order = np.argsort(q_lens, kind="stable")
    ctx_fn = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if (use_bf16 and device.type == "cuda")
        else (lambda: torch.no_grad())
    )

    results_by_w: dict[str, Any] = {}
    for cw_val in weights:
        t_w = time.time()
        ranked_all: list[list[str]] = [[] for _ in range(n_q)]
        cand_counts: list[int] = [0] * n_q
        cat_reach_pos = 0.0
        short_of_100 = 0

        for start in range(0, n_q, eval_batch):
            end = min(start + eval_batch, n_q)
            idx_np = order[start:end]
            B = len(idx_np)
            max_len = int(q_lens[idx_np].max())
            inp = torch.full(
                (B, max_len), tokenizer.pad_token_id or 0, dtype=torch.long
            )
            attn = torch.zeros((B, max_len), dtype=torch.long)
            for i, q_idx in enumerate(idx_np):
                toks = encoded_q[int(q_idx)]
                inp[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                attn[i, : len(toks)] = 1
            inp = inp.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)

            batch_feas_gpu = None
            if cw_val != 0.0:
                bf_cpu = np.zeros((B, n_nodes), dtype=np.float32)
                for i, q_idx in enumerate(idx_np):
                    sp = q_nz_nodes[int(q_idx)]
                    if sp is not None:
                        bf_cpu[i, sp[0]] = sp[1]
                batch_feas_gpu = torch.from_numpy(bf_cpu).to(device, non_blocking=True)

            with ctx_fn():
                enc_out = model.encoder(
                    input_ids=inp, attention_mask=attn, return_dict=True
                )
                dec_in = torch.full(
                    (B, 1), dec_start_id, dtype=torch.long, device=device
                )
                cur_embeds = model.shared(dec_in)
                pkv = None
                cat_logits_last = None
                for step_i in range(model.num_latent_steps):
                    dec_out = model.decoder(
                        inputs_embeds=cur_embeds,
                        past_key_values=pkv,
                        encoder_hidden_states=enc_out.last_hidden_state,
                        encoder_attention_mask=attn,
                        use_cache=True,
                        return_dict=True,
                    )
                    cur_embeds = dec_out.last_hidden_state
                    pkv = dec_out.past_key_values
                    if step_i == model.num_latent_steps - 1 and category_width > 0:
                        cat_logits_last, _ = model.category_heads[step_i](
                            cur_embeds.squeeze(1)
                        )

                seq_out0 = cur_embeds * tie_scale if tie_scale != 1.0 else cur_embeds
                logits0 = model.lm_head(seq_out0)[:, 0, :].float()

            allowed_nodes = None
            if category_width > 0:
                k_cat = min(category_width, int(cat_logits_last.shape[-1]))
                top_cats = (
                    torch.topk(cat_logits_last.float(), k=k_cat, dim=-1)
                    .indices.cpu()
                    .tolist()
                )
                allowed_nodes = trie.union_allowed_nodes_for_batch(top_cats)
                for i, q_idx in enumerate(idx_np):
                    union_sids = set()
                    for c in top_cats[i]:
                        union_sids.update(trie.cat_sids.get(c, ()))
                    cand_counts[int(q_idx)] = len(union_sids)
                    pos_b = queries[int(q_idx)]["pos_binary"]
                    cat_reach_pos += sum(1 for s in pos_b if s in union_sids) / max(
                        len(pos_b), 1
                    )
            else:
                total_sids = len(trie.sid_str_to_nodes)
                for q_idx in idx_np:
                    cand_counts[int(q_idx)] = total_sids

            lp0 = F.log_softmax(logits0, dim=-1).index_select(1, sid_vocab_gpu[0])
            child0 = next_node_tbl[0].unsqueeze(0).expand(B, 256)
            valid0 = child0 >= 0
            if allowed_nodes is not None:
                al0 = allowed_nodes[0]
                m0 = al0.shape[1]
                pos = torch.searchsorted(al0, child0.contiguous()).clamp_max(m0 - 1)
                valid0 = valid0 & (al0.gather(1, pos) == child0)

            if batch_feas_gpu is not None:
                feas0 = batch_feas_gpu.gather(1, child0.clamp_min(0))
                lp0 = lp0 + float(cw_val) * feas0

            scores0 = torch.where(valid0, lp0, neg_inf)
            beam_scores, top_c0 = torch.topk(scores0, k=num_beams, dim=-1)
            cur_nodes = next_node_tbl[0][top_c0].long()
            alive = torch.isfinite(beam_scores) & (cur_nodes >= 0)
            cur_nodes = torch.where(alive, cur_nodes, torch.full_like(cur_nodes, -1))
            cur_nodes_safe = cur_nodes.clamp_min(0)
            next_toks = sid_vocab_gpu[0][top_c0].reshape(B * num_beams, 1)

            pkv.batch_repeat_interleave(num_beams)
            attn_k = attn.repeat_interleave(num_beams, dim=0)
            enc_h_k = enc_out.last_hidden_state.repeat_interleave(num_beams, dim=0)
            batch_offsets = (torch.arange(B, device=device) * num_beams).unsqueeze(1)

            for d in range(1, 4):
                with ctx_fn():
                    dec_out = model.decoder(
                        input_ids=next_toks,
                        past_key_values=pkv,
                        encoder_hidden_states=enc_h_k,
                        encoder_attention_mask=attn_k,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = dec_out.past_key_values
                    seq_out = dec_out.last_hidden_state
                    if tie_scale != 1.0:
                        seq_out = seq_out * tie_scale
                    logits_d = model.lm_head(seq_out)[:, 0, :].float()

                lp_d = (
                    F.log_softmax(logits_d, dim=-1)
                    .index_select(1, sid_vocab_gpu[d])
                    .reshape(B, num_beams, 256)
                )
                child_d = next_node_tbl[cur_nodes_safe]
                valid_d = (child_d >= 0) & (cur_nodes.unsqueeze(-1) >= 0)
                if allowed_nodes is not None:
                    ald = allowed_nodes[d]
                    md = ald.shape[1]
                    c_flat = child_d.reshape(B, num_beams * 256)
                    pos = torch.searchsorted(ald, c_flat).clamp_max(md - 1)
                    valid_d = valid_d & (ald.gather(1, pos) == c_flat).reshape(
                        B, num_beams, 256
                    )

                if batch_feas_gpu is not None:
                    c_safe = child_d.clamp_min(0).reshape(B, num_beams * 256)
                    feas_d = batch_feas_gpu.gather(1, c_safe).reshape(
                        B, num_beams, 256
                    )
                    lp_d = lp_d + float(cw_val) * feas_d

                cand_scores = beam_scores.unsqueeze(-1) + torch.where(
                    valid_d, lp_d, neg_inf
                )
                flat_scores = cand_scores.reshape(B, num_beams * 256)
                beam_scores, top_flat = torch.topk(flat_scores, k=num_beams, dim=-1)
                parent_beam = top_flat // 256
                local_c = top_flat % 256

                parent_nodes = cur_nodes_safe.gather(1, parent_beam)
                cur_nodes = next_node_tbl[parent_nodes, local_c].long()
                alive = torch.isfinite(beam_scores) & (cur_nodes >= 0)
                cur_nodes = torch.where(alive, cur_nodes, torch.full_like(cur_nodes, -1))
                cur_nodes_safe = cur_nodes.clamp_min(0)
                next_toks = sid_vocab_gpu[d][local_c].reshape(B * num_beams, 1)

                flat_beam_idx = (batch_offsets + parent_beam).reshape(-1)
                pkv.self_attention_cache.batch_select_indices(flat_beam_idx)

            with ctx_fn():
                dec_out = model.decoder(
                    input_ids=next_toks,
                    past_key_values=pkv,
                    encoder_hidden_states=enc_h_k,
                    encoder_attention_mask=attn_k,
                    use_cache=False,
                    return_dict=True,
                )
                seq_out = dec_out.last_hidden_state
                if tie_scale != 1.0:
                    seq_out = seq_out * tie_scale
                logits_eos = model.lm_head(seq_out)[:, 0, :].float()

            lp_eos = F.log_softmax(logits_eos, dim=-1)[:, eos_id].reshape(B, num_beams)
            final_scores = torch.where(cur_nodes >= 0, beam_scores + lp_eos, neg_inf)
            sorted_scores, sort_idx = torch.sort(final_scores, dim=-1, descending=True)
            final_nodes = cur_nodes.gather(1, sort_idx).cpu().numpy()
            sorted_scores_cpu = sorted_scores.cpu().numpy()

            for i, q_idx in enumerate(idx_np):
                ranked = []
                seen = set()
                for nid, sc in zip(final_nodes[i], sorted_scores_cpu[i]):
                    if nid >= 0 and np.isfinite(sc):
                        s = leaf_sid_str[int(nid)]
                        if s and s not in seen:
                            seen.add(s)
                            ranked.append(s)
                if len(ranked) < num_beams:
                    short_of_100 += 1
                ranked_all[int(q_idx)] = ranked

        dual = compute_dual_metrics(ranked_all, queries)
        results_by_w[f"w{cw_val:.2f}"] = {
            "constraint_weight": float(cw_val),
            "elapsed_sec": round(time.time() - t_w, 2),
            "cat_width": category_width,
            "cat_oracle_recall": (
                round(100.0 * cat_reach_pos / n_q, 3) if category_width > 0 else 100.0
            ),
            "short_of_100": short_of_100,
            "graded": dual["graded"],
            "binary": dual["binary"],
            "ranked_lists": ranked_all,
            "candidate_counts": cand_counts,
        }

    return {
        "queries": n_q,
        "constrained_queries": n_constrained,
        "compile_sec": round(compile_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "results": results_by_w,
    }


def verify_against_hf(
    model,
    tokenizer,
    queries,
    trie,
    sid_vocab_table,
    device,
    n_check=16,
    category_width=3,
    use_bf16=False,
):
    """Compare fast batched GPU beam search against reference HF model.generate on n_check queries."""
    sub_q = queries[:n_check]
    fast_res = evaluate_esci_fast(
        model,
        tokenizer,
        sub_q,
        trie,
        sid_vocab_table,
        num_beams=100,
        category_width=category_width,
        eval_batch=min(16, n_check),
        device=device,
        use_bf16=use_bf16,
    )
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    dec_start_id = (
        model.config.decoder_start_token_id
        if model.config.decoder_start_token_id is not None
        else 0
    )

    hf_ranked = []
    t0 = time.time()
    ctx = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if (use_bf16 and device.type == "cuda")
        else (lambda: torch.no_grad())
    )
    with torch.inference_mode():
        for q in sub_q:
            inp = tokenizer(
                q["query"], return_tensors="pt", max_length=512, truncation=True
            ).to(device)
            with ctx():
                if category_width > 0:
                    pred_cates = model.predict_latent_categories(
                        input_ids=inp["input_ids"],
                        attention_mask=inp["attention_mask"],
                        top_k=category_width,
                    )
                    cids = sorted(set(pred_cates[-1][0].cpu().tolist()))
                    sids = set()
                    for c in cids:
                        sids.update(trie.cat_sids.get(c, ()))
                else:
                    sids = set(trie.sid_str_to_nodes.keys())
                seqs = [
                    [dec_start_id]
                    + tokenizer.encode(s, add_special_tokens=False)
                    + [eos_id]
                    for s in sids
                ]
                allowed = prefix_allowed_tokens_fn(Trie(seqs))
                out = model.generate(
                    input_ids=inp["input_ids"],
                    attention_mask=inp["attention_mask"],
                    max_new_tokens=6,
                    num_beams=100,
                    num_return_sequences=100,
                    prefix_allowed_tokens_fn=allowed,
                    output_scores=True,
                    return_dict_in_generate=True,
                    early_stopping=True,
                )
            dec = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
            seen, clean = set(), []
            for s in dec:
                s = s.strip().replace(" ", "")
                if s and s not in seen:
                    seen.add(s)
                    clean.append(s)
            hf_ranked.append(clean)
    t_hf = time.time() - t0
    hf_dual = compute_dual_metrics(hf_ranked, sub_q)

    top10_match = np.mean(
        [a[:10] == b[:10] for a, b in zip(fast_res["ranked_lists"], hf_ranked)]
    )
    top100_jaccard = np.mean(
        [
            len(set(a[:100]) & set(b[:100]))
            / max(len(set(a[:100]) | set(b[:100])), 1)
            for a, b in zip(fast_res["ranked_lists"], hf_ranked)
        ]
    )
    print(
        json.dumps(
            {
                "parity_check_queries": n_check,
                "use_bf16": use_bf16,
                "hf_sec": round(t_hf, 2),
                "fast_sec": fast_res["elapsed_sec"],
                "speedup": round(t_hf / max(fast_res["elapsed_sec"], 1e-6), 1),
                "top10_exact_match": float(top10_match),
                "top100_jaccard": float(top100_jaccard),
                "hf_graded": hf_dual["graded"],
                "fast_graded": fast_res["graded"],
                "hf_binary": hf_dual["binary"],
                "fast_binary": fast_res["binary"],
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locale", choices=["us", "es", "jp"], required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--index-file", type=Path, default=None)
    p.add_argument("--category-width", type=int, default=3)
    p.add_argument("--num-beams", type=int, default=100)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--decoding", choices=["standard", "guided"], default="standard")
    p.add_argument("--constraint-weights", type=str, default="")
    p.add_argument("--lexical-weight", type=float, default=0.25)
    p.add_argument("--max-lexical-features", type=int, default=2)
    p.add_argument("--max-lexical-df-ratio", type=float, default=0.02)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--verify-hf", type=int, default=0)
    p.add_argument("--custom-population", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    bundle = load_locale_bundle(
        args.locale, data_root=args.data_root, index_file=args.index_file
    )
    model, tokenizer = load_calir_model_and_tokenizer(
        args.checkpoint, args.locale, bundle, device
    )
    sid_vocab_table, _ = load_sid_vocab_table(tokenizer, bundle["indices"])
    trie = FastESCICatalogTrie(bundle, device)
    queries = build_esci_queries_test(
        bundle, check_expected_queries=not args.custom_population
    )

    if args.decoding == "guided":
        ev_cfg = config_for(args.locale).get("evaluation", {})
        if args.constraint_weights:
            cws = [float(x.strip()) for x in args.constraint_weights.split(",") if x.strip()]
        else:
            cws = [float(ev_cfg.get("constraint_weight", 2.0))]
        item_nodes = build_item_to_trie_nodes(bundle, trie)
        item_meta_path = str(bundle["droot"] / f"{bundle['dataset']}.item.json")
        catalog = LexicalCatalog(
            item_meta_path,
            max_lexical_features=args.max_lexical_features,
            lexical_weight=args.lexical_weight,
            max_lexical_df_ratio=args.max_lexical_df_ratio,
            unicode_nfkc=True,
            enable_measurements=True,
            enable_negation=False,
        )
        res = evaluate_esci_guided_fast(
            model,
            tokenizer,
            queries,
            trie,
            sid_vocab_table,
            catalog,
            item_nodes,
            num_beams=args.num_beams,
            category_width=args.category_width,
            constraint_weights=cws,
            lexical_weight=args.lexical_weight,
            eval_batch=args.eval_batch,
            device=device,
            use_bf16=not args.fp32,
        )
        out_summary = {
            "locale": args.locale,
            "checkpoint": str(args.checkpoint),
            "decoding": "guided",
            "queries": res["queries"],
            "constrained_queries": res["constrained_queries"],
            "compile_sec": res["compile_sec"],
            "total_sec": res["total_sec"],
            "results": {
                k: {
                    kk: vv
                    for kk, vv in v.items()
                    if kk not in ("ranked_lists", "candidate_counts")
                }
                for k, v in res["results"].items()
            },
        }
        print("EVAL_RESULT=" + json.dumps(out_summary, indent=2), flush=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
            )
        return

    if args.verify_hf > 0:
        verify_against_hf(
            model,
            tokenizer,
            queries,
            trie,
            sid_vocab_table,
            device,
            n_check=args.verify_hf,
            category_width=args.category_width,
            use_bf16=not args.fp32,
        )
        return

    res = evaluate_esci_fast(
        model,
        tokenizer,
        queries,
        trie,
        sid_vocab_table,
        num_beams=args.num_beams,
        category_width=args.category_width,
        eval_batch=args.eval_batch,
        device=device,
        use_bf16=not args.fp32,
    )
    out_summary = {
        k: v for k, v in res.items() if k not in ("ranked_lists", "candidate_counts")
    }
    out_summary["locale"] = args.locale
    out_summary["checkpoint"] = str(args.checkpoint)
    print("EVAL_RESULT=" + json.dumps(out_summary, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
