#!/usr/bin/env python3
"""Optional train-split self-mining of Top-K catalog hard-negative SIDs and leaf categories.

Runs strictly on the locale training split (never reads test queries or test judgments)
to extract high-scoring false-positive SIDs and confusing leaf categories for optional
Stage-2 refinement (`--stage2 --mined-hn-file ...`). Disabled by default in single-stage training.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .esci_data import (
    ESCI_GRADED,
    FastESCICatalogTrie,
    load_locale_bundle,
    load_sid_vocab_table,
    parse_sid_codes,
)
from .eval_fast_esci import load_calir_model_and_tokenizer


def build_train_queries_for_mining(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    droot = bundle["droot"]
    ds = bundle["dataset"]
    indices = bundle["indices"]
    pid2idx = bundle["product_id_to_index"]
    idx2cat = bundle["index_to_category"]
    with (droot / f"{ds}.train.json").open("r", encoding="utf-8") as f:
        raw = json.load(f)

    queries: list[dict[str, Any]] = []
    for q, docs in raw.items():
        pos_sids: set[str] = set()
        pos_leaf_cats: set[int] = set()
        for pid, label in docs:
            if label not in ESCI_GRADED:
                continue
            item_idx = pid2idx.get(str(pid))
            if item_idx is None:
                continue
            sid_toks = indices.get(str(int(item_idx)))
            if not sid_toks:
                continue
            sid_str = "".join(sid_toks)
            pos_sids.add(sid_str)
            cate = idx2cat.get(sid_str, [])
            if len(cate) >= 3:
                pos_leaf_cats.add(int(cate[2]))
        if not pos_sids:
            continue
        queries.append(
            {
                "query": "<retrieval>" + q,
                "raw_query": q,
                "pos_sids": pos_sids,
                "pos_leaf_cats": pos_leaf_cats,
            }
        )
    return queries


@torch.inference_mode()
def mine_hard_negatives(
    model,
    tokenizer,
    queries: list[dict[str, Any]],
    trie: FastESCICatalogTrie,
    sid_vocab_table: np.ndarray,
    *,
    num_beams: int = 32,
    category_width: int = 5,
    top_cat_k: int = 8,
    max_same: int = 12,
    max_diff: int = 8,
    max_neg_cats: int = 6,
    eval_batch: int = 64,
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    model.eval()
    n_q = len(queries)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    dec_start_id = (
        model.config.decoder_start_token_id
        if model.config.decoder_start_token_id is not None
        else 0
    )
    tie_scale = (
        (float(model.config.d_model) ** -0.5)
        if getattr(model.config, "tie_word_embeddings", True)
        else 1.0
    )
    sid_vocab_gpu = [
        torch.tensor(sid_vocab_table[d], dtype=torch.long, device=device)
        for d in range(4)
    ]

    enc_all = tokenizer(
        [q["query"] for q in queries],
        add_special_tokens=True,
        truncation=True,
        max_length=128,
    )["input_ids"]
    order = np.argsort([len(x) for x in enc_all], kind="stable")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    next_node_tbl = trie.next_node_gpu
    leaf_sid_str = trie.leaf_sid_str
    sid_to_cat: dict[str, int] = {}
    sid_to_codes: dict[str, tuple[int, int, int, int]] = {}
    for c, sids in trie.cat_sids.items():
        for s in sids:
            sid_to_cat[s] = int(c)
    for s in leaf_sid_str:
        if s:
            toks = s.replace("><", "> <").split()
            if len(toks) == 4:
                sid_to_codes[s] = parse_sid_codes(toks)

    by_query: dict[str, dict[str, Any]] = {}
    neg_inf = float("-inf")
    r5_sum = 0.0
    q_same = 0
    q_diff = 0
    q_ncat = 0
    tot_same = 0
    tot_diff = 0
    amp_enabled = use_bf16 and (device.type == "cuda")

    for b_start in range(0, n_q, eval_batch):
        idx_np = order[b_start : b_start + eval_batch]
        B = len(idx_np)
        seqs = [enc_all[int(i)] for i in idx_np]
        max_l = max(len(x) for x in seqs)
        inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        for i, x in enumerate(seqs):
            inp[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
        attn = inp.ne(pad_id).long()

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            enc_out = model.encoder(
                input_ids=inp, attention_mask=attn, return_dict=True
            )
            dec_in = torch.full((B, 1), dec_start_id, dtype=torch.long, device=device)
            cur_embeds = model.shared(dec_in)
            pkv = None
            last_cat_logits = None
            for step_i in range(model.num_latent_steps):
                dec_out = model.decoder(
                    inputs_embeds=cur_embeds,
                    past_key_values=pkv,
                    encoder_hidden_states=enc_out.last_hidden_state,
                    encoder_attention_mask=attn,
                    use_cache=True,
                    return_dict=True,
                )
                last_h = dec_out.last_hidden_state
                pkv = dec_out.past_key_values
                if step_i == model.num_latent_steps - 1:
                    last_cat_logits, _ = model.category_heads[step_i](last_h.squeeze(1))
                    last_cat_logits = last_cat_logits.float()
                cur_embeds = last_h

            seq0 = cur_embeds * tie_scale if tie_scale != 1.0 else cur_embeds
            logits0 = model.lm_head(seq0)[:, 0, :].float()

        assert last_cat_logits is not None
        k_cat = min(max(category_width, top_cat_k), int(last_cat_logits.shape[-1]))
        top_cats = torch.topk(last_cat_logits, k=k_cat, dim=-1).indices.cpu().numpy()

        cids_list = [
            sorted(set(int(c) for c in top_cats[i, :category_width])) for i in range(B)
        ]
        allowed_nodes = trie.union_allowed_nodes_for_batch(cids_list)

        lp0 = F.log_softmax(logits0, dim=-1).index_select(1, sid_vocab_gpu[0])
        child0 = next_node_tbl[0].unsqueeze(0).expand(B, 256)
        valid0 = child0 >= 0
        al0 = allowed_nodes[0]
        m0 = al0.shape[1]
        pos0 = torch.searchsorted(al0, child0.contiguous()).clamp_max(m0 - 1)
        valid0 = valid0 & (al0.gather(1, pos0) == child0)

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
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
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
            ald = allowed_nodes[d]
            md = ald.shape[1]
            c_flat = child_d.reshape(B, num_beams * 256)
            posd = torch.searchsorted(ald, c_flat).clamp_max(md - 1)
            valid_d = valid_d & (ald.gather(1, posd) == c_flat).reshape(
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

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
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
            q_obj = queries[int(q_idx)]
            pos_sids = q_obj["pos_sids"]
            pos_cats = q_obj["pos_leaf_cats"]
            ranked = []
            seen = set()
            for nid, sc in zip(final_nodes[i], sorted_scores_cpu[i]):
                if nid >= 0 and np.isfinite(sc):
                    s = leaf_sid_str[int(nid)]
                    if s and s not in seen:
                        seen.add(s)
                        ranked.append(s)

            r5_sum += (
                100.0
                * sum(1 for s in ranked[:5] if s in pos_sids)
                / max(len(pos_sids), 1)
            )
            same_list = []
            diff_list = []
            for s in ranked:
                if s in pos_sids:
                    continue
                codes = sid_to_codes.get(s)
                if codes is None:
                    continue
                c = sid_to_cat.get(s, -1)
                if c in pos_cats:
                    if len(same_list) < max_same:
                        same_list.append(codes)
                else:
                    if len(diff_list) < max_diff:
                        diff_list.append(codes)
                if len(same_list) >= max_same and len(diff_list) >= max_diff:
                    break

            neg_cats = []
            for c in top_cats[i]:
                ci = int(c)
                if ci >= 0 and ci not in pos_cats and ci not in neg_cats:
                    neg_cats.append(ci)
                    if len(neg_cats) >= max_neg_cats:
                        break

            by_query[q_obj["raw_query"]] = {
                "same": same_list,
                "diff": diff_list,
                "neg_cats": neg_cats,
            }
            if same_list:
                q_same += 1
                tot_same += len(same_list)
            if diff_list:
                q_diff += 1
                tot_diff += len(diff_list)
            if neg_cats:
                q_ncat += 1

        if (b_start // eval_batch) % 50 == 0:
            print(
                f"  mined {min(b_start + B, n_q)}/{n_q} queries ({time.time() - t0:.1f}s)...",
                flush=True,
            )

    stats = {
        "train_queries": n_q,
        "elapsed_sec": round(time.time() - t0, 2),
        "train_R@5": round(r5_sum / max(n_q, 1), 3),
        "q_with_same_hn": q_same,
        "q_with_diff_hn": q_diff,
        "q_with_neg_cat": q_ncat,
        "total_same_hn": tot_same,
        "total_diff_hn": tot_diff,
    }
    return by_query, stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locale", choices=["us", "es", "jp"], required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--index-file", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-beams", type=int, default=32)
    p.add_argument("--category-width", type=int, default=5)
    p.add_argument("--top-cat-k", type=int, default=8)
    p.add_argument("--max-same", type=int, default=12)
    p.add_argument("--max-diff", type=int, default=8)
    p.add_argument("--max-neg-cats", type=int, default=6)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args(argv)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    bundle = load_locale_bundle(
        args.locale, data_root=args.data_root, index_file=args.index_file
    )
    model, tok = load_calir_model_and_tokenizer(
        args.checkpoint, args.locale, bundle, device
    )
    sid_vocab_table, _ = load_sid_vocab_table(tok, bundle["indices"])
    trie = FastESCICatalogTrie(bundle, device)
    queries = build_train_queries_for_mining(bundle)
    print(
        f"Mining train-split hard negatives for {len(queries)} queries on {args.locale}...",
        flush=True,
    )

    by_query, stats = mine_hard_negatives(
        model,
        tok,
        queries,
        trie,
        sid_vocab_table,
        num_beams=args.num_beams,
        category_width=args.category_width,
        top_cat_k=args.top_cat_k,
        max_same=args.max_same,
        max_diff=args.max_diff,
        max_neg_cats=args.max_neg_cats,
        eval_batch=args.eval_batch,
        device=device,
        use_bf16=not args.fp32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    torch.save(
        {
            "locale": args.locale,
            "checkpoint": args.checkpoint,
            "stats": stats,
            "by_query": by_query,
        },
        tmp,
    )
    os.replace(tmp, args.output)
    print("MINED_STATS=" + json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
