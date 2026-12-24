"""ESCI query/product data, category mapping, catalog trie, and dual (graded + binary) SID evaluator."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import sha256

LOCALE_DEFAULTS = {
    "us": {
        "dataset": "esci_us",
        "backbone": "t5",
        "pretrained": "google-t5/t5-base",
        "expected_test_queries": 6014,
    },
    "es": {
        "dataset": "esci_es",
        "backbone": "mt5",
        "pretrained": "google/mt5-base",
        "expected_test_queries": 1656,
    },
    "jp": {
        "dataset": "esci_jp",
        "backbone": "mt5",
        "pretrained": "google/mt5-base",
        "expected_test_queries": 1883,
    },
}

ESCI_GRADED = {"E": 3, "S": 2, "C": 1}
SID_TOKEN_RE = re.compile(r"<([a-z])_([0-9]+)>")


def load_locale_bundle(
    locale: str,
    *,
    data_root: str | Path = "data",
    index_file: str | Path | None = None,
    residual_cache: str | Path | None = None,
    base_model: str | None = None,
    latent_token_length: int = 3,
) -> dict[str, Any]:
    if locale not in LOCALE_DEFAULTS:
        raise ValueError(f"Unsupported locale: {locale!r}")
    defaults = LOCALE_DEFAULTS[locale]
    ds = defaults["dataset"]
    droot = Path(data_root) / ds
    index_path = Path(index_file) if index_file else (droot / f"{ds}.index.json")
    cache_path = Path(residual_cache) if residual_cache else (droot / "residuals")

    asset = {
        "dataset": ds,
        "backbone": defaults["backbone"],
        "pretrained": base_model or defaults["pretrained"],
        "data_path": str(Path(data_root)),
        "cache": str(cache_path),
        "index_path": str(index_path),
        "expected_test_queries": defaults["expected_test_queries"],
    }

    category_path = droot / "product_categories.json"
    product_map_path = droot / "product_id_to_index.json"

    with category_path.open("r", encoding="utf-8") as f:
        raw_cats = json.load(f)
    cate_ids: list[dict[str, int]] = []
    product_id_to_category: dict[str, list[int]] = {}
    for pid, cates in raw_cats.items():
        if not isinstance(cates, list):
            continue
        cur = []
        for lvl, name in enumerate(cates):
            while len(cate_ids) <= lvl:
                cate_ids.append({})
            mp = cate_ids[lvl]
            if name not in mp:
                mp[name] = len(mp)
            cur.append(mp[name])
        product_id_to_category[pid] = cur
    cate_num = [len(mp) for mp in cate_ids]
    num_categories_list = cate_num[:latent_token_length]

    with index_path.open("r", encoding="utf-8") as f:
        indices: dict[str, list[str]] = json.load(f)
    with product_map_path.open("r", encoding="utf-8") as f:
        product_id_to_index: dict[str, int] = json.load(f)

    # Deterministic SID and category token ordering.
    new_tokens_set = set()
    for idx_toks in indices.values():
        for t in idx_toks:
            new_tokens_set.add(t)
    for lvl, n_c in enumerate(cate_num):
        if lvl >= latent_token_length:
            continue
        for i in range(n_c):
            new_tokens_set.add(f"<class_{lvl}_{i}>")
    new_tokens_set.add("<retrieval>")
    new_tokens = sorted(new_tokens_set)

    # Map each SID string to its category path.
    index_to_category: dict[str, list[int]] = {}
    for pid, cpath in product_id_to_category.items():
        sid = "".join(indices[str(product_id_to_index[str(pid)])])
        index_to_category[sid] = cpath

    contract = {
        "sid_sha256": sha256(index_path),
        "categories_sha256": sha256(category_path),
        "products_sha256": sha256(product_map_path),
    }

    return {
        "asset": asset,
        "dataset": ds,
        "droot": droot,
        "index_path": index_path,
        "cache_path": cache_path,
        "contract": contract,
        "product_id_to_category": product_id_to_category,
        "product_id_to_index": product_id_to_index,
        "indices": indices,
        "cate_num": cate_num,
        "num_categories_list": num_categories_list,
        "new_tokens": new_tokens,
        "index_to_category": index_to_category,
    }


def load_sid_vocab_table(
    tokenizer, indices: dict[str, list[str]]
) -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    """Return sid_tok_ids[4, 256] mapping (level, code_0..255) -> tokenizer vocab id."""
    prefixes = ["a", "b", "c", "d"]
    used_tokens = {tok for toks in indices.values() for tok in toks}
    unk_id = tokenizer.unk_token_id
    table = np.zeros((4, 256), dtype=np.int64)
    inv_map: dict[int, tuple[int, int]] = {}
    for lvl, ch in enumerate(prefixes):
        for code in range(256):
            tok = f"<{ch}_{code}>"
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid is None or tid == unk_id:
                if tok in used_tokens:
                    raise ValueError(f"SID token {tok} is missing from tokenizer vocabulary")
                continue
            table[lvl, code] = int(tid)
            inv_map[int(tid)] = (lvl, code)
    return table, inv_map


def parse_sid_codes(sid_tokens: list[str]) -> tuple[int, int, int, int]:
    out = []
    for tok in sid_tokens:
        m = SID_TOKEN_RE.fullmatch(tok)
        assert m is not None, f"Bad SID token {tok}"
        out.append(int(m.group(2)))
    return (out[0], out[1], out[2], out[3])


def build_esci_queries_test(
    bundle: dict[str, Any],
    latent_token_length: int = 3,
    *,
    check_expected_queries: bool = True,
):
    """Build official test queries (6014 US / 1656 ES / 1883 JP) + both graded & binary targets."""
    droot = bundle["droot"]
    ds = bundle["dataset"]
    indices = bundle["indices"]
    pid2idx = bundle["product_id_to_index"]
    idx2cat = bundle["index_to_category"]

    with (droot / f"{ds}.test.seen.json").open("r", encoding="utf-8") as f:
        test_raw = json.load(f)

    q_sid_graded: dict[tuple[str, str], int] = defaultdict(int)
    qrels_path = droot / "test_qrels.txt"
    if qrels_path.exists():
        with qrels_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 3:
                    continue
                q, item_idx, rel = parts
                sid = "".join(indices[str(item_idx)])
                q_sid_graded[(q, sid)] = max(q_sid_graded[(q, sid)], int(rel))

    queries = []
    for query, docs in test_raw.items():
        pos_sids_binary: set[str] = set()
        pos_sids_graded: dict[str, float] = {}
        first_cate = None
        for pid, label in docs:
            if label not in ESCI_GRADED:
                continue
            sid = "".join(indices[str(pid2idx[str(pid)])])
            if first_cate is None:
                first_cate = idx2cat[sid]
            pos_sids_binary.add(sid)
            rel_val = float(q_sid_graded.get((query, sid), ESCI_GRADED[label]))
            pos_sids_graded[sid] = max(pos_sids_graded.get(sid, 0.0), rel_val)
        if first_cate is None or len(first_cate) < latent_token_length:
            continue
        queries.append(
            {
                "query": "<retrieval>" + query,
                "raw_query": query,
                "pos_binary": pos_sids_binary,
                "pos_graded": pos_sids_graded,
            }
        )
    if check_expected_queries:
        expected = bundle["asset"]["expected_test_queries"]
        assert len(queries) == expected, (
            f"Expected {expected} test queries, got {len(queries)}"
        )
    return queries


def build_esci_train_and_val(
    bundle: dict[str, Any],
    val_ratio: float = 0.05,
    split_seed: int = 42,
    latent_token_length: int = 3,
):
    """Build ESCI training pairs and optional query-disjoint validation queries."""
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

    train_rows = []
    val_queries = []
    for query, docs in train_raw.items():
        rel_items = []
        cates_group = []
        pos_binary: set[str] = set()
        pos_graded: dict[str, float] = {}
        first_cate = None
        for pid, label in docs:
            if label not in ESCI_GRADED:
                continue
            item_idx = int(pid2idx[str(pid)])
            sid_toks = indices[str(item_idx)]
            sid_str = "".join(sid_toks)
            cate = idx2cat[sid_str]
            if first_cate is None:
                first_cate = cate
            rel_items.append((item_idx, sid_toks, sid_str, cate, ESCI_GRADED[label]))
            if cate not in cates_group:
                cates_group.append(cate)
            pos_binary.add(sid_str)
            pos_graded[sid_str] = max(
                pos_graded.get(sid_str, 0.0), float(ESCI_GRADED[label])
            )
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
        else:
            for item_idx, sid_toks, sid_str, cate, rel_grade in rel_items:
                train_rows.append(
                    {
                        "query": "<retrieval>" + query,
                        "item_idx": item_idx,
                        "sid_codes": parse_sid_codes(sid_toks),
                        "cate": cate[:latent_token_length],
                        "group_cates": [c[:latent_token_length] for c in cates_group],
                        "rel_grade": rel_grade,
                    }
                )
    return train_rows, val_queries


class FastESCICatalogTrie:
    """GPU-resident 4-level ESCI catalog trie with per-level-2-category node index."""

    def __init__(
        self,
        bundle: dict[str, Any],
        device: torch.device,
        latent_token_length: int = 3,
    ):
        self.device = device
        indices = bundle["indices"]
        idx2cat = bundle["index_to_category"]

        node_map: dict[tuple[int, ...], int] = {(): 0}
        children_dict: dict[int, dict[int, int]] = defaultdict(dict)
        leaf_sid_str: list[str] = [""]
        sid_str_to_nodes: dict[str, tuple[int, int, int, int]] = {}

        unique_sids: dict[str, tuple[int, int, int, int]] = {}
        for _, toks in indices.items():
            s = "".join(toks)
            if s not in unique_sids:
                unique_sids[s] = parse_sid_codes(toks)

        for sid_str, codes in unique_sids.items():
            parent = 0
            path_nodes = []
            for d in range(4):
                c = codes[d]
                pref = codes[: d + 1]
                nid = node_map.get(pref)
                if nid is None:
                    nid = len(leaf_sid_str)
                    node_map[pref] = nid
                    leaf_sid_str.append("")
                    children_dict[parent][c] = nid
                if d == 3:
                    leaf_sid_str[nid] = sid_str
                path_nodes.append(nid)
                parent = nid
            sid_str_to_nodes[sid_str] = (
                path_nodes[0],
                path_nodes[1],
                path_nodes[2],
                path_nodes[3],
            )

        n_nodes = len(leaf_sid_str)
        next_node = np.full((n_nodes, 256), -1, dtype=np.int32)
        for p, ch in children_dict.items():
            for c, cid in ch.items():
                next_node[p, c] = cid

        self.n_nodes = n_nodes
        self.leaf_sid_str = leaf_sid_str
        self.sid_str_to_nodes = sid_str_to_nodes
        self.next_node_gpu = torch.from_numpy(next_node).to(device)

        step_idx = latent_token_length - 1
        cat_sets: list[dict[int, set[int]]] = [defaultdict(set) for _ in range(4)]
        cat_sids: dict[int, set[str]] = defaultdict(set)
        for sid_str, cpath in idx2cat.items():
            if len(cpath) <= step_idx:
                continue
            nodes = sid_str_to_nodes.get(sid_str)
            if nodes is None:
                continue
            cid = int(cpath[step_idx])
            cat_sids[cid].add(sid_str)
            for d in range(4):
                cat_sets[d][cid].add(nodes[d])

        self.cat_nodes: list[dict[int, np.ndarray]] = [
            {cid: np.array(sorted(s), dtype=np.int32) for cid, s in cat_sets[d].items()}
            for d in range(4)
        ]
        self.cat_sids = cat_sids

    def union_allowed_nodes_for_batch(
        self, cat_ids_batch: list[list[int]]
    ) -> list[torch.Tensor]:
        """For each depth d in 0..3, return padded sorted int32 tensor [B, M_d] on device."""
        SENTINEL = 1 << 30
        B = len(cat_ids_batch)
        out = []
        for d in range(4):
            cmap = self.cat_nodes[d]
            rows = []
            max_m = 1
            for cids in cat_ids_batch:
                parts = [cmap[c] for c in cids if c in cmap]
                if not parts:
                    arr = np.empty((0,), dtype=np.int32)
                elif len(parts) == 1:
                    arr = parts[0]
                else:
                    arr = np.unique(np.concatenate(parts))
                rows.append(arr)
                if arr.size > max_m:
                    max_m = arr.size
            mat = np.full((B, max_m), SENTINEL, dtype=np.int32)
            for i, arr in enumerate(rows):
                if arr.size > 0:
                    mat[i, : arr.size] = arr
            out.append(torch.from_numpy(mat).to(self.device, non_blocking=True))
        return out


def compute_dual_metrics(
    ranked_lists: list[list[str]], queries: list[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """Compute both graded (E=3, S=2, C=1) and binary (E=S=C=1) retrieval metrics."""
    n = len(queries)
    g_tot = {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "recall@100": 0.0,
        "ndcg@10": 0.0,
        "ndcg@100": 0.0,
    }
    b_tot = {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "recall@100": 0.0,
        "ndcg@10": 0.0,
        "ndcg@100": 0.0,
    }

    for ranked, q in zip(ranked_lists, queries):
        pos_b = q["pos_binary"]
        pos_g = q["pos_graded"]
        n_pos = max(len(pos_b), 1)
        for k in (5, 10, 100):
            r = 100.0 * sum(1 for s in ranked[:k] if s in pos_b) / n_pos
            g_tot[f"recall@{k}"] += r
            b_tot[f"recall@{k}"] += r

        for k in (10, 100):
            dcg_b = sum(
                1.0 / math.log2(i + 2)
                for i, s in enumerate(ranked[:k])
                if s in pos_b
            )
            idcg_b = sum(
                1.0 / math.log2(i + 2) for i in range(min(k, len(pos_b)))
            )
            b_tot[f"ndcg@{k}"] += (100.0 * dcg_b / idcg_b) if idcg_b > 0 else 0.0

        ideal_g = sorted(pos_g.values(), reverse=True)
        for k in (10, 100):
            dcg_g = sum(
                pos_g.get(s, 0.0) / math.log2(i + 2)
                for i, s in enumerate(ranked[:k])
            )
            idcg_g = sum(
                v / math.log2(i + 2) for i, v in enumerate(ideal_g[:k])
            )
            g_tot[f"ndcg@{k}"] += (100.0 * dcg_g / idcg_g) if idcg_g > 0 else 0.0

    return {
        "graded": {k: v / n for k, v in g_tot.items()},
        "binary": {k: v / n for k, v in b_tot.items()},
    }
