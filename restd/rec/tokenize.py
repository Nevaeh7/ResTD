"""Step 2 (Recommendation): train or load 3-level RQ-VAE and export SIDs + ResTD teachers.

End-to-end Stage 1 tokenizer pipeline for Beauty, Instruments, and Yelp:
1. Train the 3-level RQ-VAE from item semantic embeddings (default), OR load a
   local/released RQ-VAE checkpoint (--rq-checkpoint / --use-released-rqvae).
2. Run full-catalog Sinkhorn quantization (seed 2020) and append the 4th
   collision-disambiguation suffix token to build item_codes.npy.
3. Replay exact residual trajectories along the final 3-level SIDs and export
   teacher.pt (residuals + codebooks) and manifest.json for Stage 2 GR training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..triton_restd import sqdist_fp32
from .rqvae import RecEmbDataset, RecRQVAE, RecRQVAETrainer, rqvae_from_checkpoint

EMBEDDING_FILES = {
    "beauty": "Beauty.emb-llama.npy",
    "instruments": "Instruments.emb-llama.npy",
    "yelp": "Yelp.emb-llama.npy",
}

RELEASED_RQVAE_REPOS = {
    "beauty": (
        "junchenfu/diger-rqvae-beauty",
        "d4501128dd9b2db3072376f66bbaa42995567b94c88c9befab0c349fa9a242ff",
    ),
    "instruments": (
        "junchenfu/diger-rqvae-instruments",
        "c0e435563e521e18b6b918cdf663485dedb994f6275210a8074de82db02a6b91",
    ),
    "yelp": (
        "junchenfu/diger-rqvae-yelp",
        "c8654acb6297e67dec73eed58cb4e7b464dc5a2dd51006068e36d95d07f56bb6",
    ),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def load_mapping(dataset_dir: Path, dataset: str) -> dict[str, int]:
    path = dataset_dir / f"{dataset}.emb_map.json"
    mapping = json.loads(path.read_text(encoding="utf-8"))
    values = sorted(mapping.values())
    if values != list(range(len(values))):
        raise ValueError(f"Item mapping is not contiguous from zero: {path}")
    if mapping.get("[PAD]") != 0:
        raise ValueError(f"Item mapping does not reserve zero for [PAD]: {path}")
    return mapping


@torch.no_grad()
def replay_residuals(
    latents: torch.Tensor, numeric_codes: torch.Tensor, codebooks: torch.Tensor
) -> torch.Tensor:
    """Replay final stored 3-level codes, including Sinkhorn-adjusted assignments."""
    if numeric_codes.shape != (len(latents), len(codebooks)):
        raise ValueError("One code per real RQ level is required")
    residual = latents.detach().float()
    trajectory = [residual]
    for level, book in enumerate(codebooks):
        codes = numeric_codes[:, level]
        if not bool(((codes >= 0) & (codes < len(book))).all()):
            raise ValueError("Invalid final RQ code")
        residual = residual - book.detach()[codes].float()
        trajectory.append(residual)
    return torch.stack(trajectory, dim=1)


@torch.inference_mode()
def build_item_codes(
    embedding_path: Path,
    checkpoint_path: Path,
    item_count_with_pad: int,
    device: torch.device,
    codebook_size: int = 256,
) -> tuple[np.ndarray, dict[str, Any]]:
    embeddings = np.load(embedding_path, mmap_mode="r")
    if embeddings.shape[0] + 1 != item_count_with_pad:
        raise ValueError(
            f"Embedding rows ({embeddings.shape[0]}) and item mapping "
            f"({item_count_with_pad}) disagree"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    rqvae = rqvae_from_checkpoint(checkpoint, int(embeddings.shape[1])).to(device)
    rqvae.eval()
    embedding_tensor = torch.tensor(embeddings, device=device, dtype=torch.float32)
    prefixes = rqvae.get_indices(embedding_tensor, use_sk=True).cpu().numpy().astype(np.int64)
    del embedding_tensor, rqvae, checkpoint
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if prefixes.ndim != 2 or prefixes.shape[1] != 3:
        raise ValueError(f"Expected three RQ levels, got {prefixes.shape}")
    if prefixes.min() < 0 or prefixes.max() >= codebook_size:
        raise ValueError("RQ-VAE returned an out-of-range code")

    prefix_counts: defaultdict[tuple[int, ...], int] = defaultdict(int)
    raw_codes = np.zeros((item_count_with_pad, 4), dtype=np.int64)
    max_conflict = 0
    for item_id, prefix in enumerate(prefixes, start=1):
        prefix_tuple = tuple(int(v) for v in prefix)
        suffix = prefix_counts[prefix_tuple]
        prefix_counts[prefix_tuple] += 1
        max_conflict = max(max_conflict, suffix + 1)
        raw_codes[item_id, :3] = prefix
        raw_codes[item_id, 3] = suffix
    if max_conflict > codebook_size:
        raise ValueError(
            f"Collision suffix requires {max_conflict} values, capacity is {codebook_size}"
        )

    token_codes = np.zeros_like(raw_codes)
    for level in range(4):
        token_codes[1:, level] = raw_codes[1:, level] + 1 + level * codebook_size
    unique_rows = np.unique(token_codes[1:], axis=0)
    if len(unique_rows) != item_count_with_pad - 1:
        raise ValueError("Collision suffix did not produce unique item codes")

    stats = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "embedding": str(embedding_path),
        "embedding_shape": list(embeddings.shape),
        "items_without_pad": int(prefixes.shape[0]),
        "unique_prefixes": len(prefix_counts),
        "collision_prefixes": sum(count > 1 for count in prefix_counts.values()),
        "collision_items": sum(count for count in prefix_counts.values() if count > 1),
        "max_conflict": max_conflict,
        "token_min": int(token_codes[1:].min()),
        "token_max": int(token_codes[1:].max()),
    }
    return token_codes, stats


def download_released_rqvae(dataset: str, target_dir: Path, verify_sha: bool = True) -> Path:
    from huggingface_hub import hf_hub_download

    repo_id, expected_sha = RELEASED_RQVAE_REPOS[dataset]
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "best_collision_model.pth"
    if not target_path.is_file():
        print(
            f"Downloading released RQ-VAE checkpoint from {repo_id} -> {target_path} ...",
            flush=True,
        )
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename="best_collision_model.pth",
            local_dir=str(target_dir),
        )
        target_path = Path(downloaded)
    if verify_sha:
        actual_sha = sha256_file(target_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Released RQ-VAE SHA-256 mismatch for {dataset}: {actual_sha} != {expected_sha}"
            )
    return target_path


def train_rqvae(
    embedding_path: Path,
    ckpt_dir: Path,
    rq_cfg: dict[str, Any],
    device: torch.device,
    seed: int = 2024,
) -> Path:
    seed_everything(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    dataset = RecEmbDataset(embedding_path)
    num_emb_list = list(rq_cfg["num_emb_list"])
    batch_size = int(rq_cfg["batch_size"])
    max_emb = max(num_emb_list)
    if batch_size < max_emb and len(dataset) >= max_emb:
        print(
            f"[rqvae] batch_size={batch_size} < max(num_emb_list)={max_emb}; "
            f"adjusting batch_size to {max_emb}",
            flush=True,
        )
        batch_size = max_emb

    train_args = Namespace(
        lr=float(rq_cfg["lr"]),
        epochs=int(rq_cfg["epochs"]),
        batch_size=batch_size,
        num_workers=int(rq_cfg.get("num_workers", 2)),
        eval_step=int(rq_cfg["eval_step"]),
        learner=str(rq_cfg.get("learner", "AdamW")),
        weight_decay=float(rq_cfg["weight_decay"]),
        lr_scheduler_type=str(rq_cfg.get("lr_scheduler_type", "linear")),
        warmup_epochs=int(rq_cfg.get("warmup_epochs", 50)),
        data_path=str(embedding_path),
        device=str(device),
        num_emb_list=num_emb_list,
        e_dim=int(rq_cfg["e_dim"]),
        quant_loss_weight=float(rq_cfg.get("quant_loss_weight", 1.0)),
        beta=float(rq_cfg["beta"]),
        layers=list(rq_cfg["layers"]),
        dropout_prob=float(rq_cfg.get("dropout_prob", 0.0)),
        bn=bool(rq_cfg.get("bn", False)),
        loss_type=str(rq_cfg.get("loss_type", "mse")),
        dist="l2",
        vq_type="vq",
        kmeans_init=bool(rq_cfg.get("kmeans_init", True)),
        kmeans_iters=int(rq_cfg.get("kmeans_iters", 100)),
        sk_epsilons=list(rq_cfg["sk_epsilons"]),
        sk_iters=int(rq_cfg["sk_iters"]),
        save_limit=int(rq_cfg.get("save_limit", 3)),
        ckpt_dir=str(ckpt_dir),
    )

    model = RecRQVAE(
        in_dim=dataset.dim,
        num_emb_list=train_args.num_emb_list,
        e_dim=train_args.e_dim,
        layers=train_args.layers,
        dropout_prob=train_args.dropout_prob,
        bn=train_args.bn,
        loss_type=train_args.loss_type,
        quant_loss_weight=train_args.quant_loss_weight,
        beta=train_args.beta,
        kmeans_init=train_args.kmeans_init,
        kmeans_iters=train_args.kmeans_iters,
        sk_epsilons=train_args.sk_epsilons,
        sk_iters=train_args.sk_iters,
    )
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        dataset,
        batch_size=train_args.batch_size,
        shuffle=True,
        num_workers=train_args.num_workers,
        pin_memory=pin_mem,
    )
    eval_loader = DataLoader(
        dataset,
        batch_size=train_args.batch_size,
        shuffle=False,
        num_workers=train_args.num_workers,
        pin_memory=pin_mem,
    )
    trainer = RecRQVAETrainer(
        args=train_args,
        model=model,
        steps_per_epoch=len(train_loader),
        ckpt_dir=ckpt_dir,
        device=device,
    )
    best_loss, best_collision, best_ckpt = trainer.fit(train_loader, eval_loader)
    print(
        f"RQVAE_TRAIN_DONE best_loss={best_loss:.6f} "
        f"best_collision_rate={best_collision:.6f} ckpt={best_ckpt}",
        flush=True,
    )
    return best_ckpt


@torch.no_grad()
def export_tokenizer(
    dataset: str,
    data_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    embedding_file: str,
    tokenizer_source: str,
    seed: int = 2020,
    device: torch.device | str = "cuda",
    force: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding = data_dir / embedding_file
    mapping_path = data_dir / f"{dataset}.emb_map.json"
    provenance = {
        "dataset": dataset,
        "rqvae_sha256": sha256_file(checkpoint),
        "embedding_sha256": sha256_file(embedding),
        "mapping_sha256": sha256_file(mapping_path),
        "tokenization_seed": seed,
        "format_version": 1,
    }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("provenance") == provenance:
            all_ok = all(
                (output_dir / name).is_file() and sha256_file(output_dir / name) == digest
                for name, digest in existing.get("artifacts", {}).items()
            )
            if all_ok:
                print(f"TOKENIZER_CACHE_VERIFIED={output_dir}", flush=True)
                return existing
        raise ValueError(
            f"Existing tokenizer artifacts in {output_dir} differ from current inputs; "
            f"pass --force or choose a new --tokenizer-root."
        )

    seed_everything(seed)
    mapping = load_mapping(data_dir, dataset)
    dev = torch.device(device)
    codes, stats = build_item_codes(embedding, checkpoint, len(mapping), dev)
    np.save(output_dir / "item_codes.npy", codes, allow_pickle=False)

    embeddings = np.load(embedding, mmap_mode="r")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rqvae = rqvae_from_checkpoint(saved, int(embeddings.shape[1])).to(dev).eval()
    rqvae.requires_grad_(False)
    books = rqvae.rq.get_codebook().detach().float()
    numeric = torch.tensor(codes[1:, :3] - 1 - np.arange(3) * 256, device=dev)
    traces = []
    for start in range(0, len(embeddings), 1024):
        z = rqvae.encoder(
            torch.tensor(embeddings[start : start + 1024], device=dev, dtype=torch.float32)
        )
        traces.append(replay_residuals(z, numeric[start : start + 1024], books).cpu())
    trace = torch.cat(traces, dim=0)
    if not bool(torch.isfinite(trace).all()):
        raise FloatingPointError("Non-finite residual teacher")

    reconstruction_error = max(
        float(
            (trace[:, lvl] - books[lvl].cpu()[numeric[:, lvl].cpu()] - trace[:, lvl + 1])
            .abs()
            .max()
        )
        for lvl in range(3)
    )

    diagnostics = []
    for level in range(3):
        distances = sqdist_fp32(trace[:, level].to(dev), books[level])
        nearest = distances.argmin(dim=-1)
        entropy = {}
        for tau in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            logq = (-distances / tau).log_softmax(dim=-1)
            entropy[str(tau)] = float(-(logq.exp() * logq).sum(dim=-1).mean())
        diagnostics.append(
            {
                "level": level,
                "sid_nearest_agreement": float((nearest == numeric[:, level]).float().mean()),
                "mean_residual_norm": float(trace[:, level].norm(dim=-1).mean()),
                "codebook_norm_mean": float(books[level].norm(dim=-1).mean()),
                "mean_teacher_entropy_by_temperature": entropy,
            }
        )

    # Row zero remains padding and is never a training target.
    trace = torch.cat([torch.zeros_like(trace[:1]), trace], dim=0)
    atomic_torch_save(
        output_dir / "teacher.pt",
        {"residuals": trace, "codebooks": books.cpu(), "provenance": provenance},
    )
    manifest = {
        "provenance": provenance,
        "source_checkpoint": str(checkpoint),
        "source_embedding": str(embedding),
        "tokenizer_training": tokenizer_source,
        "rq_levels": 3,
        "sid_length": 4,
        "collision_suffix_supervised": False,
        "residual_shape": list(trace.shape),
        "replay_max_error": reconstruction_error,
        "item_codes": stats,
        "teacher_diagnostics": diagnostics,
        "artifacts": {
            name: sha256_file(output_dir / name) for name in ("teacher.pt", "item_codes.npy")
        },
        "completed_at": time.time(),
    }
    atomic_json(manifest_path, manifest)
    print("TOKENIZER_READY=" + json.dumps(manifest), flush=True)
    return manifest


def _load_rq_config(dataset: str, config_path: Path | None) -> tuple[str, dict[str, Any]]:
    path = (
        config_path
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "rec" / f"{dataset}.json"
    )
    cfg = json.loads(path.read_text(encoding="utf-8"))
    emb_file = str(cfg.get("embedding_file", EMBEDDING_FILES[dataset]))
    rq_cfg = dict(cfg["rq"])
    return emb_file, rq_cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=sorted(EMBEDDING_FILES), required=True)
    p.add_argument("--config", type=Path, default=None, help="Optional recommendation JSON config")
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/rec"),
        help="Root directory containing <dataset>/{*.jsonl, *.emb_map.json, *.emb-llama.npy}",
    )
    p.add_argument(
        "--tokenizer-root",
        type=Path,
        default=Path("data/rec_tokenizers"),
        help="Output root for exported <dataset>/{item_codes.npy, teacher.pt, manifest.json}",
    )
    p.add_argument(
        "--rqvae-root",
        type=Path,
        default=Path("outputs/rec/rqvae"),
        help="Directory to save trained or downloaded RQ-VAE checkpoints (<rqvae-root>/<dataset>/)",
    )
    p.add_argument(
        "--rq-checkpoint",
        type=Path,
        default=None,
        help="Use an existing best_collision_model.pth instead of training RQ-VAE from scratch.",
    )
    p.add_argument(
        "--use-released-rqvae",
        action="store_true",
        help="Download the released RQ-VAE checkpoint from Hugging Face instead of training from scratch.",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rq-seed", type=int, default=2024, help="Random seed for RQ-VAE training")
    p.add_argument("--seed", type=int, default=2020, help="Random seed for SID export / Sinkhorn")
    p.add_argument("--epochs", type=int, default=None, help="Override RQ-VAE training epochs")
    p.add_argument("--batch-size", type=int, default=None, help="Override RQ-VAE batch size")
    p.add_argument("--eval-step", type=int, default=None, help="Override RQ-VAE eval interval")
    p.add_argument("--num-workers", type=int, default=None, help="Override RQ-VAE DataLoader workers")
    p.add_argument("--force", action="store_true", help="Overwrite existing tokenizer export")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.rq_checkpoint is not None and args.use_released_rqvae:
        raise ValueError("Specify at most one of --rq-checkpoint or --use-released-rqvae")

    emb_file, rq_cfg = _load_rq_config(args.dataset, args.config)
    if args.epochs is not None:
        rq_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        rq_cfg["batch_size"] = args.batch_size
    if args.eval_step is not None:
        rq_cfg["eval_step"] = args.eval_step
    if args.num_workers is not None:
        rq_cfg["num_workers"] = args.num_workers

    data_dir = args.data_root / args.dataset
    embedding_path = data_dir / emb_file
    if not embedding_path.is_file():
        raise FileNotFoundError(
            f"Missing item embeddings: {embedding_path}. Run scripts/04_rec_prepare_data.sh first."
        )

    device = torch.device(args.device)
    if args.rq_checkpoint is not None:
        ckpt_path = args.rq_checkpoint
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"RQ-VAE checkpoint not found: {ckpt_path}")
        tokenizer_source = "supplied_rqvae_checkpoint"
    elif args.use_released_rqvae:
        ckpt_path = download_released_rqvae(args.dataset, args.rqvae_root / args.dataset)
        tokenizer_source = "released_rqvae_checkpoint"
    else:
        ckpt_path = train_rqvae(
            embedding_path=embedding_path,
            ckpt_dir=args.rqvae_root / args.dataset,
            rq_cfg=rq_cfg,
            device=device,
            seed=args.rq_seed,
        )
        tokenizer_source = "trained_rqvae_from_embeddings"

    export_tokenizer(
        dataset=args.dataset,
        data_dir=data_dir,
        checkpoint=ckpt_path,
        output_dir=args.tokenizer_root / args.dataset,
        embedding_file=emb_file,
        tokenizer_source=tokenizer_source,
        seed=args.seed,
        device=device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
