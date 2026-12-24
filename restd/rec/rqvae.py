"""3-level RQ-VAE tokenizer for Generative Recommendation (TIGER / DIGER)."""
from __future__ import annotations

import heapq
import logging
import os
from argparse import Namespace
from pathlib import Path
from time import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn.init import xavier_normal_
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)


def activation_layer(activation_name: str | type[nn.Module] | None = "relu") -> nn.Module | None:
    if activation_name is None:
        return None
    if isinstance(activation_name, str):
        name = activation_name.lower()
        if name == "sigmoid":
            return nn.Sigmoid()
        if name == "tanh":
            return nn.Tanh()
        if name == "relu":
            return nn.ReLU()
        if name == "leakyrelu":
            return nn.LeakyReLU()
        if name == "none":
            return None
        raise NotImplementedError(f"activation function {activation_name} is not implemented")
    if isinstance(activation_name, type) and issubclass(activation_name, nn.Module):
        return activation_name()
    raise NotImplementedError(f"activation function {activation_name} is not implemented")


class MLPLayers(nn.Module):
    def __init__(
        self,
        layers: list[int],
        dropout: float = 0.0,
        activation: str = "relu",
        bn: bool = False,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.dropout = dropout
        self.activation = activation
        self.use_bn = bn

        mlp_modules: list[nn.Module] = []
        for idx, (input_size, output_size) in enumerate(zip(self.layers[:-1], self.layers[1:])):
            mlp_modules.append(nn.Dropout(p=self.dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))
            if self.use_bn and idx != (len(self.layers) - 2):
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))
            activation_func = activation_layer(self.activation)
            if activation_func is not None and idx != (len(self.layers) - 2):
                mlp_modules.append(activation_func)

        self.mlp_layers = nn.Sequential(*mlp_modules)
        self.apply(self.init_weights)

    def init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature: torch.Tensor) -> torch.Tensor:
        return self.mlp_layers(input_feature)


@torch.no_grad()
def kmeans(samples: torch.Tensor, num_clusters: int, num_iters: int = 10) -> torch.Tensor:
    """Initialize codebook centroids with k-means (sklearn -> faiss -> PyTorch fallback)."""
    device = samples.device
    dtype = samples.dtype
    n_samples = samples.shape[0]
    k = min(num_clusters, n_samples)

    try:
        from sklearn.cluster import KMeans

        x = samples.detach().cpu().numpy()
        centers_np = KMeans(n_clusters=k, max_iter=num_iters).fit(x).cluster_centers_
        centers = torch.from_numpy(centers_np).to(device=device, dtype=dtype)
    except ImportError:
        try:
            import faiss

            x = np.ascontiguousarray(samples.detach().cpu().numpy(), dtype=np.float32)
            km = faiss.Kmeans(d=x.shape[1], k=k, niter=num_iters, verbose=False, seed=42)
            km.train(x)
            centers = torch.from_numpy(km.centroids).to(device=device, dtype=dtype)
        except ImportError:
            x = samples.detach().float()
            perm = torch.randperm(n_samples, device=device)[:k]
            centers_f = x[perm].clone()
            for _ in range(max(1, num_iters)):
                d = torch.cdist(x, centers_f)
                assign = d.argmin(dim=-1)
                new_centers = centers_f.clone()
                for c in range(k):
                    mask = assign == c
                    if mask.any():
                        new_centers[c] = x[mask].mean(dim=0)
                if torch.allclose(new_centers, centers_f, atol=1e-5):
                    centers_f = new_centers
                    break
                centers_f = new_centers
            centers = centers_f.to(dtype=dtype)

    if k < num_clusters:
        pad = centers[torch.arange(num_clusters - k, device=device) % k]
        centers = torch.cat([centers, pad], dim=0)
    return centers


@torch.no_grad()
def sinkhorn_algorithm(
    distances: torch.Tensor, epsilon: float, sinkhorn_iterations: int
) -> torch.Tensor:
    """Exact TIGER balanced-assignment Sinkhorn algorithm (float64)."""
    Q = torch.exp(-distances / epsilon)
    B = Q.shape[0]
    K = Q.shape[1]

    sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    Q /= sum_Q
    for _ in range(sinkhorn_iterations):
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= B
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= K

    Q *= B
    return Q


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        sk_epsilon: float = 0.003,
        sk_iters: int = 100,
    ) -> None:
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        if not kmeans_init:
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
        else:
            self.initted = False
            self.embedding.weight.data.zero_()

    def get_codebook(self) -> torch.Tensor:
        return self.embedding.weight

    def get_codebook_entry(
        self, indices: torch.Tensor, shape: tuple[int, ...] | None = None
    ) -> torch.Tensor:
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)
        return z_q

    def init_emb(self, data: torch.Tensor) -> None:
        centers = kmeans(data, self.n_e, self.kmeans_iters)
        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(distances: torch.Tensor) -> torch.Tensor:
        max_distance = distances.max()
        min_distance = distances.min()
        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0
        return (distances - middle) / amplitude

    def forward(
        self, x: torch.Tensor, use_sk: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = x.view(-1, self.e_dim)

        if not self.initted and self.training:
            self.init_emb(latent)

        d = (
            torch.sum(latent**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1, keepdim=True).t()
            - 2 * torch.matmul(latent, self.embedding.weight.t())
        )
        if not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(d, dim=-1)
        else:
            d_centered = self.center_distance_for_constraint(d).double()
            Q = sinkhorn_algorithm(d_centered, self.sk_epsilon, self.sk_iters)
            if torch.isnan(Q).any() or torch.isinf(Q).any():
                indices = torch.argmin(d, dim=-1)
            else:
                indices = torch.argmax(Q, dim=-1)

        x_q = self.embedding(indices).view(x.shape)

        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = codebook_loss + self.beta * commitment_loss

        x_q = x + (x_q - x).detach()
        indices = indices.view(x.shape[:-1])
        return x_q, loss, indices


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e_list: list[int],
        e_dim: int,
        sk_epsilons: list[float],
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 100,
        sk_iters: int = 100,
    ) -> None:
        super().__init__()
        self.n_e_list = n_e_list
        self.e_dim = e_dim
        self.num_quantizers = len(n_e_list)
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters
        self.vq_layers = nn.ModuleList(
            [
                VectorQuantizer(
                    n_e,
                    e_dim,
                    beta=self.beta,
                    kmeans_init=self.kmeans_init,
                    kmeans_iters=self.kmeans_iters,
                    sk_epsilon=sk_epsilon,
                    sk_iters=sk_iters,
                )
                for n_e, sk_epsilon in zip(n_e_list, sk_epsilons)
            ]
        )

    def get_codebook(self) -> torch.Tensor:
        return torch.stack([quantizer.get_codebook() for quantizer in self.vq_layers])

    def forward(
        self, x: torch.Tensor, use_sk: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_losses = []
        all_indices = []
        x_q = torch.zeros_like(x)
        residual = x
        for quantizer in self.vq_layers:
            x_res, loss, indices = quantizer(residual, use_sk=use_sk)
            residual = residual - x_res
            x_q = x_q + x_res
            all_losses.append(loss)
            all_indices.append(indices)
        mean_losses = torch.stack(all_losses).mean()
        all_indices_t = torch.stack(all_indices, dim=-1)
        return x_q, mean_losses, all_indices_t


class RecRQVAE(nn.Module):
    """3-level RQ-VAE matching the TIGER / DIGER checkpoint schema."""

    def __init__(
        self,
        in_dim: int = 4096,
        num_emb_list: list[int] | None = None,
        e_dim: int = 256,
        layers: list[int] | None = None,
        dropout_prob: float = 0.0,
        bn: bool = False,
        loss_type: str = "mse",
        quant_loss_weight: float = 1.0,
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 100,
        sk_epsilons: list[float] | None = None,
        sk_iters: int = 50,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_emb_list = list(num_emb_list or [256, 256, 256])
        self.e_dim = e_dim
        self.layers = list(layers or [2048, 1024, 512])
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight = quant_loss_weight
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = list(sk_epsilons or [0.003, 0.003, 0.003])
        self.sk_iters = sk_iters

        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(
            layers=self.encode_layer_dims, dropout=self.dropout_prob, bn=self.bn
        )
        self.rq = ResidualVectorQuantizer(
            self.num_emb_list,
            self.e_dim,
            beta=self.beta,
            kmeans_init=self.kmeans_init,
            kmeans_iters=self.kmeans_iters,
            sk_epsilons=self.sk_epsilons,
            sk_iters=self.sk_iters,
        )
        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(
            layers=self.decode_layer_dims, dropout=self.dropout_prob, bn=self.bn
        )

    def forward(
        self, x: torch.Tensor, use_sk: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_e = self.encoder(x)
        x_q, rq_loss, indices = self.rq(x_e, use_sk=use_sk)
        out = self.decoder(x_q)
        return out, rq_loss, indices

    @torch.no_grad()
    def get_indices(self, xs: torch.Tensor, use_sk: bool = False) -> torch.Tensor:
        x_e = self.encoder(xs)
        _, _, indices = self.rq(x_e, use_sk=use_sk)
        return indices

    def compute_loss(
        self, out: torch.Tensor, quant_loss: torch.Tensor, xs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss_type == "mse":
            loss_recon = F.mse_loss(out, xs, reduction="mean")
        elif self.loss_type == "l1":
            loss_recon = F.l1_loss(out, xs, reduction="mean")
        else:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")
        loss_total = loss_recon + self.quant_loss_weight * quant_loss
        return loss_total, loss_recon


def _cfg_get(args_obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(args_obj, dict):
        return args_obj.get(key, default)
    return getattr(args_obj, key, default)


def rqvae_from_checkpoint(checkpoint: dict[str, Any], input_dim: int) -> RecRQVAE:
    """Reconstruct a RecRQVAE from a saved best_collision_model.pth checkpoint."""
    args_obj = checkpoint["args"]
    model = RecRQVAE(
        in_dim=input_dim,
        num_emb_list=list(_cfg_get(args_obj, "num_emb_list")),
        e_dim=int(_cfg_get(args_obj, "e_dim")),
        layers=list(_cfg_get(args_obj, "layers")),
        dropout_prob=float(_cfg_get(args_obj, "dropout_prob", 0.0)),
        bn=bool(_cfg_get(args_obj, "bn", False)),
        loss_type=str(_cfg_get(args_obj, "loss_type", "mse")),
        quant_loss_weight=float(_cfg_get(args_obj, "quant_loss_weight", 1.0)),
        beta=float(_cfg_get(args_obj, "beta", 0.25)),
        kmeans_init=False,
        kmeans_iters=int(_cfg_get(args_obj, "kmeans_iters", 100)),
        sk_epsilons=list(_cfg_get(args_obj, "sk_epsilons")),
        sk_iters=int(_cfg_get(args_obj, "sk_iters", 50)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


class RecEmbDataset(Dataset):
    def __init__(self, data_path: Path | str) -> None:
        self.data_path = str(data_path)
        self.embeddings = np.asarray(np.load(self.data_path), dtype=np.float32)
        self.dim = int(self.embeddings.shape[-1])

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.embeddings[index])

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])


class RecRQVAETrainer:
    """Trainer matching the DIGER / TIGER RQ-VAE recipe and checkpoint schema."""

    def __init__(
        self,
        args: Namespace,
        model: RecRQVAE,
        steps_per_epoch: int,
        ckpt_dir: Path,
        device: torch.device,
    ) -> None:
        self.args = args
        self.model = model.to(device)
        self.device = device
        self.logger = logging.getLogger("restd.rec.rqvae")

        self.epochs = int(args.epochs)
        self.eval_step = max(1, min(int(args.eval_step), self.epochs))
        self.save_limit = int(args.save_limit)
        self.warmup_steps = int(args.warmup_epochs) * steps_per_epoch
        self.max_steps = self.epochs * steps_per_epoch

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_loss = float("inf")
        self.best_collision_rate = float("inf")
        self.best_loss_ckpt = self.ckpt_dir / "best_loss_model.pth"
        self.best_collision_ckpt = self.ckpt_dir / "best_collision_model.pth"
        self.best_save_heap: list[tuple[float, Path]] = []
        self.newest_save_queue: list[tuple[float, Path]] = []

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _build_optimizer(self) -> optim.Optimizer:
        learner = str(self.args.learner).lower()
        lr = float(self.args.lr)
        wd = float(self.args.weight_decay)
        params = self.model.parameters()
        if learner == "adamw":
            return optim.AdamW(params, lr=lr, weight_decay=wd)
        if learner == "adam":
            return optim.Adam(params, lr=lr, weight_decay=wd)
        if learner == "sgd":
            return optim.SGD(params, lr=lr, weight_decay=wd)
        if learner == "rmsprop":
            return optim.RMSprop(params, lr=lr, weight_decay=wd)
        if learner == "adagrad":
            return optim.Adagrad(params, lr=lr, weight_decay=wd)
        return optim.AdamW(params, lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        if str(self.args.lr_scheduler_type).lower() == "linear":
            return get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=self.max_steps,
            )
        return get_constant_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=self.warmup_steps,
        )

    def _train_epoch(self, train_loader, epoch_idx: int) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        total_recon = 0.0
        for batch in train_loader:
            batch = batch.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            out, rq_loss, _ = self.model(batch, use_sk=True)
            loss, loss_recon = self.model.compute_loss(out, rq_loss, xs=batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite RQ-VAE loss at epoch {epoch_idx}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            total_loss += float(loss.detach())
            total_recon += float(loss_recon.detach())
        return total_loss, total_recon

    @torch.no_grad()
    def _valid_epoch(self, valid_loader) -> float:
        self.model.eval()
        indices_set: set[tuple[int, ...]] = set()
        num_sample = 0
        for batch in valid_loader:
            num_sample += int(batch.shape[0])
            batch = batch.to(self.device, non_blocking=True)
            indices = self.model.get_indices(batch, use_sk=False)
            arr = indices.view(-1, indices.shape[-1]).cpu().numpy()
            for row in arr:
                indices_set.add(tuple(int(x) for x in row))
        return (num_sample - len(indices_set)) / max(num_sample, 1)

    def _save_checkpoint(
        self, epoch: int, collision_rate: float = 1.0, ckpt_path: Path | None = None
    ) -> Path:
        target = ckpt_path or (
            self.ckpt_dir / f"epoch_{epoch}_collision_{collision_rate:.4f}_model.pth"
        )
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        state = {
            "args": self.args,
            "epoch": epoch,
            "best_loss": self.best_loss,
            "best_collision_rate": self.best_collision_rate,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, tmp, pickle_protocol=4)
        os.replace(tmp, target)
        return target

    def fit(self, train_loader, eval_loader=None) -> tuple[float, float, Path]:
        eval_loader = eval_loader or train_loader
        t_start = time()
        log_every = max(1, min(self.eval_step, 50))
        pbar = tqdm(range(self.epochs), desc="RQ-VAE", ncols=100, disable=not os.isatty(1))
        for epoch_idx in pbar:
            train_loss, train_recon = self._train_epoch(train_loader, epoch_idx)
            if (epoch_idx + 1) % self.eval_step == 0 or (epoch_idx + 1) == self.epochs:
                collision_rate = self._valid_epoch(eval_loader)
                if train_loss < self.best_loss:
                    self.best_loss = train_loss
                    self._save_checkpoint(
                        epoch=epoch_idx,
                        collision_rate=collision_rate,
                        ckpt_path=self.best_loss_ckpt,
                    )
                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    self._save_checkpoint(
                        epoch=epoch_idx,
                        collision_rate=collision_rate,
                        ckpt_path=self.best_collision_ckpt,
                    )
                ckpt_path = self._save_checkpoint(epoch_idx, collision_rate=collision_rate)
                now_save = (-collision_rate, ckpt_path)
                if self.save_limit > 0:
                    if len(self.newest_save_queue) < self.save_limit:
                        self.newest_save_queue.append(now_save)
                        heapq.heappush(self.best_save_heap, now_save)
                    else:
                        old_save = self.newest_save_queue.pop(0)
                        self.newest_save_queue.append(now_save)
                        if collision_rate < -self.best_save_heap[0][0]:
                            bad_save = heapq.heappop(self.best_save_heap)
                            heapq.heappush(self.best_save_heap, now_save)
                            if bad_save not in self.newest_save_queue and bad_save[1].exists():
                                bad_save[1].unlink()
                        if old_save not in self.best_save_heap and old_save[1].exists():
                            old_save[1].unlink()
                elif ckpt_path.exists():
                    ckpt_path.unlink()

                print(
                    f"[rqvae] epoch={epoch_idx + 1}/{self.epochs} "
                    f"loss={train_loss:.4f} recon={train_recon:.4f} "
                    f"collision={collision_rate:.6f} best_collision={self.best_collision_rate:.6f} "
                    f"elapsed={time() - t_start:.1f}s",
                    flush=True,
                )
            elif (epoch_idx + 1) % log_every == 0:
                print(
                    f"[rqvae] epoch={epoch_idx + 1}/{self.epochs} "
                    f"loss={train_loss:.4f} recon={train_recon:.4f}",
                    flush=True,
                )

        if not self.best_collision_ckpt.is_file():
            self._save_checkpoint(
                epoch=self.epochs - 1,
                collision_rate=self.best_collision_rate,
                ckpt_path=self.best_collision_ckpt,
            )
        return self.best_loss, self.best_collision_rate, self.best_collision_ckpt
