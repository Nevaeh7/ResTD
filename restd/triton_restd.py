"""Shared ResTD components with Triton-fused squared-distance KL.

Implements the core ResTD components:
- Teacher and student residual-distance distributions over frozen codebooks.
- Multi-horizon normalized weighted KL objective.
- Closed-form collision-aware teacher correction.
- Catalog-only entropy temperature calibration over frozen codebooks and residuals.
- Triton-fused squared-distance -> log_softmax -> forward KL kernel (FP32),
  with automatic PyTorch fallback when Triton or CUDA is unavailable.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def sqdist_fp32(
    x: torch.Tensor, codebook: torch.Tensor, cb_norm2: torch.Tensor | None = None
) -> torch.Tensor:
    xf = x.float()
    cf = codebook.float()
    x_norm2 = xf.square().sum(dim=-1, keepdim=True)
    if cb_norm2 is None:
        cb_norm2 = cf.square().sum(dim=-1)
    return (x_norm2 + cb_norm2.unsqueeze(0) - 2.0 * (xf @ cf.T)).clamp_min(0.0)


@torch.no_grad()
def calibrate_catalog_temperatures(
    residuals: torch.Tensor,
    codebooks: Sequence[torch.Tensor],
    target_entropy: float,
    *,
    max_samples: int = 8192,
    min_temp: float = 1e-4,
    max_temp: float = 200.0,
    bisection_steps: int = 40,
    skip_zero_row: bool = False,
) -> list[float]:
    """Calibrate one Euclidean temperature per RQ level using ONLY frozen catalog residuals/codebooks."""
    start = 1 if skip_zero_row else 0
    n_total = residuals.shape[0] - start
    n_sample = min(n_total, max_samples)
    if n_sample == n_total:
        idx = torch.arange(start, residuals.shape[0], device=residuals.device)
    else:
        idx = (
            torch.linspace(
                start, residuals.shape[0] - 1, n_sample, device=residuals.device
            )
            .round()
            .long()
        )

    temps: list[float] = []
    for level, cb in enumerate(codebooks):
        max_ent = math.log(int(cb.shape[0]))
        if not (0.0 < target_entropy < max_ent):
            raise ValueError(
                f"target_entropy={target_entropy} must be in (0, {max_ent:.4f})"
            )
        r = residuals.index_select(0, idx)[:, level].float()
        d2 = sqdist_fp32(r, cb.float())
        lo, hi = float(min_temp), float(max_temp)
        for _ in range(bisection_steps):
            mid = math.sqrt(lo * hi)
            q = F.softmax(-d2 / mid, dim=-1)
            ent = float(-(q * q.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            if ent < target_entropy:
                lo = mid
            else:
                hi = mid
        temps.append(math.sqrt(lo * hi))
    return temps


@torch.no_grad()
def apply_paper_collision_correction(
    raw_q: torch.Tensor,
    targets: torch.Tensor,
    *,
    epsilon_floor: float = 0.1,
    target_margin: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimal adaptive collision correction for frozen semantic ID targets.

    epsilon_{t,s} = max(epsilon_floor, clip((q_max - q_y + delta) / (1 - q_y + q_max), 0, 1))
    where q_max is the largest probability among competing codes (j != y).
    """
    q = raw_q.float()
    targets = targets.to(device=q.device, dtype=torch.long)
    q_y = q.gather(1, targets.unsqueeze(1)).squeeze(1)
    comp = q.clone()
    comp.scatter_(1, targets.unsqueeze(1), -1.0)
    q_max = comp.max(dim=-1).values
    denom = (1.0 - q_y + q_max).clamp_min(1e-12)
    req = ((q_max - q_y + float(target_margin)) / denom).clamp(0.0, 1.0)
    eps = torch.maximum(torch.full_like(req, float(epsilon_floor)), req)
    one_hot = F.one_hot(targets, num_classes=q.shape[-1]).float()
    corrected = (1.0 - eps.unsqueeze(1)) * q + eps.unsqueeze(1) * one_hot
    return corrected, eps


if HAS_TRITON:

    @triton.jit
    def _sqdist_kl_fwd_kernel(
        dot_ptr,
        u_norm2_ptr,
        c_norm2_ptr,
        q_ptr,
        out_kl_ptr,
        grad_dot_ptr,
        grad_unorm_ptr,
        stride_n,
        inv_tau,
        N,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K

        u_n2 = tl.load(u_norm2_ptr + row).to(tl.float32)
        c_n2 = tl.load(c_norm2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dot = tl.load(dot_ptr + row * stride_n + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        q = tl.load(q_ptr + row * stride_n + offs, mask=mask, other=0.0).to(tl.float32)

        raw_d2 = u_n2 + c_n2 - 2.0 * dot
        pos_mask = raw_d2 > 0.0
        d2 = tl.where(pos_mask, raw_d2, 0.0)
        logits = tl.where(mask, -d2 * inv_tau, -1.0e30)

        max_logit = tl.max(logits, axis=0)
        shifted = logits - max_logit
        exp_s = tl.where(mask, tl.exp(shifted), 0.0)
        sum_exp = tl.sum(exp_s, axis=0)
        lse = max_logit + tl.log(sum_exp)
        log_p = logits - lse
        p = exp_s / sum_exp

        # KL(q || p) = sum q * (log(q) - log_p)
        log_q = tl.where(q > 0.0, tl.log(tl.maximum(q, 1.0e-30)), 0.0)
        kl_terms = tl.where(mask & (q > 0.0), q * (log_q - log_p), 0.0)
        kl = tl.sum(kl_terms, axis=0)
        tl.store(out_kl_ptr + row, kl)

        # d(KL)/d(logits) = p - q
        # logits = -d2 * inv_tau; d(d2)/d(dot) = -2 * pos_mask; d(d2)/d(u_n2) = +1 * pos_mask
        diff = tl.where(mask & pos_mask, p - q, 0.0)
        g_dot = diff * (2.0 * inv_tau)
        g_unorm = tl.sum(diff * (-inv_tau), axis=0)
        tl.store(grad_dot_ptr + row * stride_n + offs, g_dot, mask=mask)
        tl.store(grad_unorm_ptr + row, g_unorm)


class _TritonSqDistKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        codebook: torch.Tensor,
        cb_norm2: torch.Tensor,
        q: torch.Tensor,
        tau: float,
    ):
        uf = u.float().contiguous()
        cf = codebook.float()
        c_n2 = cb_norm2.float().contiguous()
        qf = q.float().contiguous()
        N, K = qf.shape
        dot = torch.mm(uf, cf.T).contiguous()
        u_n2 = uf.square().sum(dim=-1).contiguous()

        out_kl = torch.empty((N,), device=uf.device, dtype=torch.float32)
        grad_dot = torch.empty((N, K), device=uf.device, dtype=torch.float32)
        grad_unorm = torch.empty((N,), device=uf.device, dtype=torch.float32)

        BLOCK_K = triton.next_power_of_2(K)
        _sqdist_kl_fwd_kernel[(N,)](
            dot,
            u_n2,
            c_n2,
            qf,
            out_kl,
            grad_dot,
            grad_unorm,
            dot.stride(0),
            1.0 / float(tau),
            N,
            K=K,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        ctx.save_for_backward(uf, cf, grad_dot, grad_unorm)
        ctx.in_dtype = u.dtype
        return out_kl

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        uf, cf, grad_dot, grad_unorm = ctx.saved_tensors
        go = grad_out.float().unsqueeze(1)  # [N, 1]
        grad_u = torch.mm(go * grad_dot, cf) + (2.0 * go * grad_unorm.unsqueeze(1)) * uf
        return grad_u.to(ctx.in_dtype), None, None, None, None


def sqdist_kl_per_sample(
    u: torch.Tensor,
    codebook: torch.Tensor,
    cb_norm2: torch.Tensor,
    teacher_q: torch.Tensor,
    tau_student: float,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute exact FP32 KL(teacher_q || softmax(-||u - C||^2 / tau_student)) per sample."""
    if use_triton and HAS_TRITON and u.is_cuda and codebook.shape[0] <= 1024:
        return _TritonSqDistKL.apply(
            u, codebook, cb_norm2, teacher_q, float(tau_student)
        )
    d2 = sqdist_fp32(u, codebook, cb_norm2)
    log_p = F.log_softmax(-d2 / float(tau_student), dim=-1)
    return F.kl_div(log_p, teacher_q.detach().float(), reduction="none").sum(dim=-1)
