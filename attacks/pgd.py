"""L-infinity projected ascent with explicit per-example candidate selection."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class AttackResult:
    adversarial: Tensor
    losses: Tensor


def _autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def _validate_losses(values: Tensor, batch_size: int) -> Tensor:
    if values.shape != (batch_size,):
        raise ValueError("Attack objective must return one loss per example, shape [B].")
    if not torch.isfinite(values).all():
        raise ValueError("Attack objective returned nonfinite losses.")
    return values


def _losses(objective: Callable[[Tensor], Tensor], pixels: Tensor) -> Tensor:
    return _validate_losses(objective(pixels), pixels.shape[0])


def pgd_linf(objective: Callable[[Tensor], Tensor], clean: Tensor, *, epsilon: float,
             step_size: float, steps: int, restarts: int = 1, seed: int = 0,
             random_start: bool = True) -> AttackResult:
    """Maximize a deterministic per-example objective in raw [0, 1] pixels.

    Epsilon/step size are fractions, e.g. 4/255 and 1/255. Keep the best
    candidate per example over clean input, all starts, and all iterates,
    using only the attack objective. Independent scoring masks belong to
    subsequent evaluation, never candidate selection. Input differentiation
    does not populate or clear model parameter gradients. Model mode is
    controlled by the caller; attacks never change it.
    """
    if clean.ndim < 2 or clean.shape[0] == 0 or clean.dtype != torch.float32:
        raise ValueError("Expected a nonempty batch of float32 raw pixels.")
    if not torch.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1:
        raise ValueError("Clean pixels must be finite and inside [0, 1].")
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be finite and in [0, 1].")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("Step size must be finite and positive.")
    if type(steps) is not int or steps < 1 or type(restarts) is not int or restarts < 1:
        raise ValueError("Steps and restarts must be positive integers.")
    if restarts > 1 and not random_start:
        raise ValueError("Multiple restarts require random_start=True.")
    center = clean.detach()
    lower = (center - epsilon).clamp(0, 1)
    upper = (center + epsilon).clamp(0, 1)
    best = center.clone()
    with torch.no_grad():
        best_loss = _losses(objective, best).detach().clone()
    if epsilon == 0:
        return AttackResult(best, best_loss)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (len(center),) + (1,) * (center.ndim - 1)
    has_loss_and_grad = callable(getattr(objective, "loss_and_grad", None))

    def consider(candidate: Tensor, values: Tensor) -> None:
        nonlocal best, best_loss
        improved = values.detach() > best_loss
        best = torch.where(improved.view(shape), candidate.detach(), best)
        best_loss = torch.where(improved, values.detach(), best_loss)

    for _ in range(restarts):
        if random_start:
            noise = torch.rand(center.shape, generator=generator, dtype=torch.float32).to(center.device)
            current = (center + (2 * noise - 1) * epsilon).clamp(lower, upper)
        else:
            current = center.clone()
        for _ in range(steps):
            current = current.detach().requires_grad_(True)
            if has_loss_and_grad:
                losses, gradient = objective.loss_and_grad(current)
                losses = _validate_losses(losses, len(center))
                consider(current, losses)
            else:
                with torch.enable_grad():
                    losses = _losses(objective, current)
                    consider(current, losses)
                    gradient, = torch.autograd.grad(losses.sum(), current)
            if not torch.isfinite(gradient).all():
                raise ValueError("Attack input gradient is not finite.")
            current = (current.detach() + step_size * gradient.sign()).clamp(lower, upper)
        with torch.no_grad():
            consider(current, _losses(objective, current))
    return AttackResult(best.detach(), best_loss.detach())


def fgsm(objective: Callable[[Tensor], Tensor], clean: Tensor, *, epsilon: float) -> AttackResult:
    """One sign-gradient step from clean input, retaining clean if it scores higher."""
    return pgd_linf(objective, clean, epsilon=epsilon, step_size=max(epsilon, 1e-12),
                    steps=1, random_start=False)


class _NativeEOTObjective:
    """EOT objective supporting sequential per-draw differentiation to bound VRAM."""

    def __init__(self, model, clean_targets: Tensor, banks: tuple[tuple, ...],
                 autocast_dtype: torch.dtype | None = None):
        self.model = model
        self.clean_targets = clean_targets
        self.banks = banks
        self.autocast_dtype = autocast_dtype

    def __call__(self, pixels: Tensor) -> Tensor:
        with _autocast_context(pixels.device, self.autocast_dtype):
            losses = [self.model.loss_per_example(pixels, self.clean_targets, masks).float()
                      for masks in self.banks]
        return torch.stack(losses).mean(dim=0)

    def loss_and_grad(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        draws = len(self.banks)
        total_loss = None
        total_grad = None
        for masks in self.banks:
            with torch.enable_grad(), _autocast_context(pixels.device, self.autocast_dtype):
                draw_loss = self.model.loss_per_example(pixels, self.clean_targets, masks).float()
            _validate_losses(draw_loss, pixels.shape[0])
            draw_grad, = torch.autograd.grad(draw_loss.sum(), pixels)
            scaled_loss = draw_loss.detach() / draws
            scaled_grad = draw_grad.detach() / draws
            total_loss = scaled_loss if total_loss is None else total_loss + scaled_loss
            total_grad = scaled_grad if total_grad is None else total_grad + scaled_grad
        return total_loss, total_grad


def native_objective(model, clean_targets: Tensor, mask_bank: Sequence[Sequence], *,
                     autocast_dtype: torch.dtype | None = None):
    """Bind clean detached targets and a fixed mask bank for PGD/EOT.

    Each bank entry contains the upstream mask families for one draw. Targets
    are computed once from the clean clip outside the attack. The bank is
    reused for every step and can be independently resampled for the next
    batch or next checkpoint evaluation.
    """
    if clean_targets.requires_grad or not mask_bank or any(not masks for masks in mask_bank):
        raise ValueError("Use detached clean targets and a nonempty mask bank.")
    banks = tuple(tuple(masks) for masks in mask_bank)
    return _NativeEOTObjective(model, clean_targets, banks, autocast_dtype=autocast_dtype)


def embedding_distance_objective(model, clean_embeddings: Tensor, *, metric: str = "l2",
                               autocast_dtype: torch.dtype | None = None):
    """Maximize latent distance from detached clean mean-pooled context embeddings."""
    if clean_embeddings.requires_grad or clean_embeddings.ndim != 2 or clean_embeddings.shape[0] < 1:
        raise ValueError("Use detached 2D clean embeddings with shape [B, D].")
    if metric not in ("l2", "cosine"):
        raise ValueError("Unsupported embedding distance metric; choose 'l2' or 'cosine'.")
    reference = clean_embeddings.detach().float()

    def objective(pixels: Tensor) -> Tensor:
        with _autocast_context(pixels.device, autocast_dtype):
            tokens = model.encoder(model.normalize(pixels))
            embeddings = tokens.float().mean(dim=1)
        if tuple(embeddings.shape) != tuple(reference.shape):
            raise ValueError(f"Embedding shape mismatch: got {tuple(embeddings.shape)}, expected {tuple(reference.shape)}.")
        target = reference.to(device=embeddings.device)
        if metric == "l2":
            return (embeddings - target).square().mean(dim=1)
        return 1.0 - F.cosine_similarity(embeddings, target, dim=-1)

    return objective


def probe_attack_objective(model, probe: Mapping, labels: Tensor, *,
                           autocast_dtype: torch.dtype | None = None):
    """Maximize cross-entropy of a frozen ridge probe on clean context embeddings."""
    required = ("classes", "mean", "scale", "weights", "intercept")
    if any(key not in probe for key in required):
        raise ValueError("Probe is missing required linear-head tensors.")
    if labels.ndim != 1 or labels.shape[0] < 1 or labels.dtype != torch.long:
        raise ValueError("Expected 1D int64 class labels.")
    classes = probe["classes"].detach().cpu()
    class_to_index = {int(c): idx for idx, c in enumerate(classes.tolist())}
    try:
        targets = torch.tensor([class_to_index[int(y)] for y in labels.tolist()], dtype=torch.long)
    except KeyError as exc:
        raise ValueError(f"Label {exc.args[0]} is absent from probe classes.") from exc
    mean = probe["mean"].detach().float()
    scale = probe["scale"].detach().float()
    weights = probe["weights"].detach().float()
    intercept = probe["intercept"].detach().float()

    def objective(pixels: Tensor) -> Tensor:
        if pixels.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch between pixels and probe labels.")
        with _autocast_context(pixels.device, autocast_dtype):
            tokens = model.encoder(model.normalize(pixels))
            embeddings = tokens.float().mean(dim=1)
        device = embeddings.device
        standardized = (embeddings - mean.to(device)) / scale.to(device)
        logits = standardized @ weights.to(device) + intercept.to(device)
        return F.cross_entropy(logits, targets.to(device), reduction="none")

    return objective
