"""Production training, evaluation, and benchmarking engine for V-JEPA 2 robust overfitting."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import time
import uuid

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from attacks.pgd import (
    embedding_distance_objective,
    fgsm,
    native_objective,
    pgd_linf,
    probe_attack_objective,
)
from datasets.staged_files import sha256, verify_manifests
from models.diagnostics import state_digest
from models.evaluation import evaluation_seed
from models.features import FEATURE_RECIPE, fit_ridge_probe, raw_feature_diagnostics, score_ridge_probe
from models.runtime import synchronize
from models.training import TrainingMaskSampler, restore_rng, rng_state, runtime_contract, stable_seed
from models.vjepa2 import FixedTargetVJEPA, MaskPair, build_vitl, load_checkpoint, use_upstream


def resolve_autocast_dtype(precision: str, device: str) -> torch.dtype | None:
    """Map precision name to an autocast dtype (None means pure FP32)."""
    if precision == "float32":
        return None
    if precision == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported precision '{precision}'; choose 'bfloat16' or 'float32'.")


def _autocast_ctx(device: str, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.amp.autocast(device_type=device, dtype=dtype)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build_param_groups(
    model: FixedTargetVJEPA,
    *,
    encoder_lr: float,
    predictor_lr: float,
    weight_decay: float,
    exclude_1d_and_bias: bool = True,
) -> list[dict]:
    """Split encoder and predictor parameters into decay and no-decay groups.

    Matches upstream V-JEPA 2 (`app/vjepa/utils.py`): biases, 1D parameters
    (LayerNorm weights), and mask_tokens receive zero weight decay.
    """
    groups: list[dict] = []
    for role, module, lr in (
        ("encoder", model.encoder, encoder_lr),
        ("predictor", model.predictor, predictor_lr),
    ):
        decay_params = []
        no_decay_params = []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = exclude_1d_and_bias and (
                param.ndim < 2 or name.endswith(".bias") or "mask_tokens" in name
            )
            if is_no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        if decay_params:
            groups.append({
                "params": decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": weight_decay,
                "role": role,
                "decay": True,
            })
        if no_decay_params:
            groups.append({
                "params": no_decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": 0.0,
                "role": role,
                "decay": False,
            })
    return groups


def make_adamw(
    model: FixedTargetVJEPA,
    *,
    encoder_lr: float,
    predictor_lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    device: str,
    exclude_1d_and_bias: bool = True,
) -> torch.optim.AdamW:
    groups = build_param_groups(
        model,
        encoder_lr=encoder_lr,
        predictor_lr=predictor_lr,
        weight_decay=weight_decay,
        exclude_1d_and_bias=exclude_1d_and_bias,
    )
    kwargs: dict = {"betas": betas, "eps": eps}
    supported = inspect.signature(torch.optim.AdamW).parameters
    if device == "cuda" and "fused" in supported:
        kwargs["fused"] = True
    elif "foreach" in supported:
        kwargs["foreach"] = True
    return torch.optim.AdamW(groups, **kwargs)


class InMemoryClipDataset:
    """RAM-cached clip panel with one-time startup checksum verification."""

    def __init__(self, panel: str, rows: list[dict], clips: list[Tensor]):
        if not rows or len(rows) != len(clips):
            raise ValueError("Dataset rows and clips must be nonempty and aligned.")
        self.panel = panel
        self.rows = [dict(r) for r in rows]
        self.clips = [c.detach().cpu().contiguous() for c in clips]
        self.video_ids = [r["video_id"] for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def clip(self, index: int) -> Tensor:
        """Return [1, C, T, H, W] float32 clip."""
        return self.clips[index].unsqueeze(0)

    @classmethod
    def from_staged(
        cls,
        root: Path,
        manifests_dir: Path,
        prepared_dir: Path,
        panel: str,
        *,
        allow_confirmation: bool = False,
        allow_test: bool = False,
        max_clips: int | None = None,
        verify_sha256: bool = True,
    ) -> "InMemoryClipDataset":
        if panel == "confirmation_validation" and not allow_confirmation:
            raise ValueError("confirmation_validation requires explicit --allow-confirmation.")
        if panel == "test" and not allow_test:
            raise ValueError("test panel requires explicit --allow-test.")
        rows_map, metadata = verify_manifests(root, manifests_dir)
        if panel not in rows_map:
            raise ValueError(f"Unknown staged panel: {panel}")
        rows = rows_map[panel]
        cache_panel = "train" if panel == "train_monitor" else panel
        panel_dir = Path(prepared_dir).resolve() / cache_panel
        index_path = panel_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Prepared clips not found for panel '{cache_panel}' at {panel_dir}. "
                "Run scripts/prepare_staged_clips.py first."
            )
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index.get("source_manifest_sha256") != metadata["files_sha256"][f"{cache_panel}.csv"]:
            raise ValueError(f"Prepared index manifest mismatch for {cache_panel}.")
        by_id = {entry["video_id"]: entry for entry in index["clips"]}
        selected_rows = rows[:max_clips] if max_clips is not None else rows
        clips: list[Tensor] = []
        for row in selected_rows:
            entry = by_id[row["video_id"]]
            clip_path = (panel_dir / entry["file"]).resolve()
            if not clip_path.is_relative_to(panel_dir):
                raise ValueError(f"Escaped clip path: {clip_path}")
            payload = torch.load(clip_path, map_location="cpu", weights_only=True)
            tensor = payload["pixels"]
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid pixel tensor in {clip_path}")
            if verify_sha256:
                digest = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
                if digest != entry["pixel_sha256"]:
                    raise ValueError(f"Pixel SHA-256 mismatch for {row['video_id']}")
            clips.append(tensor)
        return cls(panel, selected_rows, clips)


def batch_mask_pairs(mask_lists: Sequence[Sequence[MaskPair]], device: str) -> list[MaskPair]:
    """Batch M single-clip mask lists into [M, tokens] MaskPairs on target device."""
    num_families = len(mask_lists[0])
    batched = []
    for family_idx in range(num_families):
        ctx = torch.cat([masks[family_idx].context for masks in mask_lists], dim=0).to(device)
        tgt = torch.cat([masks[family_idx].target for masks in mask_lists], dim=0).to(device)
        batched.append(MaskPair(ctx, tgt))
    return batched


@torch.no_grad()
def precompute_clean_targets(
    model: FixedTargetVJEPA,
    dataset: InMemoryClipDataset,
    device: str,
    *,
    autocast_dtype: torch.dtype | None = None,
    batch_size: int = 4,
) -> list[Tensor]:
    """Compute detached normalized clean target features once per clip (stored on CPU)."""
    model.target_encoder.eval()
    targets: list[Tensor] = []
    for start in range(0, len(dataset), max(1, batch_size)):
        end = min(len(dataset), start + max(1, batch_size))
        batch = torch.cat([dataset.clip(i) for i in range(start, end)], dim=0).to(device)
        with _autocast_ctx(device, autocast_dtype):
            feats = model.clean_targets(batch).float().cpu()
        for idx in range(feats.shape[0]):
            targets.append(feats[idx : idx + 1].contiguous())
    return targets


@dataclass(frozen=True)
class ExperimentSettings:
    epochs: int = 30
    effective_batch_size: int = 8
    micro_batch_size: int = 4
    warmup_epochs: int = 1
    decay_after_epochs: tuple[int, ...] = (15, 23)
    decay_factor: float = 0.1
    encoder_lr: float = 1e-5
    predictor_lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.04
    exclude_1d_and_bias_from_wd: bool = True
    precision: str = "bfloat16"
    attack_steps: int = 5
    attack_restarts: int = 1
    attack_masks: int = 1
    epsilon_255: float = 4.0
    step_size_255: float = 1.0


def _learning_rate_factor(step: int, updates_per_epoch: int, settings: ExperimentSettings) -> float:
    epoch = step // updates_per_epoch
    warmup_steps = settings.warmup_epochs * updates_per_epoch
    warmup = min(1.0, (step + 1) / warmup_steps) if warmup_steps > 0 else 1.0
    decay = settings.decay_factor ** sum(epoch >= e for e in settings.decay_after_epochs)
    return warmup * decay


def _epoch_order(seed: int, epoch: int, num_examples: int) -> list[int]:
    gen = torch.Generator().manual_seed(stable_seed(seed, "order", epoch))
    return torch.randperm(num_examples, generator=gen).tolist()


def train_epoch(
    model: FixedTargetVJEPA,
    optimizer: torch.optim.Optimizer,
    dataset: InMemoryClipDataset,
    clean_targets: Sequence[Tensor],
    masks_for: Callable[[int], list[MaskPair]],
    settings: ExperimentSettings,
    *,
    condition: str,
    seed: int,
    epoch: int,
    starting_step: int,
    device: str,
    autocast_dtype: torch.dtype | None,
) -> tuple[dict, int]:
    """Run one full epoch of clean or adversarial fine-tuning."""
    if condition not in ("clean-finetune", "adversarial-finetune"):
        raise ValueError(f"Unsupported condition: {condition}")
    model.train()
    order = _epoch_order(seed, epoch, len(dataset))
    updates_per_epoch = math.ceil(len(dataset) / settings.effective_batch_size)
    step = starting_step
    losses: list[float] = []
    started = time.perf_counter()

    for batch_idx in range(updates_per_epoch):
        start = batch_idx * settings.effective_batch_size
        batch_indices = order[start : start + settings.effective_batch_size]
        lr_scale = _learning_rate_factor(step, updates_per_epoch, settings)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale

        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        batch_count = len(batch_indices)

        for micro_start in range(0, batch_count, max(1, settings.micro_batch_size)):
            micro_indices = batch_indices[micro_start : micro_start + max(1, settings.micro_batch_size)]
            micro_count = len(micro_indices)
            clean_batch = torch.cat([dataset.clip(i) for i in micro_indices], dim=0).to(device)
            target_batch = torch.cat([clean_targets[i] for i in micro_indices], dim=0).to(device)
            micro_video_ids = [dataset.video_ids[i] for i in micro_indices]
            micro_mask_seed = stable_seed(seed, "mask", epoch, *micro_video_ids)
            try:
                batched_masks = [pair.to(device) for pair in masks_for(micro_mask_seed, batch_size=micro_count)]
            except TypeError:
                mask_lists = [
                    masks_for(stable_seed(seed, "mask", epoch, vid))
                    for vid in micro_video_ids
                ]
                batched_masks = batch_mask_pairs(mask_lists, device)

            pixels = clean_batch
            if condition == "adversarial-finetune":
                attack_seed = stable_seed(seed, "attack", step, micro_start)
                # Use one mask bank per microbatch during inner PGD-5.
                obj = native_objective(
                    model,
                    target_batch,
                    [batched_masks],
                    autocast_dtype=autocast_dtype,
                )
                pixels = pgd_linf(
                    obj,
                    clean_batch,
                    epsilon=settings.epsilon_255 / 255.0,
                    step_size=settings.step_size_255 / 255.0,
                    steps=settings.attack_steps,
                    restarts=settings.attack_restarts,
                    seed=attack_seed,
                ).adversarial

            with _autocast_ctx(device, autocast_dtype):
                micro_loss = model(pixels, target_batch, batched_masks).float()
            if not torch.isfinite(micro_loss):
                raise RuntimeError(f"Nonfinite training loss at step {step + 1}.")
            weight = micro_count / batch_count
            (micro_loss * weight).backward()
            batch_loss += micro_loss.detach().item() * weight

        if any(p.grad is not None for p in model.target_encoder.parameters()):
            raise RuntimeError("Frozen target_encoder acquired gradients.")
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"Nonfinite parameter gradient at step {step + 1}.")

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(batch_loss)
        step += 1

    synchronize(device)
    mean_loss = float(math.fsum(losses) / len(losses))
    stats = {
        "epoch": epoch + 1,
        "step": step,
        "updates": len(losses),
        "mean_loss": mean_loss,
        "encoder_lr": optimizer.param_groups[0]["lr"],
        "seconds": time.perf_counter() - started,
    }
    return stats, step


def _seed_bank(
    masks_for: Callable[[int], list[MaskPair]],
    seeds: Sequence[int],
    device: str,
) -> list[list[MaskPair]]:
    return [[pair.to(device) for pair in masks_for(s)] for s in seeds]


def evaluate_split(
    model: FixedTargetVJEPA,
    dataset: InMemoryClipDataset,
    clean_targets: Sequence[Tensor],
    masks_for: Callable[[int], list[MaskPair]],
    *,
    method: str,
    steps: int,
    restarts: int,
    attack_masks: int,
    scoring_masks: int,
    epsilon_255: float,
    step_size_255: float,
    base_seed: int,
    device: str,
    autocast_dtype: torch.dtype | None,
    collect_adversarial: list[Tensor] | None = None,
    return_per_clip: bool = False,
) -> dict:
    """Evaluate clean and adversarial masked prediction loss on a split."""
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Evaluate only at a gradient-free boundary.")
    saved_rng = rng_state(device)
    was_training = model.training
    synchronize(device)
    started = time.perf_counter()
    score_ns = "routine_score" if method == "routine" else "primary_score"
    attack_ns = f"{method}_attack"
    clean_losses: list[float] = []
    adv_losses: list[float] = []
    attack_losses: list[float] = []
    max_deltas: list[float] = []
    per_clip: list[dict] = []

    try:
        model.eval()
        for idx, row in enumerate(dataset.rows):
            vid = row["video_id"]
            atk_seeds = [
                evaluation_seed(base_seed, attack_ns, vid, draw=d) % (2**31 - 1)
                for d in range(attack_masks)
            ]
            scr_seeds = [
                evaluation_seed(base_seed, score_ns, vid, draw=d) % (2**31 - 1)
                for d in range(scoring_masks)
            ]
            if len(set(atk_seeds)) != len(atk_seeds) or len(set(scr_seeds)) != len(scr_seeds) or (set(atk_seeds) & set(scr_seeds)):
                raise ValueError(f"Mask seed collision for {vid}.")
            start_seed = evaluation_seed(base_seed, f"{method}_start", vid)
            clean = dataset.clip(idx).to(device)
            targets = clean_targets[idx].to(device)
            atk_obj = native_objective(
                model,
                targets,
                _seed_bank(masks_for, atk_seeds, device),
                autocast_dtype=autocast_dtype,
            )
            scr_obj = native_objective(
                model,
                targets,
                _seed_bank(masks_for, scr_seeds, device),
                autocast_dtype=autocast_dtype,
            )
            with torch.no_grad():
                clean_val = scr_obj(clean).item()
            if epsilon_255 == 0:
                adv = clean.detach()
                with torch.no_grad():
                    atk_val = atk_obj(adv).item()
            elif method == "fgsm":
                res = fgsm(atk_obj, clean, epsilon=epsilon_255 / 255.0)
                adv, atk_val = res.adversarial, res.losses.item()
            elif method == "random":
                gen = torch.Generator(device="cpu").manual_seed(start_seed)
                noise = torch.rand(clean.shape, generator=gen, dtype=torch.float32).to(device)
                adv = (clean.detach() + (2 * noise - 1) * (epsilon_255 / 255.0)).clamp(0, 1)
                with torch.no_grad():
                    atk_val = atk_obj(adv).item()
            else:
                res = pgd_linf(
                    atk_obj,
                    clean,
                    epsilon=epsilon_255 / 255.0,
                    step_size=step_size_255 / 255.0,
                    steps=steps,
                    restarts=restarts,
                    seed=start_seed,
                )
                adv, atk_val = res.adversarial, res.losses.item()
            with torch.no_grad():
                adv_val = scr_obj(adv).item()
            if collect_adversarial is not None:
                collect_adversarial.append(adv.detach().cpu())
            delta = (adv - clean).abs().max().item()
            clean_losses.append(clean_val)
            adv_losses.append(adv_val)
            attack_losses.append(atk_val)
            max_deltas.append(delta)
            if return_per_clip:
                per_clip.append(
                    {
                        "video_id": vid,
                        "clean_loss": clean_val,
                        "adversarial_loss": adv_val,
                        "attack_loss": atk_val,
                    }
                )
    finally:
        model.train(was_training)
        restore_rng(saved_rng, device)

    synchronize(device)
    n = len(dataset)
    result = {
        "panel": dataset.panel,
        "method": method,
        "epsilon_255": epsilon_255,
        "steps": steps,
        "restarts": restarts,
        "attack_masks": attack_masks,
        "scoring_masks": scoring_masks,
        "clips": n,
        "clean_loss": math.fsum(clean_losses) / n,
        "adversarial_loss": math.fsum(adv_losses) / n,
        "attack_loss": math.fsum(attack_losses) / n,
        "max_pixel_delta": max(max_deltas),
        "seconds": time.perf_counter() - started,
    }
    if return_per_clip:
        result["per_clip"] = per_clip
    return result


def _extract_in_memory_features(
    model: FixedTargetVJEPA,
    dataset: InMemoryClipDataset,
    device: str,
    *,
    autocast_dtype: torch.dtype | None,
    provenance: dict,
    batch_size: int = 1,
) -> dict:
    was_training = model.training
    model.eval()
    feats = []
    started = time.perf_counter()
    step = max(1, batch_size)
    try:
        with torch.no_grad():
            for start in range(0, len(dataset), step):
                end = min(len(dataset), start + step)
                pixels = torch.cat([dataset.clip(i) for i in range(start, end)], dim=0).to(device)
                with _autocast_ctx(device, autocast_dtype):
                    tokens = model.encoder(model.normalize(pixels))
                feats.append(tokens.float().mean(dim=1).cpu())
    finally:
        model.train(was_training)
    identity = {
        "encoder": state_digest(model.encoder),
        "target_encoder": state_digest(model.target_encoder),
    }
    return {
        "rows": [dict(r) for r in dataset.rows],
        "features": torch.cat(feats, dim=0),
        "contract": {
            "recipe": FEATURE_RECIPE,
            "panel": dataset.panel,
            "encoder_sha256": identity["encoder"],
            "target_sha256": identity["target_encoder"],
            "runtime": runtime_contract(device, model=model),
            "provenance": provenance,
        },
        "seconds": time.perf_counter() - started,
    }


def run_final_diagnostics(
    model: FixedTargetVJEPA,
    train_dataset: InMemoryClipDataset,
    val_dataset: InMemoryClipDataset,
    val_targets: Sequence[Tensor],
    masks_for: Callable[[int], list[MaskPair]],
    diag_cfg: dict,
    *,
    base_seed: int,
    device: str,
    autocast_dtype: torch.dtype | None,
    primary_adversarial: Sequence[Tensor] | None = None,
) -> dict:
    """Run convergence, FGSM, random, epsilon sweep, embedding PGD, and probe diagnostics."""
    if primary_adversarial is not None and len(primary_adversarial) != len(val_dataset):
        raise ValueError("primary_adversarial length must match val_dataset length.")
    results: dict = {}

    if "convergence_attack" in diag_cfg:
        c = diag_cfg["convergence_attack"]
        results["convergence"] = evaluate_split(
            model,
            val_dataset,
            val_targets,
            masks_for,
            method="convergence",
            steps=int(c["steps"]),
            restarts=int(c["restarts"]),
            attack_masks=int(c["attack_masks"]),
            scoring_masks=int(c["scoring_masks"]),
            epsilon_255=float(c["epsilon_255"]),
            step_size_255=float(c["step_size_255"]),
            base_seed=base_seed,
            device=device,
            autocast_dtype=autocast_dtype,
        )

    for key in ("fgsm", "random"):
        if key in diag_cfg:
            c = diag_cfg[key]
            results[key] = evaluate_split(
                model,
                val_dataset,
                val_targets,
                masks_for,
                method=key,
                steps=1,
                restarts=1,
                attack_masks=int(c["attack_masks"]),
                scoring_masks=int(c["scoring_masks"]),
                epsilon_255=float(c["epsilon_255"]),
                step_size_255=float(c["epsilon_255"]),
                base_seed=base_seed,
                device=device,
                autocast_dtype=autocast_dtype,
            )

    if "epsilon_sweep_255" in diag_cfg:
        sweep = []
        for eps in diag_cfg["epsilon_sweep_255"]:
            sweep.append(
                evaluate_split(
                    model,
                    val_dataset,
                    val_targets,
                    masks_for,
                    method="primary",
                    steps=20,
                    restarts=2,
                    attack_masks=4,
                    scoring_masks=4,
                    epsilon_255=float(eps),
                    step_size_255=1.0,
                    base_seed=base_seed,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
            )
        results["epsilon_sweep"] = sweep

    if "embedding_distance_pgd" in diag_cfg:
        ec = diag_cfg["embedding_distance_pgd"]
        was_training = model.training
        model.eval()
        distances: list[float] = []
        native_transfer: list[float] = []
        try:
            for idx, row in enumerate(val_dataset.rows):
                clean = val_dataset.clip(idx).to(device)
                targets = val_targets[idx].to(device)
                with torch.no_grad(), _autocast_ctx(device, autocast_dtype):
                    clean_emb = model.encoder(model.normalize(clean)).float().mean(dim=1).detach()
                obj = embedding_distance_objective(
                    model,
                    clean_emb,
                    metric=ec.get("metric", "l2"),
                    autocast_dtype=autocast_dtype,
                )
                atk = pgd_linf(
                    obj,
                    clean,
                    epsilon=float(ec["epsilon_255"]) / 255.0,
                    step_size=float(ec["step_size_255"]) / 255.0,
                    steps=int(ec["steps"]),
                    restarts=int(ec["restarts"]),
                    seed=evaluation_seed(base_seed, "embedding_pgd", row["video_id"]),
                )
                scr_seeds = [
                    evaluation_seed(base_seed, "primary_score", row["video_id"], draw=d) % (2**31 - 1)
                    for d in range(4)
                ]
                scr_obj = native_objective(
                    model,
                    targets,
                    _seed_bank(masks_for, scr_seeds, device),
                    autocast_dtype=autocast_dtype,
                )
                with torch.no_grad():
                    distances.append(atk.losses.item())
                    native_transfer.append(scr_obj(atk.adversarial).item())
        finally:
            model.train(was_training)
        results["embedding_distance_pgd"] = {
            "clips": len(val_dataset),
            "metric": ec.get("metric", "l2"),
            "mean_embedding_distance": math.fsum(distances) / len(distances),
            "mean_native_transfer_loss": math.fsum(native_transfer) / len(native_transfer),
        }

    if "linear_probe" in diag_cfg:
        lc = diag_cfg["linear_probe"]
        prov = {"scope": "final_diagnostics"}
        train_bundle = _extract_in_memory_features(
            model, train_dataset, device, autocast_dtype=autocast_dtype, provenance=prov
        )
        val_bundle = _extract_in_memory_features(
            model, val_dataset, device, autocast_dtype=autocast_dtype, provenance=prov
        )
        unique_classes = {int(r["class_id"]) for r in train_dataset.rows}
        if len(unique_classes) >= 2:
            probe = fit_ridge_probe(train_bundle)
            clean_score = _score_probe_safe(probe, val_bundle)

            # Evaluate direct classifier attack on validation clips (for classes in probe).
            was_training = model.training
            model.eval()
            direct_correct = 0
            direct_total = 0
            native_correct = 0
            native_total = 0
            probe_classes = set(probe["classes"].tolist())
            mean_t = probe["mean"].float().to(device)
            scale_t = probe["scale"].float().to(device)
            weights_t = probe["weights"].float().to(device)
            intercept_t = probe["intercept"].float().to(device)
            try:
                for idx, row in enumerate(val_dataset.rows):
                    label_val = int(row["class_id"])
                    if label_val not in probe_classes:
                        continue
                    clean = val_dataset.clip(idx).to(device)
                    labels = torch.tensor([label_val], dtype=torch.long)
                    # Direct probe attack
                    p_obj = probe_attack_objective(model, probe, labels, autocast_dtype=autocast_dtype)
                    p_adv = pgd_linf(
                        p_obj,
                        clean,
                        epsilon=float(lc["epsilon_255"]) / 255.0,
                        step_size=float(lc["step_size_255"]) / 255.0,
                        steps=int(lc["direct_attack_steps"]),
                        restarts=int(lc["direct_attack_restarts"]),
                        seed=evaluation_seed(base_seed, "direct_probe_attack", row["video_id"]),
                    ).adversarial
                    # Native attack transfer to probe (reuse primary PGD-20 clips when provided)
                    if primary_adversarial is not None:
                        n_adv = primary_adversarial[idx].to(device)
                    else:
                        targets = val_targets[idx].to(device)
                        atk_seeds = [
                            evaluation_seed(base_seed, "primary_attack", row["video_id"], draw=d) % (2**31 - 1)
                            for d in range(4)
                        ]
                        n_obj = native_objective(
                            model,
                            targets,
                            _seed_bank(masks_for, atk_seeds, device),
                            autocast_dtype=autocast_dtype,
                        )
                        n_adv = pgd_linf(
                            n_obj,
                            clean,
                            epsilon=float(lc["epsilon_255"]) / 255.0,
                            step_size=float(lc["step_size_255"]) / 255.0,
                            steps=20,
                            restarts=2,
                            seed=evaluation_seed(base_seed, "primary_start", row["video_id"]),
                        ).adversarial
                    with torch.no_grad():
                        for adv_tensor, is_direct in ((p_adv, True), (n_adv, False)):
                            with _autocast_ctx(device, autocast_dtype):
                                emb = model.encoder(model.normalize(adv_tensor)).float().mean(dim=1)
                            logits = ((emb - mean_t) / scale_t) @ weights_t + intercept_t
                            pred = int(probe["classes"][logits.argmax(dim=1).cpu().item()].item())
                            if is_direct:
                                direct_total += 1
                                direct_correct += int(pred == label_val)
                            else:
                                native_total += 1
                                native_correct += int(pred == label_val)
            finally:
                model.train(was_training)

            results["linear_probe"] = {
                "clean_val_accuracy": clean_score["accuracy"] if clean_score else None,
                "native_transfer_val_accuracy": native_correct / native_total if native_total else None,
                "direct_attack_val_accuracy": direct_correct / direct_total if direct_total else None,
                "raw_train_diagnostics": raw_feature_diagnostics(train_bundle["features"]),
                "raw_val_diagnostics": raw_feature_diagnostics(val_bundle["features"]),
            }
        else:
            results["linear_probe"] = {"skipped": "fewer_than_2_training_classes"}

    return results


def _score_probe_safe(probe: dict, bundle: dict) -> dict | None:
    try:
        return score_ridge_probe(probe, bundle, allow_confirmation=True, allow_test=True)
    except ValueError:
        return None


def load_finetuned_weights(model: FixedTargetVJEPA, checkpoint_path: Path) -> dict:
    """Load encoder/predictor weights saved by ExperimentRunner into an initialized model."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected_target = state_digest(model.target_encoder)
    if state.get("target_sha256") != expected_target:
        raise ValueError(
            f"Target encoder SHA-256 mismatch loading {checkpoint_path}: "
            f"checkpoint={state.get('target_sha256')}, model={expected_target}."
        )
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.predictor.load_state_dict(state["predictor"], strict=True)
    model.target_encoder.requires_grad_(False).eval()
    return {
        "epoch": state.get("epoch"),
        "step": state.get("step"),
        "condition": state.get("condition"),
        "seed": state.get("seed"),
        "best_epoch": state.get("best_epoch"),
        "best_val_adv_loss": state.get("best_val_adv_loss"),
        "target_sha256": expected_target,
    }


def evaluate_checkpoint_on_split(
    model: FixedTargetVJEPA,
    train_dataset: InMemoryClipDataset,
    eval_dataset: InMemoryClipDataset,
    eval_targets: Sequence[Tensor],
    masks_for: Callable[[int], list[MaskPair]],
    eval_cfg: dict,
    *,
    base_seed: int,
    device: str,
    autocast_dtype: torch.dtype | None,
    include_convergence: bool = False,
    include_eps_sweep: bool = False,
) -> dict:
    """Evaluate one checkpoint with PGD-20 primary + diagnostics, reusing primary adv clips."""
    pc = eval_cfg["primary_attack"]
    adv_clips: list[Tensor] = []
    primary = evaluate_split(
        model,
        eval_dataset,
        eval_targets,
        masks_for,
        method="primary",
        steps=int(pc["steps"]),
        restarts=int(pc["restarts"]),
        attack_masks=int(pc["attack_masks"]),
        scoring_masks=int(pc["scoring_masks"]),
        epsilon_255=float(pc["epsilon_255"]),
        step_size_255=float(pc["step_size_255"]),
        base_seed=base_seed,
        device=device,
        autocast_dtype=autocast_dtype,
        collect_adversarial=adv_clips,
        return_per_clip=True,
    )

    full_diag = eval_cfg.get("final_diagnostics", {})
    filtered_diag: dict = {}
    for key in ("fgsm", "random", "embedding_distance_pgd", "linear_probe"):
        if key in full_diag:
            filtered_diag[key] = full_diag[key]
    if include_convergence and "convergence_attack" in full_diag:
        filtered_diag["convergence_attack"] = full_diag["convergence_attack"]
    if include_eps_sweep and "epsilon_sweep_255" in full_diag:
        filtered_diag["epsilon_sweep_255"] = full_diag["epsilon_sweep_255"]

    diagnostics = run_final_diagnostics(
        model,
        train_dataset,
        eval_dataset,
        eval_targets,
        masks_for,
        filtered_diag,
        base_seed=base_seed,
        device=device,
        autocast_dtype=autocast_dtype,
        primary_adversarial=adv_clips,
    )
    return {
        "primary": primary,
        "diagnostics": diagnostics,
        "encoder_sha256": state_digest(model.encoder),
        "target_sha256": state_digest(model.target_encoder),
    }


class ExperimentRunner:
    """Orchestrate 0..N epoch training, evaluation, checkpointing, and resume."""

    def __init__(
        self,
        model: FixedTargetVJEPA,
        train_dataset: InMemoryClipDataset,
        val_dataset: InMemoryClipDataset,
        masks_for: Callable[[int], list[MaskPair]],
        settings: ExperimentSettings,
        eval_cfg: dict,
        *,
        condition: str,
        seed: int,
        run_dir: Path,
        checkpoint_dir: Path,
        device: str,
        resume: bool = False,
        save_intermediate_anchors: bool = True,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.masks_for = masks_for
        self.settings = settings
        self.eval_cfg = eval_cfg
        self.condition = condition
        self.seed = seed
        self.run_dir = Path(run_dir).resolve()
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.device = device
        self.save_intermediate_anchors = save_intermediate_anchors
        self.autocast_dtype = resolve_autocast_dtype(settings.precision, device)

        self.model.to(device)
        self.target_sha256 = state_digest(self.model.target_encoder)
        self.optimizer = make_adamw(
            self.model,
            encoder_lr=settings.encoder_lr,
            predictor_lr=settings.predictor_lr,
            betas=settings.betas,
            eps=settings.eps,
            weight_decay=settings.weight_decay,
            device=device,
            exclude_1d_and_bias=settings.exclude_1d_and_bias_from_wd,
        )

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self.latest_ckpt = self.checkpoint_dir / "latest.pt"
        self.best_ckpt = self.checkpoint_dir / "best.pt"
        self.final_ckpt = self.checkpoint_dir / "final.pt"

        self.train_targets = precompute_clean_targets(
            self.model, self.train_dataset, device, autocast_dtype=self.autocast_dtype
        )
        self.val_targets = precompute_clean_targets(
            self.model, self.val_dataset, device, autocast_dtype=self.autocast_dtype
        )

        self.current_epoch = 0
        self.step = 0
        self.records: list[dict] = []
        self.best_epoch: int | None = None
        self.best_val_adv_loss: float | None = None

        if resume:
            self._restore()
        else:
            if self.metrics_path.exists() or self.latest_ckpt.exists():
                raise FileExistsError(
                    f"Run outputs already exist in {self.run_dir} or {self.checkpoint_dir}; pass --resume."
                )
            _atomic_write_json(
                self.run_dir / "config_resolved.json",
                {
                    "condition": condition,
                    "seed": seed,
                    "device": device,
                    "settings": asdict(settings),
                    "eval_cfg": eval_cfg,
                    "train_clips": len(train_dataset),
                    "val_clips": len(val_dataset),
                    "target_sha256": self.target_sha256,
                },
            )
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed)

    def _save_checkpoint(self, path: Path, epoch: int, *, include_optimizer: bool = False) -> None:
        payload = {
            "epoch": epoch,
            "step": self.step,
            "condition": self.condition,
            "seed": self.seed,
            "target_sha256": self.target_sha256,
            "best_epoch": self.best_epoch,
            "best_val_adv_loss": self.best_val_adv_loss,
            "encoder": {k: v.detach().cpu() for k, v in self.model.encoder.state_dict().items()},
            "predictor": {k: v.detach().cpu() for k, v in self.model.predictor.state_dict().items()},
        }
        if include_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
            payload["rng"] = rng_state(self.device)
        _atomic_torch_save(path, payload)

    def _restore(self) -> None:
        if not self.latest_ckpt.is_file():
            raise FileNotFoundError(f"Cannot resume: missing {self.latest_ckpt}")
        state = torch.load(self.latest_ckpt, map_location="cpu", weights_only=False)
        if state["target_sha256"] != self.target_sha256:
            raise ValueError("Target encoder SHA-256 mismatch on resume.")
        if state["condition"] != self.condition or state["seed"] != self.seed:
            raise ValueError("Condition or seed mismatch on resume.")
        self.model.encoder.load_state_dict(state["encoder"], strict=True)
        self.model.predictor.load_state_dict(state["predictor"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], self.device)
        self.current_epoch = int(state["epoch"])
        self.step = int(state["step"])
        self.best_epoch = state["best_epoch"]
        self.best_val_adv_loss = state["best_val_adv_loss"]
        if self.metrics_path.is_file():
            lines = [ln for ln in self.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.records = [json.loads(ln) for ln in lines]
            # Drop any duplicate/partial records past saved epoch
            self.records = [r for r in self.records if int(r["epoch"]) <= self.current_epoch]
            self.metrics_path.write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in self.records),
                encoding="utf-8",
            )

    def _write_summary(self, *, complete: bool, final_diagnostics: dict | None = None) -> dict:
        final_primary = None
        for rec in reversed(self.records):
            if "val_primary" in rec:
                final_primary = rec["val_primary"]["adversarial_loss"]
                break
        gap = (
            (final_primary - self.best_val_adv_loss)
            if (final_primary is not None and self.best_val_adv_loss is not None)
            else None
        )
        summary = {
            "condition": self.condition,
            "seed": self.seed,
            "epochs_target": self.settings.epochs,
            "last_completed_epoch": self.current_epoch,
            "completed_steps": self.step,
            "complete": complete,
            "best_epoch": self.best_epoch,
            "best_val_adv_loss": self.best_val_adv_loss,
            "final_val_adv_loss": final_primary,
            "best_vs_final_gap": gap,
            "target_sha256": self.target_sha256,
        }
        if final_diagnostics is not None:
            summary["final_diagnostics"] = final_diagnostics
        _atomic_write_json(self.summary_path, summary)
        return summary

    def _evaluate_epoch(self, epoch: int, train_stats: dict | None) -> dict:
        base_seed = int(self.eval_cfg.get("mask_seed", 20261020))
        primary_epochs = set(int(e) for e in self.eval_cfg.get("primary_epochs", [0, self.settings.epochs]))
        primary_epochs.add(0)
        primary_epochs.add(self.settings.epochs)
        record: dict = {"epoch": epoch, "step": self.step}
        if train_stats is not None:
            record["train"] = train_stats

        if self.eval_cfg.get("routine_every_epoch", True):
            rc = self.eval_cfg["routine_attack"]
            record["val_routine"] = evaluate_split(
                self.model,
                self.val_dataset,
                self.val_targets,
                self.masks_for,
                method="routine",
                steps=int(rc["steps"]),
                restarts=int(rc["restarts"]),
                attack_masks=int(rc["attack_masks"]),
                scoring_masks=int(rc["scoring_masks"]),
                epsilon_255=float(rc["epsilon_255"]),
                step_size_255=float(rc["step_size_255"]),
                base_seed=base_seed,
                device=self.device,
                autocast_dtype=self.autocast_dtype,
            )

        if epoch in primary_epochs:
            pc = self.eval_cfg["primary_attack"]
            primary = evaluate_split(
                self.model,
                self.val_dataset,
                self.val_targets,
                self.masks_for,
                method="primary",
                steps=int(pc["steps"]),
                restarts=int(pc["restarts"]),
                attack_masks=int(pc["attack_masks"]),
                scoring_masks=int(pc["scoring_masks"]),
                epsilon_255=float(pc["epsilon_255"]),
                step_size_255=float(pc["step_size_255"]),
                base_seed=base_seed,
                device=self.device,
                autocast_dtype=self.autocast_dtype,
            )
            record["val_primary"] = primary
            adv_loss = primary["adversarial_loss"]
            if self.best_val_adv_loss is None or adv_loss < self.best_val_adv_loss:
                self.best_val_adv_loss = adv_loss
                self.best_epoch = epoch
                self._save_checkpoint(self.best_ckpt, epoch)
            if self.save_intermediate_anchors:
                self._save_checkpoint(self.checkpoint_dir / f"epoch_{epoch:03d}.pt", epoch)
            if epoch == self.settings.epochs:
                self._save_checkpoint(self.final_ckpt, epoch)

        return record

    def run(self, *, run_final_diag: bool = False, on_epoch: Callable[[dict], None] | None = None) -> dict:
        stop_requested = []
        handlers = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                handlers[sig] = signal.signal(sig, lambda signum, frame: stop_requested.append(signum))
            except ValueError:
                pass

        final_diag = None
        try:
            if not self.records:
                rec0 = self._evaluate_epoch(0, None)
                self.records.append(rec0)
                with self.metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec0, sort_keys=True) + "\n")
                self._save_checkpoint(self.latest_ckpt, 0, include_optimizer=True)
                self._write_summary(complete=False)
                if on_epoch is not None:
                    on_epoch(rec0)

            for epoch in range(self.current_epoch, self.settings.epochs):
                if stop_requested:
                    break
                train_stats, self.step = train_epoch(
                    self.model,
                    self.optimizer,
                    self.train_dataset,
                    self.train_targets,
                    self.masks_for,
                    self.settings,
                    condition=self.condition,
                    seed=self.seed,
                    epoch=epoch,
                    starting_step=self.step,
                    device=self.device,
                    autocast_dtype=self.autocast_dtype,
                )
                self.current_epoch = epoch + 1
                rec = self._evaluate_epoch(self.current_epoch, train_stats)
                self.records.append(rec)
                with self.metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec, sort_keys=True) + "\n")
                self._save_checkpoint(self.latest_ckpt, self.current_epoch, include_optimizer=True)
                self._write_summary(complete=False)
                if on_epoch is not None:
                    on_epoch(rec)

            complete = self.current_epoch == self.settings.epochs and not stop_requested
            if complete and run_final_diag and "final_diagnostics" in self.eval_cfg:
                final_diag = run_final_diagnostics(
                    self.model,
                    self.train_dataset,
                    self.val_dataset,
                    self.val_targets,
                    self.masks_for,
                    self.eval_cfg["final_diagnostics"],
                    base_seed=int(self.eval_cfg.get("mask_seed", 20261020)),
                    device=self.device,
                    autocast_dtype=self.autocast_dtype,
                )
            return self._write_summary(complete=complete, final_diagnostics=final_diag)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def build_tiny_vjepa(upstream: Path, *, seed: int = 7) -> tuple[FixedTargetVJEPA, Callable[[int], list[MaskPair]], InMemoryClipDataset, InMemoryClipDataset]:
    """Build a small 2-layer upstream V-JEPA 2 model and synthetic datasets for smoke tests."""
    import copy
    from functools import partial
    import importlib
    from torch import nn

    use_upstream(upstream)
    torch.manual_seed(seed)
    vit = importlib.import_module("src.models.vision_transformer")
    pred = importlib.import_module("src.models.predictor")
    common = dict(
        img_size=16,
        patch_size=4,
        num_frames=4,
        tubelet_size=2,
        use_rope=True,
        num_heads=2,
        depth=2,
        use_sdpa=True,
    )
    encoder = vit.VisionTransformer(embed_dim=128, norm_layer=partial(nn.LayerNorm, eps=1e-6), **common)
    predictor = pred.vit_predictor(
        embed_dim=128, predictor_embed_dim=64, use_mask_tokens=True, num_mask_tokens=10, **common
    )
    target = copy.deepcopy(encoder)
    with torch.no_grad():
        target.patch_embed.proj.weight.add_(0.01)
    model = FixedTargetVJEPA(encoder, predictor, target)

    def masks_for(mseed: int, batch_size: int = 1) -> list[MaskPair]:
        gen = torch.Generator().manual_seed(mseed)
        ctx0, tgt0, ctx1, tgt1 = [], [], [], []
        for _ in range(batch_size):
            indices = torch.randperm(32, generator=gen)
            ctx0.append(indices[:8])
            tgt0.append(indices[8:])
            ctx1.append(indices[:24])
            tgt1.append(indices[24:])
        return [
            MaskPair(torch.stack(ctx0, dim=0), torch.stack(tgt0, dim=0)),
            MaskPair(torch.stack(ctx1, dim=0), torch.stack(tgt1, dim=0)),
        ]

    gen = torch.Generator().manual_seed(17)
    train_clips = [0.2 + 0.6 * torch.rand(3, 4, 16, 16, generator=gen) for _ in range(4)]
    val_clips = [0.2 + 0.6 * torch.rand(3, 4, 16, 16, generator=gen) for _ in range(2)]
    train_rows = [
        {"video_id": f"train_{i}", "relative_path": f"c{i % 2}/train_{i}.avi", "class_id": str(i % 2), "source_group_id": f"g{i}"}
        for i in range(4)
    ]
    val_rows = [
        {"video_id": f"val_{i}", "relative_path": f"c{i % 2}/val_{i}.avi", "class_id": str(i % 2), "source_group_id": f"vg{i}"}
        for i in range(2)
    ]
    return model, masks_for, InMemoryClipDataset("train", train_rows, train_clips), InMemoryClipDataset("exploration_validation", val_rows, val_clips)


def run_benchmark(
    model: FixedTargetVJEPA,
    train_dataset: InMemoryClipDataset,
    val_dataset: InMemoryClipDataset,
    masks_for: Callable[[int], list[MaskPair]],
    settings: ExperimentSettings,
    eval_cfg: dict,
    *,
    device: str,
    gpu_hourly_usd: float,
    total_train_clips: int = 100,
    total_val_clips: int = 20,
) -> dict:
    """Measure clean update, adversarial update, and primary eval clip speed + USD projection."""
    autocast_dtype = resolve_autocast_dtype(settings.precision, device)
    model.to(device)
    optimizer = make_adamw(
        model,
        encoder_lr=settings.encoder_lr,
        predictor_lr=settings.predictor_lr,
        betas=settings.betas,
        eps=settings.eps,
        weight_decay=settings.weight_decay,
        device=device,
        exclude_1d_and_bias=settings.exclude_1d_and_bias_from_wd,
    )
    train_subset = InMemoryClipDataset(
        train_dataset.panel,
        train_dataset.rows[: min(len(train_dataset), settings.effective_batch_size)],
        train_dataset.clips[: min(len(train_dataset), settings.effective_batch_size)],
    )
    val_subset = InMemoryClipDataset(
        val_dataset.panel,
        val_dataset.rows[:1],
        val_dataset.clips[:1],
    )
    train_targets = precompute_clean_targets(model, train_subset, device, autocast_dtype=autocast_dtype)
    val_targets = precompute_clean_targets(model, val_subset, device, autocast_dtype=autocast_dtype)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    clean_stats, _ = train_epoch(
        model,
        optimizer,
        train_subset,
        train_targets,
        masks_for,
        settings,
        condition="clean-finetune",
        seed=0,
        epoch=0,
        starting_step=0,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    adv_stats, _ = train_epoch(
        model,
        optimizer,
        train_subset,
        train_targets,
        masks_for,
        settings,
        condition="adversarial-finetune",
        seed=0,
        epoch=0,
        starting_step=0,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    pc = eval_cfg["primary_attack"]
    primary_1clip = evaluate_split(
        model,
        val_subset,
        val_targets,
        masks_for,
        method="primary",
        steps=int(pc["steps"]),
        restarts=int(pc["restarts"]),
        attack_masks=int(pc["attack_masks"]),
        scoring_masks=int(pc["scoring_masks"]),
        epsilon_255=float(pc["epsilon_255"]),
        step_size_255=float(pc["step_size_255"]),
        base_seed=int(eval_cfg.get("mask_seed", 20261020)),
        device=device,
        autocast_dtype=autocast_dtype,
    )
    peak_vram_gib = (
        torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else None
    )

    updates_per_epoch = math.ceil(total_train_clips / settings.effective_batch_size)
    # Approximate clean and adv epoch times from measured effective-batch updates
    clean_epoch_sec = (clean_stats["seconds"] / clean_stats["updates"]) * updates_per_epoch
    adv_epoch_sec = (adv_stats["seconds"] / adv_stats["updates"]) * updates_per_epoch
    primary_eval_sec = primary_1clip["seconds"] * total_val_clips
    num_primary_epochs = len(set(eval_cfg.get("primary_epochs", [])) | {0, settings.epochs})
    # Routine PGD-5/EOT-1 costs ~1/8 of primary PGD-20/R2/EOT-4
    routine_eval_sec = (primary_eval_sec / 8.0) * settings.epochs

    clean_run_hours = (settings.epochs * clean_epoch_sec + num_primary_epochs * primary_eval_sec + routine_eval_sec) / 3600.0
    adv_run_hours = (settings.epochs * adv_epoch_sec + num_primary_epochs * primary_eval_sec + routine_eval_sec) / 3600.0
    exploration_hours = clean_run_hours + adv_run_hours
    confirmation_hours = 3.0 * exploration_hours
    total_hours_8runs = exploration_hours + confirmation_hours
    return {
        "device": device,
        "precision": settings.precision,
        "micro_batch_size": settings.micro_batch_size,
        "peak_vram_gib": peak_vram_gib,
        "clean_update_seconds": clean_stats["seconds"],
        "adv_update_seconds": adv_stats["seconds"],
        "primary_eval_1clip_seconds": primary_1clip["seconds"],
        "projected_exploration_hours_2runs": exploration_hours,
        "projected_exploration_usd": exploration_hours * gpu_hourly_usd,
        "projected_full_8runs_hours": total_hours_8runs,
        "projected_full_8runs_usd": total_hours_8runs * gpu_hourly_usd,
        "gpu_hourly_usd": gpu_hourly_usd,
        "fits_compute_cap_160_usd": (total_hours_8runs * gpu_hourly_usd) <= 160.0,
    }
