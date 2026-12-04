"""Tests for production training, evaluation, sequential EOT, baselines, and plotting."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from attacks.pgd import (
    embedding_distance_objective,
    native_objective,
    pgd_linf,
    probe_attack_objective,
)
from models.diagnostics import state_digest
from models.experiment import (
    ExperimentRunner,
    ExperimentSettings,
    InMemoryClipDataset,
    build_param_groups,
    build_tiny_vjepa,
    evaluate_checkpoint_on_split,
    evaluate_split,
    load_finetuned_weights,
    precompute_clean_targets,
    run_benchmark,
    run_final_diagnostics,
)
from models.features import fit_ridge_probe
from models.training import TrainingMaskSampler, runtime_contract
from scripts.plot_results import generate_report

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/vjepa2"


def test_pgd_rejects_multiple_restarts_without_random_start():
    clean = torch.full((2, 3, 2, 4, 4), 0.5)
    with pytest.raises(ValueError, match="random_start=True"):
        pgd_linf(
            lambda x: x.sum(dim=(1, 2, 3, 4)),
            clean,
            epsilon=4 / 255,
            step_size=1 / 255,
            steps=2,
            restarts=2,
            random_start=False,
        )


def test_sequential_eot_loss_and_grad_matches_stacked():
    tiny_model, masks_for, train_ds, _ = build_tiny_vjepa(UPSTREAM)
    tiny_model.eval()
    clean = train_ds.clip(0)
    targets = tiny_model.clean_targets(clean)
    bank = [masks_for(s) for s in (101, 202, 303, 404)]

    obj = native_objective(tiny_model, targets, bank)
    px_stacked = clean.clone().detach().requires_grad_(True)
    loss_stacked = obj(px_stacked)
    grad_stacked, = torch.autograd.grad(loss_stacked.sum(), px_stacked)

    px_seq = clean.clone().detach().requires_grad_(True)
    loss_seq, grad_seq = obj.loss_and_grad(px_seq)

    torch.testing.assert_close(loss_seq, loss_stacked, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad_seq, grad_stacked, rtol=1e-5, atol=1e-6)


def test_embedding_distance_and_probe_attack_objectives_respect_bounds():
    tiny_model, _, train_ds, _ = build_tiny_vjepa(UPSTREAM)
    tiny_model.eval()
    clean = torch.cat([train_ds.clip(i) for i in range(4)], dim=0)
    with torch.no_grad():
        clean_emb = tiny_model.encoder(tiny_model.normalize(clean)).mean(dim=1)

    emb_obj = embedding_distance_objective(tiny_model, clean_emb, metric="l2")
    eps = 4 / 255
    emb_res = pgd_linf(emb_obj, clean, epsilon=eps, step_size=1 / 255, steps=3, seed=5)
    assert (emb_res.adversarial >= 0).all() and (emb_res.adversarial <= 1).all()
    assert (emb_res.adversarial - clean).abs().max() <= eps + 1e-7
    assert (emb_res.losses >= emb_obj(clean) - 1e-7).all()

    bundle = {
        "rows": train_ds.rows,
        "features": clean_emb.cpu(),
        "contract": {
            "recipe": "clean-context-all-tokens-mean-fp32-v1",
            "panel": "train",
            "encoder_sha256": state_digest(tiny_model.encoder),
            "target_sha256": state_digest(tiny_model.target_encoder),
            "runtime": runtime_contract("cpu", model=tiny_model),
            "provenance": {"test": True},
        },
    }
    probe = fit_ridge_probe(bundle)
    labels = torch.tensor([int(r["class_id"]) for r in train_ds.rows], dtype=torch.long)
    p_obj = probe_attack_objective(tiny_model, probe, labels)
    p_res = pgd_linf(p_obj, clean, epsilon=eps, step_size=1 / 255, steps=3, seed=9)
    assert (p_res.adversarial >= 0).all() and (p_res.adversarial <= 1).all()
    assert (p_res.adversarial - clean).abs().max() <= eps + 1e-7
    assert (p_res.losses >= p_obj(clean) - 1e-7).all()


def test_build_param_groups_matches_upstream_weight_decay_rules():
    tiny_model, _, _, _ = build_tiny_vjepa(UPSTREAM)
    groups = build_param_groups(
        tiny_model,
        encoder_lr=1e-5,
        predictor_lr=1e-4,
        weight_decay=0.04,
        exclude_1d_and_bias=True,
    )
    assigned_ids = []
    target_ids = {id(p) for p in tiny_model.target_encoder.parameters()}
    for group in groups:
        for param in group["params"]:
            assigned_ids.append(id(param))
            assert id(param) not in target_ids
            if not group["decay"]:
                assert group["weight_decay"] == 0.0
            else:
                assert group["weight_decay"] == 0.04
                assert param.ndim >= 2

    trainable = [
        p
        for m in (tiny_model.encoder, tiny_model.predictor)
        for p in m.parameters()
        if p.requires_grad
    ]
    assert len(assigned_ids) == len(set(assigned_ids)) == len(trainable)

    no_decay_names = {
        name
        for m in (tiny_model.encoder, tiny_model.predictor)
        for name, p in m.named_parameters()
        if p.requires_grad and (p.ndim < 2 or name.endswith(".bias") or "mask_tokens" in name)
    }
    assert len(no_decay_names) > 0
    for m in (tiny_model.encoder, tiny_model.predictor):
        for name, p in m.named_parameters():
            if name in no_decay_names:
                matched = [g for g in groups if any(gp is p for gp in g["params"])]
                assert len(matched) == 1 and matched[0]["weight_decay"] == 0.0


@pytest.mark.parametrize("condition", ["clean-finetune", "adversarial-finetune"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_experiment_runner_end_to_end_and_resume(tmp_path, condition, precision):
    base_model, masks_for, train_ds, val_ds = build_tiny_vjepa(UPSTREAM)
    target_before = state_digest(base_model.target_encoder)

    settings = ExperimentSettings(
        epochs=2,
        effective_batch_size=3,  # exercises partial final batch (4 clips -> 3 + 1)
        micro_batch_size=2,
        warmup_epochs=1,
        decay_after_epochs=(1,),
        decay_factor=0.1,
        precision=precision,
        attack_steps=2,
    )
    eval_cfg = {
        "mask_seed": 20261020,
        "routine_every_epoch": True,
        "routine_attack": {"steps": 2, "restarts": 1, "attack_masks": 1, "scoring_masks": 1, "epsilon_255": 4, "step_size_255": 1},
        "primary_epochs": [0, 1, 2],
        "primary_attack": {"steps": 2, "restarts": 2, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
        "final_diagnostics": {
            "convergence_attack": {"steps": 3, "restarts": 2, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
            "fgsm": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
            "random": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
            "epsilon_sweep_255": [0, 1, 2, 4, 8],
            "embedding_distance_pgd": {"steps": 2, "restarts": 1, "epsilon_255": 4, "step_size_255": 1, "metric": "l2"},
            "linear_probe": {"ridge_lambda": 1.0, "direct_attack_steps": 2, "direct_attack_restarts": 1, "epsilon_255": 4, "step_size_255": 1},
        },
    }

    full_run = tmp_path / "full_run"
    full_ckpt = tmp_path / "full_ckpt"
    runner_full = ExperimentRunner(
        copy.deepcopy(base_model),
        train_ds,
        val_ds,
        masks_for,
        settings,
        eval_cfg,
        condition=condition,
        seed=0,
        run_dir=full_run,
        checkpoint_dir=full_ckpt,
        device="cpu",
    )
    summary_full = runner_full.run(run_final_diag=(precision == "float32"))
    assert summary_full["complete"] is True
    assert summary_full["last_completed_epoch"] == 2
    assert summary_full["best_epoch"] in (0, 1, 2)
    assert (full_ckpt / "best.pt").is_file()
    assert (full_ckpt / "latest.pt").is_file()
    assert state_digest(runner_full.model.target_encoder) == target_before

    latest_state = torch.load(full_ckpt / "latest.pt", map_location="cpu", weights_only=False)
    best_state = torch.load(full_ckpt / "best.pt", map_location="cpu", weights_only=False)
    anchor_state = torch.load(full_ckpt / "epoch_000.pt", map_location="cpu", weights_only=False)
    assert "optimizer" in latest_state and "rng" in latest_state
    assert "optimizer" not in best_state and "rng" not in best_state
    assert "encoder" in best_state and "predictor" in best_state
    assert "optimizer" not in anchor_state and "rng" not in anchor_state
    assert "encoder" in anchor_state and "predictor" in anchor_state

    records_full = [json.loads(ln) for ln in (full_run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records_full] == [0, 1, 2]
    best_rec = min(records_full, key=lambda r: (r["val_primary"]["adversarial_loss"], r["epoch"]))
    assert summary_full["best_epoch"] == best_rec["epoch"]
    assert summary_full["best_val_adv_loss"] == pytest.approx(best_rec["val_primary"]["adversarial_loss"])

    if precision == "float32":
        diag = summary_full["final_diagnostics"]
        assert len(diag["epsilon_sweep"]) == 5
        assert [row["epsilon_255"] for row in diag["epsilon_sweep"]] == [0.0, 1.0, 2.0, 4.0, 8.0]
        assert diag["epsilon_sweep"][0]["max_pixel_delta"] == 0.0
        assert "clean_val_accuracy" in diag["linear_probe"]
        assert "direct_attack_val_accuracy" in diag["linear_probe"]

    # Interrupted at epoch 1 and resumed -> matches epoch-2 loss
    if precision == "float32":
        part_run = tmp_path / "part_run"
        part_ckpt = tmp_path / "part_ckpt"
        settings_1ep = ExperimentSettings(
            epochs=1,
            effective_batch_size=3,
            micro_batch_size=2,
            warmup_epochs=1,
            decay_after_epochs=(1,),
            decay_factor=0.1,
            precision=precision,
            attack_steps=2,
        )
        r1 = ExperimentRunner(
            copy.deepcopy(base_model),
            train_ds,
            val_ds,
            masks_for,
            settings_1ep,
            eval_cfg,
            condition=condition,
            seed=0,
            run_dir=part_run,
            checkpoint_dir=part_ckpt,
            device="cpu",
        )
        r1.run()
        r2 = ExperimentRunner(
            copy.deepcopy(base_model),
            train_ds,
            val_ds,
            masks_for,
            settings,
            eval_cfg,
            condition=condition,
            seed=0,
            run_dir=part_run,
            checkpoint_dir=part_ckpt,
            device="cpu",
            resume=True,
        )
        summary_resumed = r2.run()
        assert summary_resumed["last_completed_epoch"] == 2
        assert summary_resumed["final_val_adv_loss"] == pytest.approx(summary_full["final_val_adv_loss"], rel=1e-5, abs=1e-6)


def test_cli_tiny_smoke_and_plot_results(tmp_path):
    out_root = tmp_path / "out"
    for cond in ("clean-finetune", "adversarial-finetune"):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_experiment.py"),
                "--tiny-smoke",
                "--condition",
                cond,
                "--seed",
                "0",
                "--device",
                "cpu",
                "--precision",
                "float32",
                "--epochs",
                "2",
                "--output-root",
                str(out_root),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Completed in" in proc.stdout

    report_dir = tmp_path / "figures"
    result = generate_report(
        [
            out_root / "runs/clean-finetune/seed-0",
            out_root / "runs/adversarial-finetune/seed-0",
        ],
        report_dir,
    )
    assert Path(result["markdown"]).is_file()
    assert Path(result["csv"]).is_file()
    assert "<svg" in Path(result["training_curves_svg"]).read_text()
    assert "<svg" in Path(result["overfitting_gap_svg"]).read_text()
    with Path(result["csv"]).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def test_benchmark_projection_returns_valid_summary():
    tiny_model, masks_for, train_ds, val_ds = build_tiny_vjepa(UPSTREAM)
    settings = ExperimentSettings(epochs=30, effective_batch_size=2, micro_batch_size=2, precision="float32", attack_steps=2)
    eval_cfg = {
        "mask_seed": 20261020,
        "primary_epochs": [0, 15, 30],
        "primary_attack": {"steps": 2, "restarts": 1, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
    }
    bench = run_benchmark(
        tiny_model,
        train_ds,
        val_ds,
        masks_for,
        settings,
        eval_cfg,
        device="cpu",
        gpu_hourly_usd=0.60,
    )
    assert bench["clean_update_seconds"] > 0
    assert bench["adv_update_seconds"] > 0
    assert bench["projected_full_8runs_usd"] > 0


def test_training_mask_sampler_supports_batched_microbatches():
    sampler = TrainingMaskSampler(UPSTREAM)
    masks = sampler(12345, batch_size=4)
    masks_repeat = sampler(12345, batch_size=4)
    assert len(masks) >= 1
    for pair, pair_repeat in zip(masks, masks_repeat):
        assert pair.context.ndim == 2 and pair.target.ndim == 2
        assert pair.context.shape[0] == 4 and pair.target.shape[0] == 4
        assert pair.context.dtype == torch.long and pair.target.dtype == torch.long
        assert torch.equal(pair.context, pair_repeat.context)
        assert torch.equal(pair.target, pair_repeat.target)
        for row_idx in range(4):
            assert not torch.isin(pair.context[row_idx], pair.target[row_idx]).any()


def test_experiment_runner_no_intermediate_anchors(tmp_path):
    base_model, masks_for, train_ds, val_ds = build_tiny_vjepa(UPSTREAM)
    settings = ExperimentSettings(
        epochs=2,
        effective_batch_size=4,
        micro_batch_size=2,
        warmup_epochs=1,
        decay_after_epochs=(1,),
        decay_factor=0.1,
        precision="float32",
        attack_steps=2,
    )
    eval_cfg = {
        "mask_seed": 20261020,
        "routine_every_epoch": False,
        "primary_epochs": [0, 1, 2],
        "primary_attack": {"steps": 2, "restarts": 1, "attack_masks": 1, "scoring_masks": 1, "epsilon_255": 4, "step_size_255": 1},
    }
    ckpt_dir = tmp_path / "ckpt"
    runner = ExperimentRunner(
        copy.deepcopy(base_model),
        train_ds,
        val_ds,
        masks_for,
        settings,
        eval_cfg,
        condition="clean-finetune",
        seed=11,
        run_dir=tmp_path / "run",
        checkpoint_dir=ckpt_dir,
        device="cpu",
        save_intermediate_anchors=False,
    )
    summary = runner.run()
    assert summary["complete"] is True
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()
    assert (ckpt_dir / "final.pt").is_file()
    assert not (ckpt_dir / "epoch_000.pt").exists()
    assert not (ckpt_dir / "epoch_001.pt").exists()
    assert not (ckpt_dir / "epoch_002.pt").exists()
    final_state = torch.load(ckpt_dir / "final.pt", map_location="cpu", weights_only=False)
    assert "optimizer" not in final_state and "rng" not in final_state
    assert "encoder" in final_state and "predictor" in final_state


def test_evaluate_split_collect_adversarial_and_per_clip():
    tiny_model, masks_for, _, val_ds = build_tiny_vjepa(UPSTREAM)
    targets = precompute_clean_targets(tiny_model, val_ds, "cpu")
    adv_list: list[torch.Tensor] = []
    res = evaluate_split(
        tiny_model,
        val_ds,
        targets,
        masks_for,
        method="primary",
        steps=2,
        restarts=1,
        attack_masks=2,
        scoring_masks=2,
        epsilon_255=4.0,
        step_size_255=1.0,
        base_seed=20261020,
        device="cpu",
        autocast_dtype=None,
        collect_adversarial=adv_list,
        return_per_clip=True,
    )
    assert len(adv_list) == len(val_ds)
    for idx, adv in enumerate(adv_list):
        clean = val_ds.clip(idx)
        assert adv.shape == clean.shape and adv.device.type == "cpu"
        assert (adv - clean).abs().max() <= (4.0 / 255.0) + 1e-6
    assert len(res["per_clip"]) == len(val_ds)
    assert sum(row["clean_loss"] for row in res["per_clip"]) / len(val_ds) == pytest.approx(res["clean_loss"])
    assert sum(row["adversarial_loss"] for row in res["per_clip"]) / len(val_ds) == pytest.approx(res["adversarial_loss"])


def test_evaluate_checkpoint_on_split_reuses_primary_adversarial():
    tiny_model, masks_for, train_ds, val_ds = build_tiny_vjepa(UPSTREAM)
    targets = precompute_clean_targets(tiny_model, val_ds, "cpu")
    eval_cfg = {
        "primary_attack": {"steps": 2, "restarts": 1, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
        "final_diagnostics": {
            "convergence_attack": {"steps": 3, "restarts": 1, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
            "fgsm": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
            "random": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
            "epsilon_sweep_255": [0, 1, 2, 4, 8],
            "embedding_distance_pgd": {"steps": 2, "restarts": 1, "epsilon_255": 4, "step_size_255": 1, "metric": "l2"},
            "linear_probe": {"ridge_lambda": 1.0, "direct_attack_steps": 2, "direct_attack_restarts": 1, "epsilon_255": 4, "step_size_255": 1},
        },
    }
    base_res = evaluate_checkpoint_on_split(
        tiny_model,
        train_ds,
        val_ds,
        targets,
        masks_for,
        eval_cfg,
        base_seed=20261020,
        device="cpu",
        autocast_dtype=None,
        include_convergence=False,
        include_eps_sweep=False,
    )
    assert "per_clip" in base_res["primary"]
    assert "fgsm" in base_res["diagnostics"] and "linear_probe" in base_res["diagnostics"]
    assert "convergence" not in base_res["diagnostics"]
    assert "epsilon_sweep" not in base_res["diagnostics"]

    full_res = evaluate_checkpoint_on_split(
        tiny_model,
        train_ds,
        val_ds,
        targets,
        masks_for,
        eval_cfg,
        base_seed=20261020,
        device="cpu",
        autocast_dtype=None,
        include_convergence=True,
        include_eps_sweep=True,
    )
    assert "convergence" in full_res["diagnostics"]
    assert len(full_res["diagnostics"]["epsilon_sweep"]) == 5


def test_evaluate_test_cli_tiny_smoke_and_resume(tmp_path):
    tiny_model, _, _, _ = build_tiny_vjepa(UPSTREAM, seed=0)
    custom_ckpt = tmp_path / "custom_best.pt"
    torch.save(
        {
            "epoch": 2,
            "step": 4,
            "condition": "adversarial-finetune",
            "seed": 11,
            "target_sha256": state_digest(tiny_model.target_encoder),
            "encoder": tiny_model.encoder.state_dict(),
            "predictor": tiny_model.predictor.state_dict(),
        },
        custom_ckpt,
    )
    # Also exercise load_finetuned_weights directly
    meta = load_finetuned_weights(copy.deepcopy(tiny_model), custom_ckpt)
    assert meta["epoch"] == 2 and meta["seed"] == 11

    out_dir = tmp_path / "eval"
    rep_dir = tmp_path / "report"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/evaluate_test.py"),
        "--tiny-smoke",
        "--device",
        "cpu",
        "--precision",
        "float32",
        "--checkpoint",
        f"pretrained_copy={custom_ckpt}",
        "--convergence-labels",
        "pretrained_copy",
        "--output-dir",
        str(out_dir),
        "--report-dir",
        str(rep_dir),
    ]
    proc1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[EVAL] pretrained_copy" in proc1.stdout
    assert (out_dir / "test_summary.json").is_file()
    assert (out_dir / "per_checkpoint/pretrained_copy.json").is_file()
    assert (rep_dir / "test_summary.csv").is_file()
    assert (rep_dir / "test_summary.md").is_file()

    proc2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[SKIP] pretrained_copy" in proc2.stdout


def test_evaluate_test_cli_requires_allow_test_gate():
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_test.py"),
            "--eval-panel",
            "test",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--allow-test" in proc.stderr


def test_staged_panel_gate_blocks_confirmation_and_test_by_default(tmp_path):
    manifests = ROOT / "data/manifests/ucf101-staged-20x5-v1"
    with pytest.raises(ValueError, match="confirmation"):
        InMemoryClipDataset.from_staged(ROOT, manifests, tmp_path, "confirmation_validation")
    with pytest.raises(ValueError, match="test"):
        InMemoryClipDataset.from_staged(ROOT, manifests, tmp_path, "test")
