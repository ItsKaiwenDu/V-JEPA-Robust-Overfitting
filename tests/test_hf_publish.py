"""Offline CPU unit tests for Hugging Face checkpoint export and publishing."""

from __future__ import annotations

import copy
from functools import partial
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.checkpointing import file_sha256
from models.hf_publish import (
    discover_runs,
    publish_to_hub,
    stage_hub_bundle,
)
from models.vjepa2 import FixedTargetVJEPA, load_finetuned_weights


@pytest.fixture
def tiny_model(upstream):
    torch.manual_seed(11)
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
        embed_dim=128,
        predictor_embed_dim=64,
        use_mask_tokens=True,
        num_mask_tokens=10,
        **common,
    )
    target = copy.deepcopy(encoder)
    return FixedTargetVJEPA(encoder, predictor, target)


def _create_synthetic_repo(root: Path, model: FixedTargetVJEPA, *, complete: bool = True, target_sha: str = "abc123") -> None:
    ckpt_dir = root / "checkpoints" / "adversarial-finetune" / "seed-0"
    run_dir = root / "runs" / "adversarial-finetune" / "seed-0"
    cfg_dir = root / "configs"
    fig_dir = root / "report" / "figures" / "exploration"
    for d in (ckpt_dir, run_dir, cfg_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Pretend upstream vitl.pt exists to make sure publisher excludes it.
    (root / "checkpoints" / "vitl.pt").write_bytes(b"unused-base-weights")

    # Mutate encoder/predictor copy slightly so loading changes weights measurably.
    enc_state = {k: v.clone() + 0.25 for k, v in model.encoder.state_dict().items()}
    pred_state = {k: v.clone() - 0.125 for k, v in model.predictor.state_dict().items()}
    torch.save(
        {
            "epoch": 10,
            "step": 130,
            "condition": "adversarial-finetune",
            "seed": 0,
            "target_sha256": target_sha,
            "best_epoch": 10,
            "best_val_adv_loss": 0.5914,
            "encoder": enc_state,
            "predictor": pred_state,
        },
        ckpt_dir / "best.pt",
    )
    (run_dir / "config_resolved.json").write_text(
        json.dumps(
            {
                "condition": "adversarial-finetune",
                "seed": 0,
                "settings": {"encoder_lr": 1e-5},
                "target_sha256": target_sha,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"epoch": 0, "val_primary": {"adversarial_loss": 0.6857}}) + "\n"
        + json.dumps({"epoch": 10, "val_primary": {"adversarial_loss": 0.5914}}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "condition": "adversarial-finetune",
                "seed": 0,
                "epochs_target": 10,
                "best_epoch": 10,
                "best_val_adv_loss": 0.5914,
                "final_val_adv_loss": 0.5914,
                "best_vs_final_gap": 0.0,
                "complete": complete,
                "target_sha256": target_sha,
                "final_diagnostics": {
                    "convergence": {"adversarial_loss": 0.6040},
                    "linear_probe": {"clean_val_accuracy": 0.85, "native_transfer_val_accuracy": 0.85},
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "experiment_v1.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (fig_dir / "training_curves.svg").write_text("<svg></svg>", encoding="utf-8")
    (fig_dir / "overfitting_gap.svg").write_text("<svg></svg>", encoding="utf-8")


def test_discover_runs_rejects_incomplete_and_mismatched_target(tmp_path: Path, tiny_model):
    _create_synthetic_repo(tmp_path, tiny_model, complete=False)
    with pytest.raises(ValueError, match="incomplete"):
        discover_runs(tmp_path)

    _create_synthetic_repo(tmp_path, tiny_model, complete=True, target_sha="abc123")
    summary_path = tmp_path / "runs" / "adversarial-finetune" / "seed-0" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["target_sha256"] = "different"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Target SHA-256 mismatch"):
        discover_runs(tmp_path)


def test_stage_bundle_and_load_finetuned_weights(tmp_path: Path, tiny_model):
    repo = tmp_path / "repo"
    stage = tmp_path / "stage"
    _create_synthetic_repo(repo, tiny_model)

    manifest = stage_hub_bundle(
        repo,
        stage,
        repo_id="alice/vjepa2-ucf101-robust-overfitting",
    )
    assert manifest["runs"] == ["adversarial-finetune/seed-0"]
    rel_paths = {item["path"] for item in manifest["files"]}
    assert "README.md" in rel_paths
    assert "configs/experiment_v1.yaml" in rel_paths
    assert "figures/exploration/training_curves.svg" in rel_paths
    assert "runs/adversarial-finetune/seed-0/best.pt" in rel_paths
    assert "runs/adversarial-finetune/seed-0/encoder.safetensors" in rel_paths
    assert "runs/adversarial-finetune/seed-0/predictor.safetensors" in rel_paths
    assert all("vitl.pt" not in p for p in rel_paths)

    # Verify SHA256SUMS.txt matches every staged file
    sums_lines = (stage / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_lines) == len(manifest["files"])
    for line in sums_lines:
        digest, rel = line.split("  ", 1)
        assert file_sha256(stage / rel) == digest

    # Verify Model Card YAML frontmatter & verified Stage 1 metrics table
    card = (stage / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: mit\n")
    assert "0.5914" in card
    assert "0.6040" in card
    assert "85% / 85%" in card

    # Load from safetensors directory and from best.pt onto fresh copies; target_encoder stays unchanged
    orig_target = {k: v.clone() for k, v in tiny_model.target_encoder.state_dict().items()}
    model_st = copy.deepcopy(tiny_model)
    model_pt = copy.deepcopy(tiny_model)

    run_stage_dir = stage / "runs" / "adversarial-finetune" / "seed-0"
    info_st = load_finetuned_weights(model_st, run_stage_dir, expected_target_sha256="abc123")
    info_pt = load_finetuned_weights(model_pt, run_stage_dir / "best.pt", expected_target_sha256="abc123")
    assert info_st["format"] == "safetensors"
    assert info_pt["format"] == "pt"

    for key, tensor in model_st.encoder.state_dict().items():
        assert torch.equal(tensor, model_pt.encoder.state_dict()[key])
    for key, tensor in model_st.predictor.state_dict().items():
        assert torch.equal(tensor, model_pt.predictor.state_dict()[key])
    for key, tensor in model_st.target_encoder.state_dict().items():
        assert torch.equal(tensor, orig_target[key])

    with pytest.raises(ValueError, match="Target encoder SHA-256 mismatch"):
        load_finetuned_weights(model_st, run_stage_dir, expected_target_sha256="wrong-hash")


class _StubHfApi:
    def __init__(self, username: str = "kaiwendu"):
        self.username = username
        self.calls: list[tuple[str, dict]] = []

    def whoami(self):
        self.calls.append(("whoami", {}))
        return {"name": self.username}

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))
        return SimpleNamespace(url=f"https://huggingface.co/{kwargs['repo_id']}")

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))
        return SimpleNamespace(commit_url=f"https://huggingface.co/{kwargs['repo_id']}/commit/abc")

    def update_repo_settings(self, **kwargs):
        self.calls.append(("update_repo_settings", kwargs))


def test_publish_to_hub_dry_run_and_mocked_upload(tmp_path: Path, tiny_model):
    repo = tmp_path / "repo"
    _create_synthetic_repo(repo, tiny_model)

    stub = _StubHfApi()
    dry = publish_to_hub(repo, dry_run=True, api=stub)
    assert dry["dry_run"] is True
    assert dry["repo_id"] == "local-preview/vjepa2-ucf101-robust-overfitting"
    assert stub.calls == []

    live = publish_to_hub(repo, private=False, api=stub)
    assert live["dry_run"] is False
    assert live["repo_id"] == "kaiwendu/vjepa2-ucf101-robust-overfitting"
    assert live["private"] is False
    assert live["repo_url"] == "https://huggingface.co/kaiwendu/vjepa2-ucf101-robust-overfitting"

    call_names = [name for name, _ in stub.calls]
    assert call_names == ["whoami", "create_repo", "upload_folder", "upload_folder", "update_repo_settings"]

    create_kwargs = stub.calls[1][1]
    assert create_kwargs["private"] is False
    assert create_kwargs["exist_ok"] is True

    run_upload = stub.calls[2][1]
    assert run_upload["path_in_repo"] == "runs/adversarial-finetune/seed-0"
    assert run_upload["commit_message"].startswith("Commit: Upload ")
    assert len(run_upload["commit_message"]) < 70
    assert "1. " in run_upload["commit_description"]

    root_upload = stub.calls[3][1]
    assert root_upload["ignore_patterns"] == ["runs/**"]
    assert root_upload["commit_message"].startswith("Commit: ")
    assert len(root_upload["commit_message"]) < 70
    assert "1. " in root_upload["commit_description"]

    vis_kwargs = stub.calls[4][1]
    assert vis_kwargs["private"] is False


def test_stage_bundle_exports_final_checkpoint_and_dedup_note(tmp_path: Path, tiny_model):
    repo = tmp_path / "repo"
    stage = tmp_path / "stage"
    _create_synthetic_repo(repo, tiny_model)

    # Create a Stage 2 run with identical best and final weights (e.g. clean/seed-33)
    ckpt_dir = repo / "checkpoints" / "clean-finetune" / "seed-33"
    run_dir = repo / "runs" / "clean-finetune" / "seed-33"
    ckpt_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    payload = {
        "epoch": 30,
        "step": 390,
        "condition": "clean-finetune",
        "seed": 33,
        "target_sha256": "abc123",
        "best_epoch": 30,
        "best_val_adv_loss": 0.6530,
        "encoder": {k: v.clone() for k, v in tiny_model.encoder.state_dict().items()},
        "predictor": {k: v.clone() for k, v in tiny_model.predictor.state_dict().items()},
    }
    torch.save(payload, ckpt_dir / "best.pt")
    torch.save(payload, ckpt_dir / "final.pt")
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"condition": "clean-finetune", "seed": 33, "settings": {"encoder_lr": 1e-5}, "target_sha256": "abc123"}),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"epoch": 0, "val_primary": {"adversarial_loss": 0.6798}}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "condition": "clean-finetune",
                "seed": 33,
                "epochs_target": 30,
                "best_epoch": 30,
                "best_val_adv_loss": 0.6530,
                "final_val_adv_loss": 0.6530,
                "best_vs_final_gap": 0.0,
                "complete": True,
                "target_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )

    manifest = stage_hub_bundle(
        repo,
        stage,
        repo_id="alice/vjepa2-ucf101-robust-overfitting",
    )
    rel_paths = {item["path"] for item in manifest["files"]}
    assert "runs/clean-finetune/seed-33/best.pt" in rel_paths
    assert "runs/clean-finetune/seed-33/final.pt" in rel_paths
    assert "runs/clean-finetune/seed-33/encoder.safetensors" in rel_paths
    assert "runs/clean-finetune/seed-33/final/encoder.safetensors" in rel_paths
    assert "runs/clean-finetune/seed-33/final/predictor.safetensors" in rel_paths

    card = (stage / "README.md").read_text(encoding="utf-8")
    assert "Stage 2 Confirmation Results" in card
    assert "Deduplication note:" in card
    assert "`clean-finetune/seed-33` (epoch 30)" in card

    # Verify loading directly from final/ subdirectory works
    m_final = copy.deepcopy(tiny_model)
    info = load_finetuned_weights(
        m_final,
        stage / "runs" / "clean-finetune" / "seed-33" / "final",
        expected_target_sha256="abc123",
    )
    assert info["format"] == "safetensors"
