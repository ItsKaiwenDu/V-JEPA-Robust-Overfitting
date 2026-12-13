# Novelty Refresh — December 12, 2026 (Pre-Paper Submission Audit)

Before drafting `report/main.tex`, repeated arXiv, OpenReview, and conference-proceedings queries for `V-JEPA`, `V-JEPA 2`, `V-JEPA 2.1`, `JEPA`, `robust overfitting`, `adversarial training`, `adversarial fine-tuning`, and `masked latent prediction` (covering 2023–2026 publications). No exact public match was found combining:
1. Pixel-space $L_\infty$ PGD attacks directly against V-JEPA 2's native masked latent $L_1$ prediction objective (`target_encoder` fixed clean, updating `encoder` and `predictor` only),
2. Longitudinal multi-seed comparison across optimization regimes (`1e-5`/30 epochs vs. `5e-5`/50 epochs), and
3. Causal decomposition of validation/held-out adversarial loss into clean target-alignment drift versus the adversarial perturbation gap ($\Delta_{\text{adv}} - \Delta_{\text{clean}}$), corroborated by held-out linear-probe and embedding-sensitivity trajectories.

This remains a bounded web-search observation, not an exhaustive proof against concurrent or unpublished preprints.

## Closest Inspected Sources & Claim Boundaries

| Work | Focus | Exact Boundary vs. This Study |
| --- | --- | --- |
| Assran et al. (2025), *V-JEPA 2* (`arXiv:2506.09985`) | Self-supervised video masked latent prediction for understanding, prediction, and planning | Introduces the model and clean objective; does not study adversarial fine-tuning or robust overfitting |
| Bardes et al. (2024), *V-JEPA* (`arXiv:2404.08471`) | Video feature prediction under EMA target encoder | Predecessor architecture and masked latent prediction formulation; no adversarial fine-tuning analysis |
| Rice et al. (2020), *Overfitting in Adversarially Robust Deep Learning* (ICML) | Classic robust overfitting in supervised image classifiers | Establishes post-peak test degradation driven by widening adversarial error; our Stage 2/3 findings diverge under fixed-target latent prediction |
| Chhipa et al. (2025), *ASTrA* (ICLR) | Adaptive adversarial self-supervised contrastive learning and reported overfitting resilience | Studies contrastive image SSL with adaptive adversaries; does not evaluate V-JEPA 2 masked video prediction or clean-drift decomposition |
| Schlarmann et al. (2024), *Robust CLIP* (ICML) | Unsupervised adversarial fine-tuning of CLIP embeddings | Establishes unsupervised embedding robustness; targets image-text contrastive encoders rather than temporal masked latent predictors |
| Kim et al. (2020), *RoCL* (NeurIPS) | Instance-wise adversarial contrastive self-supervised learning | Early adversarial contrastive training baseline without masked prediction targets |
| Pulfer et al. (2025), *Task-Agnostic Attacks Against Vision Foundation Models* (CVPRW) | Representation attacks on frozen encoders including I-JEPA | Shows embedding vulnerability of JEPA encoders without longitudinal adversarial fine-tuning |
| Lu et al. (2025), *From Pretrain to Pain / TVA* (`arXiv:2511.07049`) | Task-agnostic temporal attacks on frozen video foundation models | Demonstrates transferable video-representation vulnerability without adapting the predictor/encoder or tracking training dynamics |
| Poisson Labs (2026), *Where V-JEPA 2.1's Dense Features Hold Up* (`poissonlabs.ai`) | Corruption/blur/frame-drop sweep on frozen V-JEPA 2.1; Part 2 (*Break*) learned adversary listed as future work | Still cites learned-adversary experiments as planned Part 2; frozen-evaluation corruption testing rather than adversarial fine-tuning dynamics |

## Literature Positioning in `report/main.tex`

- **Narrow, defensible claim:** We characterize the training dynamics, held-out failure mode, and downstream representation consequences of fixed-target adversarial fine-tuning in V-JEPA 2 ViT-L/16 across two optimization regimes and three confirmation seeds on group-disjoint UCF-101 splits.
- **No priority exaggeration:** Acknowledge prior adversarial SSL/fine-tuning (RoCL, Robust CLIP, ASTrA) and task-agnostic representation attacks (Pulfer et al., TVA) directly in Related Work, highlighting that our specific empirical finding—zero robust overfitting at `1e-5` and clean target-alignment drift masking improving adversarial invariance at `5e-5`—arises cleanly under masked latent prediction with a fixed clean teacher.
