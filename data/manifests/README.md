# Dataset Manifests

Two tracked, checksum-pinned UCF-101 split-1 manifest sets live here:

- **`ucf101-split1-v1/`** — Parent source-group-disjoint split (2,020 train / 505 validation / 505 test across 101 classes, manifest seed `20261016`). Verified at runtime during staged manifest replay.
- **`ucf101-staged-20x5-v1/`** — Production 20-class source-group-disjoint study split (100 train / 20 train monitor / 20 exploration validation / 20 confirmation validation / 60 held-out test, seed `20261020`).

Each CSV uses dataset-relative paths with columns:

```text
video_id,relative_path,class_id,source_group_id
```

`source_group_id` combines the class name and original UCF-101 video group so clips from the same source recording never cross splits. Do not modify tracked manifest CSVs or `metadata.json` files — `datasets/staged_files.py` verifies exact SHA-256 replay against [`configs/budget_study_plan.yaml`](../../configs/budget_study_plan.yaml) and [`report/checks/2026-10-20-staged-study-projection.json`](../../report/checks/2026-10-20-staged-study-projection.json).
