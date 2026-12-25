# Data

| Directory | Contents | Git policy |
| --- | --- | --- |
| `raw/` | Original UCF-101 archive (`UCF101.rar`) and annotations | Ignored |
| `processed/` | Deterministic decoded 16-frame 256×256 `.pt` clips | Ignored |
| `features/` | Clean frozen-target feature cache | Ignored |
| [`manifests/`](manifests/README.md) | Source-group-disjoint split manifests, checksums, and provenance | Tracked |

Use the [official UCF-101 source](https://www.crcv.ucf.edu/research/data-sets/ucf101/) and place `UCF101.rar` at `data/raw/UCF101.rar`. Decode deterministic clips with:

```bash
make prepare-data PANEL=exploration
make prepare-data PANEL=confirmation
make prepare-data PANEL=test
```

Follow [`docs/experimental_protocol.md`](../docs/experimental_protocol.md) and [`docs/setup.md`](../docs/setup.md) for data verification details. Machine-specific paths belong in ignored `configs/local.yaml`.
