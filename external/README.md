# Upstream Source

This project builds on Meta's official [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) repository, pinned to commit `204698b45b3712590f06245fbfba32d3be539812`.

It is not vendored, committed, or configured as a submodule; fetch it separately into `external/vjepa2/` (gitignored):

```bash
git clone https://github.com/facebookresearch/vjepa2.git external/vjepa2
git -C external/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
```

The model adapter (`models/vjepa2.py`) verifies the pinned revision and rejects modified upstream model/training files.

Download the official V-JEPA 2 ViT-L/16 checkpoint advertised by Meta and store it at `checkpoints/vitl.pt` (`checkpoints/` is gitignored). Preserve upstream notices; our MIT license does not apply to upstream Meta code, weights, or UCF-101 data.
