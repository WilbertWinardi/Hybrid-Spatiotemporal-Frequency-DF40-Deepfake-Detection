# External dependencies (F3Net / Xception)

`HybridDetector`'s frequency branch reuses the F3Net reference code
(Qian et al., ECCV 2020) and its Xception backbone. Two plain Python files
live in this directory and are imported as top-level modules:

```
external/
├── f3net.py        # `from xception import Xception`; defines F3Net, FAD_Head, Filter
└── xception.py     # defines Xception (features() returns a (B, 2048, h, w) map)
```

## Notes on the supplied files

- `xception.py` contains two helpers with hard-coded absolute paths from
  the original author's machine (`get_xception`,
  `return_pytorch04_xception`, both pointing at `/4T/shengming/...`).
  Nothing in this repository calls them, so they are inert.
- `f3net.py` also contains `LFS_Head`, `MixBlock` and the `Both`/`LFS`
  modes. They are unused by `HybridDetector` (it builds `mode="FAD"`), but
  `F3Net(...)` still constructs the full object and `HybridDetector` keeps
  only `FAD_head` and `FAD_xcep`. This is deliberate: constructing the
  unused classifier layers consumes the same global RNG draws as in the
  original notebook, which keeps weight initialization identical.

## Third-Party Implementations

### F3Net
- Repository: https://github.com/yyk-wew/F3Net
- Paper: Thinking in Frequency: Face Forgery Detection
  by Mining Frequency-Aware Clues (ECCV 2020)
- Author: yyk-wew
- License: No license file found.
- Usage: Research and experimental reference.

### Xception
- Original implementation:
  https://github.com/tstandley/Xception-PyTorch
- PyTorch adaptation:
  https://github.com/Cadene/pretrained-models.pytorch
- License: BSD 3-Clause (verify applicable source files).