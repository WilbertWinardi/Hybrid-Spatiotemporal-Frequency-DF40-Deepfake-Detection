"""Dataset loader for the DF40 deepfake benchmark.

DF40 ships its manipulation-method / domain / split partitioning as a
collection of JSON index files rather than a fixed directory layout, so
loading a given training or evaluation slice means scanning every JSON
file for keys matching a requested ``(domain, method, split)`` triple.
This module implements that lookup once behind a standard
``torch.utils.data.Dataset`` interface, so every model in the thesis's
comparative study reads data through the same code path.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DF40Dataset(Dataset):
    """Universal DF40 dataset supporting arbitrary domain/method/split combinations.

    Every sample exposes both a sampled frame sequence and its middle
    frame, so a single dataset instance can feed either a video-based
    branch (spatio-temporal models) or an image-based branch (frequency
    models) without re-reading anything from disk.

    Args:
        json_dir: Directory containing DF40's per-method JSON index files.
        image_root: Root directory that frame paths inside the JSON are
            relative to.
        configs: List of dicts of the form
            ``{"domain": ..., "method": ..., "split": ...}`` describing
            which JSON entries to include. Multiple configs are unioned.
        is_video: Retained for interface parity with single-modality
            baselines; ``HybridDetector`` always consumes both the frame
            sequence and the middle frame regardless of this flag.
        num_frames: Number of frames sampled per clip via
            `numpy.linspace`, which guarantees a fixed sequence length
            regardless of the source clip's raw frame count.
        image_size: Spatial resolution frames are resized to.
        transform: Optional custom `torchvision.transforms` pipeline. When
            omitted, a resize + normalize pipeline using ImageNet
            statistics is used, matching what the pretrained backbones
            expect.
        use_frequency: Reserved for frequency-domain models that require
            an additional FFT input channel; unused by the currently
            registered models but kept for downstream extensibility.
    """

    def __init__(
        self,
        json_dir: str,
        image_root: str,
        configs: Sequence[dict],
        is_video: bool = True,
        num_frames: int = 32,
        image_size: int = 224,
        transform: Optional[Callable] = None,
        use_frequency: bool = False,
    ) -> None:
        self.samples: List[dict] = []
        self.num_frames = num_frames
        self.is_video = is_video
        self.image_root = image_root
        self.use_frequency = use_frequency
        self.image_size = image_size

        self.transform = transform if transform else T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]
        if not json_files:
            raise FileNotFoundError(f"No JSON index files found in: {json_dir}")

        total_loaded = 0
        for cfg in configs:
            domain_filter = cfg["domain"].lower()
            method_filter = cfg["method"].lower()
            split = cfg["split"]
            count = 0

            for j_file in json_files:
                with open(os.path.join(json_dir, j_file), "r") as f:
                    content = json.load(f)

                for method_domain_key, classes in content.items():
                    key_lower = method_domain_key.lower()

                    # An entry must match both the requested domain and
                    # method. "none" is a wildcard for sources that carry
                    # no domain tag of their own (e.g. HeyGen, DeepFaceLab).
                    if domain_filter != "none" and domain_filter not in key_lower:
                        continue
                    if method_filter not in key_lower:
                        continue

                    for class_name, splits_data in classes.items():
                        if split not in splits_data:
                            continue
                        label = 0 if "real" in class_name.lower() else 1

                        for _vid_id, meta in splits_data[split].items():
                            paths = []
                            for p in meta.get("frames", []):
                                clean = p.replace("deepfakes_detection_datasets/", "")
                                # This JSON export nests Celeb-DF-v2's real
                                # frames under the FaceForensics++ tree;
                                # remap only for the CDF domain so FF real
                                # frames are left untouched.
                                if "id" in clean.lower() and domain_filter == "cdf":
                                    clean = clean.replace(
                                        "FaceForensics++", "Celeb-DF-v2/Celeb-real"
                                    )
                                paths.append(os.path.join(self.image_root, clean))

                            valid_paths = [p for p in paths if os.path.exists(p)]
                            if len(valid_paths) > 0:
                                self.samples.append(
                                    {
                                        "frames": valid_paths,
                                        "label": label,
                                        "method": method_filter,
                                        "domain": domain_filter,
                                    }
                                )
                                count += 1

            logger.info("[%s - %s - %s]: %d samples", domain_filter, method_filter, split, count)
            total_loaded += count

        logger.info("Total loaded: %d samples", total_loaded)
        if total_loaded == 0:
            logger.warning(
                "No samples were loaded. Check `image_root`/`json_dir` and the "
                "requested domain/method names."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_frame(self, path: str) -> torch.Tensor:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Frame not found: {path}")

        if os.path.getsize(path) == 0:
            raise ValueError(f"Corrupt file (0 bytes): {path}")

        img = Image.open(path).convert("RGB")

        # `img` comes from `.convert()`, a plain in-memory Image, so
        # `verify()` is a no-op here; corrupt files already fail during
        # `.convert()`. The reopen is kept to preserve the original
        # behavior exactly.
        img.verify()
        img = Image.open(path).convert("RGB")

        w, h = img.size
        if w < 10 or h < 10:
            raise ValueError(f"Image too small ({w}x{h}): {path}")

        return self.transform(img)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        item = self.samples[idx]
        paths = item["frames"]
        label = item["label"]

        # Video branch input for R(2+1)D: (3, T, H, W).
        indices = np.linspace(0, len(paths) - 1, self.num_frames, dtype=int)
        frames = [self._load_frame(paths[i]) for i in indices]
        video = torch.stack(frames).permute(1, 0, 2, 3)

        # Middle frame for the F3Net frequency branch: (3, H, W).
        mid_frame = self._load_frame(paths[len(paths) // 2])

        return video, mid_frame, label


def get_transforms(image_size: int = 224, augment: bool = True) -> Tuple[T.Compose, T.Compose]:
    train_transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform
