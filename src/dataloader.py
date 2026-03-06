from __future__ import annotations

"""dataset and sample utilities for gesture training and evaluation"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, RandomResizedCrop
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode

GESTURE_CLASSES = [
    "call",
    "dislike",
    "like",
    "ok",
    "one",
    "palm",
    "peace",
    "rock",
    "stop",
    "three",
]
LABEL_TO_INDEX = {name: idx for idx, name in enumerate(GESTURE_CLASSES)}


@dataclass
class SampleItem:
    """single frame sample with paths and labels"""

    rgb_path: Path
    depth_path: Path
    mask_path: Path
    label: int
    clip_id: str


def _parse_gesture_name(folder_name: str) -> Optional[str]:
    """map a folder name to a known gesture label"""

    name = folder_name.strip().lower()
    if "_" in name:
        name = name.split("_")[-1]
    name = name.replace("-", "").replace(" ", "")
    if name in LABEL_TO_INDEX:
        return name
    return None


def build_samples(data_root: str | Path, input_mode: str) -> List[SampleItem]:
    """scan a dataset root and return a flat list of frame samples"""

    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {root}")

    samples: List[SampleItem] = []

    root_children = [p for p in root.iterdir() if p.is_dir()]
    root_is_gesture_layout = any(_parse_gesture_name(p.name) is not None for p in root_children)

    if root_is_gesture_layout:
        student_dirs = [root]
    else:
        student_dirs = sorted(p for p in root_children if p.is_dir())

    for student_dir in student_dirs:
        if student_dir != root and (student_dir.name.startswith(".") or student_dir.name.startswith("__")):
            continue
        gesture_parent = student_dir
        for gesture_dir in sorted(p for p in gesture_parent.iterdir() if p.is_dir()):
            gesture_name = _parse_gesture_name(gesture_dir.name)
            if gesture_name is None:
                continue
            label = LABEL_TO_INDEX[gesture_name]
            for clip_dir in sorted(p for p in gesture_dir.iterdir() if p.is_dir()):
                annotation_dir = clip_dir / "annotation"
                rgb_dir = clip_dir / "rgb"
                depth_dir = clip_dir / "depth"
                depth_raw_dir = clip_dir / "depth_raw"
                if not annotation_dir.exists():
                    continue
                student_name = student_dir.name if student_dir != root else "test"
                clip_id = f"{student_name}/{gesture_dir.name}/{clip_dir.name}"
                for mask_path in sorted(annotation_dir.glob("*.png")):
                    frame_name = mask_path.name
                    rgb_path = rgb_dir / frame_name

                    depth_png_path = depth_dir / frame_name
                    depth_npy_path = depth_raw_dir / frame_name.replace(".png", ".npy")
                    depth_path = depth_png_path if depth_png_path.exists() else depth_npy_path

                    if input_mode in {"rgb", "rgbd"} and not rgb_path.exists():
                        continue
                    if input_mode in {"depth", "rgbd"} and not depth_path.exists():
                        continue
                    if not mask_path.exists():
                        continue

                    samples.append(
                        SampleItem(
                            rgb_path=rgb_path,
                            depth_path=depth_path,
                            mask_path=mask_path,
                            label=label,
                            clip_id=clip_id,
                        )
                    )
    if not samples:
        raise RuntimeError(
            "No samples found. Check data_root points to full_data/ with student folders."
        )
    return samples


def split_samples_by_clip(
    samples: Iterable[SampleItem],
    val_ratio: float,
    seed: int,
) -> Tuple[List[SampleItem], List[SampleItem]]:
    """split samples by clip id to avoid frame leakage"""

    clip_ids = sorted({sample.clip_id for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(clip_ids)
    val_count = max(1, int(len(clip_ids) * val_ratio))
    val_set = set(clip_ids[:val_count])

    train_samples: List[SampleItem] = []
    val_samples: List[SampleItem] = []
    for sample in samples:
        if sample.clip_id in val_set:
            val_samples.append(sample)
        else:
            train_samples.append(sample)
    return train_samples, val_samples


def filter_samples_by_clip(
    samples: Iterable[SampleItem], clip_ids: Iterable[str]
) -> List[SampleItem]:
    """filter a list of samples by clip id"""

    clip_set = set(clip_ids)
    return [sample for sample in samples if sample.clip_id in clip_set]


def save_split_file(path: str | Path, train_samples: List[SampleItem], val_samples: List[SampleItem]) -> None:
    """save train and val clip ids to a json file"""

    payload = {
        "train_clip_ids": sorted({sample.clip_id for sample in train_samples}),
        "val_clip_ids": sorted({sample.clip_id for sample in val_samples}),
    }
    Path(path).write_text(json.dumps(payload, indent=2))


def load_split_file(path: str | Path) -> Dict[str, List[str]]:
    """load train and val clip ids from a json file"""

    payload = json.loads(Path(path).read_text())
    return {
        "train_clip_ids": payload.get("train_clip_ids", []),
        "val_clip_ids": payload.get("val_clip_ids", []),
    }


class GestureDataset(Dataset):
    """torch dataset that loads rgb depth and mask for one frame"""

    def __init__(
        self,
        samples: List[SampleItem],
        image_size: Tuple[int, int],
        input_mode: str = "rgbd",
        augment: bool = False,
        return_meta: bool = False,
    ) -> None:
        """store samples and configure transforms"""

        self.samples = samples
        self.image_size = image_size
        self.input_mode = input_mode
        self.augment = augment
        self.return_meta = return_meta
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)

    def __len__(self) -> int:
        """return dataset size"""

        return len(self.samples)

    def _apply_augmentations(
        self,
        rgb: Image.Image,
        depth: Image.Image,
        mask: Image.Image,
    ) -> Tuple[Image.Image, Image.Image, Image.Image]:
        """apply paired augmentations to rgb depth and mask"""

        if random.random() < 0.4:
            i, j, h, w = RandomResizedCrop.get_params(
                rgb, scale=(0.8, 1.0), ratio=(0.9, 1.1)
            )
            rgb = F.resized_crop(
                rgb,
                i,
                j,
                h,
                w,
                self.image_size,
                interpolation=InterpolationMode.BILINEAR,
            )
            depth = F.resized_crop(
                depth,
                i,
                j,
                h,
                w,
                self.image_size,
                interpolation=InterpolationMode.NEAREST,
            )
            mask = F.resized_crop(
                mask,
                i,
                j,
                h,
                w,
                self.image_size,
                interpolation=InterpolationMode.NEAREST,
            )
        if random.random() < 0.5:
            angle = random.uniform(-10, 10)
            rgb = F.rotate(rgb, angle, interpolation=InterpolationMode.BILINEAR)
            depth = F.rotate(depth, angle, interpolation=InterpolationMode.NEAREST)
            mask = F.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        if random.random() < 0.7:
            rgb = self.color_jitter(rgb)
        return rgb, depth, mask

    def __getitem__(self, idx: int):
        """load and return a single training sample"""

        sample = self.samples[idx]
        rgb_img = Image.open(sample.rgb_path).convert("RGB")
        if sample.depth_path.suffix.lower() == ".npy":
            depth_arr = np.load(sample.depth_path)
            depth = depth_arr.astype(np.float32)
            if float(np.nanmax(depth)) > 20.0:
                depth = depth * 0.001
            depth = np.clip(depth, 0.0, 2.0)
            depth_u8 = (depth / 2.0 * 255.0).astype(np.uint8)
            depth_img = Image.fromarray(depth_u8, mode="L")
        else:
            depth_img = Image.open(sample.depth_path).convert("L")
        mask_img = Image.open(sample.mask_path).convert("L")

        if self.augment:
            rgb_img, depth_img, mask_img = self._apply_augmentations(
                rgb_img, depth_img, mask_img
            )

        rgb_img = F.resize(rgb_img, self.image_size, interpolation=InterpolationMode.BILINEAR)
        depth_img = F.resize(depth_img, self.image_size, interpolation=InterpolationMode.NEAREST)
        mask_img = F.resize(mask_img, self.image_size, interpolation=InterpolationMode.NEAREST)

        rgb_tensor = F.to_tensor(rgb_img)
        depth_tensor = F.to_tensor(depth_img)
        mask_tensor = F.to_tensor(mask_img)
        mask_tensor = (mask_tensor > 0).float()

        if self.input_mode == "rgb":
            image_tensor = rgb_tensor
        elif self.input_mode == "depth":
            image_tensor = depth_tensor
        elif self.input_mode == "rgbd":
            image_tensor = torch.cat([rgb_tensor, depth_tensor], dim=0)
        else:
            raise ValueError(f"Unknown input_mode: {self.input_mode}")

        if self.return_meta:
            return image_tensor, mask_tensor, sample.label, str(sample.rgb_path)
        return image_tensor, mask_tensor, sample.label


def compute_class_weights(samples: List[SampleItem]) -> torch.Tensor:
    """compute inverse frequency class weights for cross entropy"""

    labels = [sample.label for sample in samples]
    counts = np.bincount(labels, minlength=len(GESTURE_CLASSES)).astype(np.float32)
    total = counts.sum()
    weights = total / (len(GESTURE_CLASSES) * np.maximum(counts, 1.0))
    return torch.from_numpy(weights)
