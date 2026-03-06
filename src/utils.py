from __future__ import annotations

"""metrics losses and visualization helpers"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw


@dataclass
class AverageMeter:
    """running average tracker"""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        """add n samples of value to the meter"""

        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        """return the current average"""

        if self.count == 0:
            return 0.0
        return self.total / self.count


def set_seed(seed: int) -> None:
    """set python numpy and torch rng seeds"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """compute mean dice over batch"""

    pred = pred.reshape(pred.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    intersection = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2 * intersection + eps) / (denom + eps)
    return dice.mean()


def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """dice loss as 1 - dice"""

    return 1.0 - dice_coefficient(pred, target)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """bce with logits plus dice loss"""

    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    d_loss = dice_loss(probs, target)
    return bce + d_loss


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """convert a binary mask to a tight bounding box"""

    if mask.max() <= 0:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return int(x1), int(y1), int(x2), int(y2)


def bbox_iou(box_a: Optional[Tuple[int, int, int, int]], box_b: Optional[Tuple[int, int, int, int]]) -> float:
    """compute iou between two boxes"""

    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1 + 1)
    inter_h = max(0, inter_y2 - inter_y1 + 1)
    inter_area = inter_w * inter_h
    area_a = (ax2 - ax1 + 1) * (ay2 - ay1 + 1)
    area_b = (bx2 - bx1 + 1) * (by2 - by1 + 1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def compute_segmentation_stats(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> Tuple[float, float]:
    """compute mean iou and dice for masks"""

    pred_mask = pred_mask.float()
    gt_mask = gt_mask.float()
    intersection = (pred_mask * gt_mask).sum(dim=[1, 2, 3])
    union = pred_mask.sum(dim=[1, 2, 3]) + gt_mask.sum(dim=[1, 2, 3]) - intersection
    iou = (intersection / (union + 1e-6)).mean().item()
    dice = dice_coefficient(pred_mask, gt_mask).item()
    return iou, dice


def compute_detection_stats(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> Tuple[float, float]:
    """derive boxes from masks and compute iou and acc@0.5"""

    pred_np = pred_mask.squeeze(1).cpu().numpy()
    gt_np = gt_mask.squeeze(1).cpu().numpy()
    ious = []
    correct = 0
    for pred_item, gt_item in zip(pred_np, gt_np):
        pred_box = mask_to_bbox(pred_item)
        gt_box = mask_to_bbox(gt_item)
        iou = bbox_iou(pred_box, gt_box)
        ious.append(iou)
        if iou >= 0.5:
            correct += 1
    mean_iou = float(np.mean(ious)) if ious else 0.0
    acc = correct / max(1, len(ious))
    return mean_iou, acc


def update_confusion_matrix(confusion: np.ndarray, preds: np.ndarray, labels: np.ndarray) -> None:
    """in place update of confusion matrix"""

    for pred, label in zip(preds, labels):
        confusion[label, pred] += 1


def classification_metrics(confusion: np.ndarray) -> Dict[str, float]:
    """compute accuracy macro f1 and per class scores from confusion"""

    num_classes = confusion.shape[0]
    tp = np.diag(confusion)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp + 1e-6)
    recall = np.divide(tp, tp + fn + 1e-6)
    f1 = np.divide(2 * precision * recall, precision + recall + 1e-6)
    macro_f1 = float(np.mean(f1))
    accuracy = float(tp.sum() / max(1, confusion.sum()))
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
    }


def save_json(path: str | Path, payload: Dict) -> None:
    """save a dict as json"""

    Path(path).write_text(json.dumps(payload, indent=2))


def save_confusion_matrix(path: str | Path, confusion: np.ndarray) -> None:
    """save confusion matrix as csv"""

    np.savetxt(path, confusion, fmt="%d", delimiter=",")


def prepare_visual_image(image: torch.Tensor) -> np.ndarray:
    """convert a tensor image to uint8 h w c"""

    image = image.detach().cpu()
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    image = image.permute(1, 2, 0).numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image


def overlay_masks_and_boxes(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_box: Optional[Tuple[int, int, int, int]],
    pred_box: Optional[Tuple[int, int, int, int]],
) -> Image.Image:
    """draw gt and predicted masks and boxes on the rgb image"""

    overlay = image.copy().astype(np.float32)
    gt_color = np.array([0, 255, 0], dtype=np.float32)
    pred_color = np.array([255, 0, 0], dtype=np.float32)
    alpha = 0.4

    if gt_mask is not None:
        gt = gt_mask.astype(bool)
        overlay[gt] = overlay[gt] * (1 - alpha) + gt_color * alpha
    if pred_mask is not None:
        pm = pred_mask.astype(bool)
        overlay[pm] = overlay[pm] * (1 - alpha) + pred_color * alpha

    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(overlay_img)
    if gt_box is not None:
        draw.rectangle(gt_box, outline=(0, 255, 0), width=2)
    if pred_box is not None:
        draw.rectangle(pred_box, outline=(255, 0, 0), width=2)
    return overlay_img
