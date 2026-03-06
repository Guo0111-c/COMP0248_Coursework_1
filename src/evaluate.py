from __future__ import annotations

"""evaluation entry for gesture net"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import (
    GESTURE_CLASSES,
    GestureDataset,
    build_samples,
    filter_samples_by_clip,
    load_split_file,
    save_split_file,
    split_samples_by_clip,
)
from model import GestureNet
from utils import (
    compute_detection_stats,
    compute_segmentation_stats,
    classification_metrics,
    mask_to_bbox,
    overlay_masks_and_boxes,
    prepare_visual_image,
    save_confusion_matrix,
    save_json,
    update_confusion_matrix,
)


def parse_args() -> argparse.Namespace:
    """parse command line arguments"""

    parser = argparse.ArgumentParser(description="Evaluate GestureNet")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--input_mode", type=str, default="rgbd", choices=["rgb", "depth", "rgbd"])
    parser.add_argument("--image_size", type=int, nargs=2, default=(240, 320))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_file", type=str, default="splits.json")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--num_visuals", type=int, default=30)
    parser.add_argument(
        "--cls_mode",
        type=str,
        default="global",
        choices=["global", "mask_guided"],
        help="Classification mode: global pooling baseline or mask-guided pooling.",
    )
    parser.add_argument(
        "--cls_mask_source",
        type=str,
        default="pred",
        choices=["gt", "pred"],
        help="When cls_mode=mask_guided, use GT masks or predicted masks for guiding classification during evaluation.",
    )
    return parser.parse_args()


def build_loader(
    data_root: str,
    input_mode: str,
    image_size: Tuple[int, int],
    split: str,
    val_ratio: float,
    seed: int,
    split_file: str,
    batch_size: int,
    num_workers: int,
):
    """build a dataloader for a given split"""

    samples = build_samples(data_root, input_mode)
    split_path = Path(split_file)

    if split == "all":
        target_samples = samples
    else:
        if split_path.exists():
            split_data = load_split_file(split_path)
            if split == "train":
                target_samples = filter_samples_by_clip(samples, split_data["train_clip_ids"])
            else:
                target_samples = filter_samples_by_clip(samples, split_data["val_clip_ids"])
        else:
            train_samples, val_samples = split_samples_by_clip(samples, val_ratio, seed)
            save_split_file(split_path, train_samples, val_samples)
            target_samples = train_samples if split == "train" else val_samples

    dataset = GestureDataset(
        target_samples,
        image_size=image_size,
        input_mode=input_mode,
        augment=False,
        return_meta=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def main() -> None:
    """run evaluation and save metrics and visuals"""

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = build_loader(
        args.data_root,
        args.input_mode,
        tuple(args.image_size),
        args.split,
        args.val_ratio,
        args.seed,
        args.split_file,
        args.batch_size,
        args.num_workers,
    )

    in_channels = 3 if args.input_mode == "rgb" else 1 if args.input_mode == "depth" else 4
    model = GestureNet(in_channels=in_channels, cls_mode=args.cls_mode).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    output_dir = Path(args.output_dir)
    visuals_dir = output_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    confusion = np.zeros((len(GESTURE_CLASSES), len(GESTURE_CLASSES)), dtype=np.int64)
    seg_iou_total = 0.0
    seg_dice_total = 0.0
    det_iou_total = 0.0
    det_acc_total = 0.0
    count = 0
    saved = 0

    with torch.no_grad():
        for images, masks, labels, paths in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)

            if args.cls_mode == "mask_guided" and args.cls_mask_source == "gt":
                outputs = model(images, cls_mask=masks)
            else:
                outputs = model(images)
            mask_logits = outputs["mask_logits"]
            class_logits = outputs["class_logits"]

            pred_masks = (torch.sigmoid(mask_logits) > 0.5).float()
            seg_iou, seg_dice = compute_segmentation_stats(pred_masks, masks)
            det_iou, det_acc = compute_detection_stats(pred_masks, masks)

            preds = class_logits.argmax(dim=1)
            update_confusion_matrix(confusion, preds.cpu().numpy(), labels.cpu().numpy())

            batch_size = images.size(0)
            seg_iou_total += seg_iou * batch_size
            seg_dice_total += seg_dice * batch_size
            det_iou_total += det_iou * batch_size
            det_acc_total += det_acc * batch_size
            count += batch_size

            if saved < args.num_visuals:
                for idx in range(batch_size):
                    if saved >= args.num_visuals:
                        break
                    image_np = prepare_visual_image(images[idx][:3])
                    gt_mask = masks[idx].squeeze(0).cpu().numpy()
                    pred_mask = pred_masks[idx].squeeze(0).cpu().numpy()

                    gt_box = mask_to_bbox(gt_mask)
                    pred_box = mask_to_bbox(pred_mask)
                    overlay = overlay_masks_and_boxes(image_np, gt_mask, pred_mask, gt_box, pred_box)
                    overlay.save(visuals_dir / f"overlay_{saved:03d}.png")
                    saved += 1

    metrics = {
        "seg_mean_iou": seg_iou_total / max(1, count),
        "seg_dice": seg_dice_total / max(1, count),
        "det_mean_iou": det_iou_total / max(1, count),
        "det_acc@0.5": det_acc_total / max(1, count),
    }

    cls_metrics = classification_metrics(confusion)
    metrics.update(cls_metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    save_confusion_matrix(output_dir / "confusion_matrix.csv", confusion)

    print("Evaluation metrics:")
    for key, value in metrics.items():
        if isinstance(value, (float, int, np.floating, np.integer)):
            print(f"{key}: {float(value):.4f}")
        else:
            print(f"{key}: {value}")
    print("Confusion matrix saved to", output_dir / "confusion_matrix.csv")


if __name__ == "__main__":
    main()
