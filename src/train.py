from __future__ import annotations

"""training entry for gesture net"""

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import (
    GestureDataset,
    build_samples,
    compute_class_weights,
    filter_samples_by_clip,
    load_split_file,
    save_split_file,
    split_samples_by_clip,
)
from model import GestureNet
from utils import (
    AverageMeter,
    compute_detection_stats,
    compute_segmentation_stats,
    set_seed,
    segmentation_loss,
)


def parse_args() -> argparse.Namespace:
    """parse command line arguments"""

    parser = argparse.ArgumentParser(description="Train GestureNet")
    parser.add_argument("--data_root", type=str, required=True, help="Path to full_data")
    parser.add_argument("--input_mode", type=str, default="rgbd", choices=["rgb", "depth", "rgbd"])
    parser.add_argument("--image_size", type=int, nargs=2, default=(240, 320))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_file", type=str, default="splits.json")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cls_weight", type=float, default=1.0)
    parser.add_argument("--seg_weight", type=float, default=1.0)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument(
        "--weights_dir",
        type=str,
        default="weights",
        help="Directory to save checkpoints (best.pt/last.pt).",
    )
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
        default="gt",
        choices=["gt", "pred"],
        help="When cls_mode=mask_guided, use GT masks or predicted masks for guiding classification during training.",
    )
    return parser.parse_args()


def build_loaders(
    data_root: str,
    input_mode: str,
    image_size: Tuple[int, int],
    val_ratio: float,
    seed: int,
    split_file: str,
    batch_size: int,
    num_workers: int,
):
    """create train and val dataloaders"""

    samples = build_samples(data_root, input_mode)
    split_path = Path(split_file)
    if split_path.exists():
        split = load_split_file(split_path)
        train_samples = filter_samples_by_clip(samples, split["train_clip_ids"])
        val_samples = filter_samples_by_clip(samples, split["val_clip_ids"])
    else:
        train_samples, val_samples = split_samples_by_clip(samples, val_ratio, seed)
        save_split_file(split_path, train_samples, val_samples)

    train_dataset = GestureDataset(
        train_samples, image_size=image_size, input_mode=input_mode, augment=True
    )
    val_dataset = GestureDataset(
        val_samples, image_size=image_size, input_mode=input_mode, augment=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, train_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cls_mode: str,
    cls_mask_source: str,
):
    """compute validation metrics"""

    model.eval()
    loss_meter = AverageMeter()
    seg_iou_meter = AverageMeter()
    seg_dice_meter = AverageMeter()
    det_iou_meter = AverageMeter()
    det_acc_meter = AverageMeter()
    correct_cls = 0
    total_cls = 0

    with torch.no_grad():
        for images, masks, labels in loader:
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)

            if cls_mode == "mask_guided" and cls_mask_source == "gt":
                outputs = model(images, cls_mask=masks)
            else:
                outputs = model(images)
            mask_logits = outputs["mask_logits"]
            class_logits = outputs["class_logits"]

            loss = segmentation_loss(mask_logits, masks)
            loss_meter.update(loss.item(), images.size(0))

            pred_masks = (torch.sigmoid(mask_logits) > 0.5).float()
            seg_iou, seg_dice = compute_segmentation_stats(pred_masks, masks)
            seg_iou_meter.update(seg_iou, images.size(0))
            seg_dice_meter.update(seg_dice, images.size(0))

            det_iou, det_acc = compute_detection_stats(pred_masks, masks)
            det_iou_meter.update(det_iou, images.size(0))
            det_acc_meter.update(det_acc, images.size(0))

            preds = class_logits.argmax(dim=1)
            correct_cls += (preds == labels).sum().item()
            total_cls += labels.size(0)

    return {
        "val_loss": loss_meter.avg,
        "seg_iou": seg_iou_meter.avg,
        "seg_dice": seg_dice_meter.avg,
        "det_iou": det_iou_meter.avg,
        "det_acc": det_acc_meter.avg,
        "cls_acc": correct_cls / max(1, total_cls),
    }


def main() -> None:
    """run training and save best and last checkpoints"""

    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, train_samples = build_loaders(
        args.data_root,
        args.input_mode,
        tuple(args.image_size),
        args.val_ratio,
        args.seed,
        args.split_file,
        args.batch_size,
        args.num_workers,
    )

    in_channels = 3 if args.input_mode == "rgb" else 1 if args.input_mode == "depth" else 4
    model = GestureNet(
        in_channels=in_channels,
        base_channels=args.base_channels,
        cls_mode=args.cls_mode,
    ).to(device)

    class_weights = compute_class_weights(train_samples).to(device)
    cls_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    best_score = -1.0
    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = weights_dir / "train_log.json"
    train_log = {"epoch": [], "train_loss": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        cls_loss_meter = AverageMeter()
        seg_loss_meter = AverageMeter()

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, masks, labels in progress:
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                if args.cls_mode == "mask_guided" and args.cls_mask_source == "gt":
                    outputs = model(images, cls_mask=masks)
                else:
                    outputs = model(images)
                mask_logits = outputs["mask_logits"]
                class_logits = outputs["class_logits"]
                seg_loss = segmentation_loss(mask_logits, masks)
                cls_loss = cls_loss_fn(class_logits, labels)
                loss = args.seg_weight * seg_loss + args.cls_weight * cls_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), images.size(0))
            cls_loss_meter.update(cls_loss.item(), images.size(0))
            seg_loss_meter.update(seg_loss.item(), images.size(0))
            progress.set_postfix(
                loss=loss_meter.avg, seg=seg_loss_meter.avg, cls=cls_loss_meter.avg
            )

        scheduler.step()

        metrics = evaluate(model, val_loader, device, args.cls_mode, args.cls_mask_source)
        score = metrics["seg_dice"] + metrics["cls_acc"]
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), weights_dir / "best.pt")
        torch.save(model.state_dict(), weights_dir / "last.pt")

        # log train loss
        train_log["epoch"].append(epoch)
        train_log["train_loss"].append(loss_meter.avg)
        train_log_path.write_text(json.dumps(train_log, indent=2))

        print(
            f"Epoch {epoch}: val_loss={metrics['val_loss']:.4f}, "
            f"seg_dice={metrics['seg_dice']:.4f}, "
            f"cls_acc={metrics['cls_acc']:.4f}, "
            f"det_acc={metrics['det_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
