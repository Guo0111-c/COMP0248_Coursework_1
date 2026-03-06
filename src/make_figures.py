from __future__ import annotations

"""plotting utilities for report figures"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from dataloader import GESTURE_CLASSES


def parse_args() -> argparse.Namespace:
    """parse command line arguments"""

    p = argparse.ArgumentParser()
    p.add_argument("--results_dirs", type=str, nargs="*", default=None)
    p.add_argument("--out_dir", type=str, default="figures")
    return p.parse_args()


def _load_json(path: Path) -> Dict[str, Any]:
    """load a json file into a dict"""

    return json.loads(path.read_text())


def _safe_float(x: Any) -> float:
    """convert a value to float or nan"""

    if x is None:
        return float("nan")
    if isinstance(x, (int, float, np.floating, np.integer)):
        return float(x)
    return float("nan")


def _maybe_load_confusion(results_dir: Path) -> np.ndarray | None:
    """load confusion matrix if present"""

    p = results_dir / "confusion_matrix.csv"
    if not p.exists():
        return None
    return np.loadtxt(p, delimiter=",").astype(np.int64)


def _maybe_load_per_class_f1(metrics: Dict[str, Any], confusion: np.ndarray | None) -> List[float] | None:
    """get per class f1 from metrics or compute from confusion"""

    if "per_class_f1" in metrics:
        return [float(v) for v in metrics["per_class_f1"]]
    if confusion is None:
        return None
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0).astype(np.float64) - tp
    fn = confusion.sum(axis=1).astype(np.float64) - tp
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return [float(v) for v in f1]


def _pretty_name(results_dir_name: str) -> str:
    """map results folder name to a display name"""

    name = results_dir_name
    if name.startswith("results_"):
        name = name[len("results_") :]
    mapping = {
        "rgb_global": "RGB",
        "depth_global": "Depth",
        "rgbd_global": "RGB-D",
        "rgbd_maskguided": "RGB-D + Mask-guided",
    }
    return mapping.get(name, name)


def _apply_style() -> None:
    """set a reasonable matplotlib style if available"""

    for s in ["seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"]:
        try:
            import matplotlib.pyplot as plt

            plt.style.use(s)
            break
        except Exception:
            continue


def _save_fig(fig, path: Path) -> None:
    """save a matplotlib figure as an image file"""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")


def main() -> None:
    """generate confusion matrices and baseline plots"""

    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.results_dirs is None or len(args.results_dirs) == 0:
        results_dirs = sorted(
            p for p in Path(".").iterdir() if p.is_dir() and p.name.startswith("results")
        )
    else:
        results_dirs = [Path(p) for p in args.results_dirs]

    import matplotlib.pyplot as plt

    _apply_style()

    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    rows: List[Dict[str, Any]] = []

    for rd in results_dirs:
        metrics_path = rd / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = _load_json(metrics_path)
        confusion = _maybe_load_confusion(rd)
        per_class_f1 = _maybe_load_per_class_f1(metrics, confusion)

        pretty = _pretty_name(rd.name)

        rows.append(
            {
                "name": pretty,
                "seg_dice": _safe_float(metrics.get("seg_dice")),
                "seg_mean_iou": _safe_float(metrics.get("seg_mean_iou")),
                "det_acc@0.5": _safe_float(metrics.get("det_acc@0.5")),
                "det_mean_iou": _safe_float(metrics.get("det_mean_iou")),
                "cls_accuracy": _safe_float(metrics.get("accuracy")),
                "cls_macro_f1": _safe_float(metrics.get("macro_f1")),
            }
        )

        if confusion is not None:
            cm = confusion.astype(np.float64)
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))

            for kind, mat, cmap, vmax in [
                ("raw", confusion, "Blues", None),
                ("norm", cm_norm, "Blues", 1.0),
            ]:
                fig = plt.figure(figsize=(7.2, 6.6))
                ax = fig.add_subplot(111)
                im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax)
                ax.set_title(f"Confusion Matrix ({kind}): {pretty}")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Ground Truth")
                ax.set_xticks(np.arange(len(GESTURE_CLASSES)))
                ax.set_yticks(np.arange(len(GESTURE_CLASSES)))
                ax.set_xticklabels(GESTURE_CLASSES, rotation=35, ha="right")
                ax.set_yticklabels(GESTURE_CLASSES)

                if kind == "raw":
                    fmt = "{:d}"
                    annot = confusion
                else:
                    fmt = "{:.2f}"
                    annot = cm_norm

                for i in range(annot.shape[0]):
                    for j in range(annot.shape[1]):
                        val = annot[i, j]
                        txt = fmt.format(int(val) if kind == "raw" else float(val))
                        color = "white" if (float(mat[i, j]) > (0.5 if kind == "norm" else (mat.max() * 0.6))) else "black"
                        ax.text(j, i, txt, ha="center", va="center", fontsize=6, color=color)

                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.tight_layout()
                _save_fig(fig, out_dir / f"confusion_{rd.name}_{kind}.png")
                _save_fig(fig, out_dir / f"confusion_{rd.name}_{kind}.pdf")
                plt.close(fig)

        if per_class_f1 is not None:
            fig = plt.figure(figsize=(11.5, 4.2))
            ax = fig.add_subplot(111)
            xs = np.arange(len(per_class_f1))
            colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(per_class_f1)))
            bars = ax.bar(xs, per_class_f1, color=colors, edgecolor="#222222", linewidth=0.3)
            ax.set_ylim(0.0, 1.0)
            ax.set_title(f"Per-class F1: {pretty}")
            ax.set_xlabel("Gesture")
            ax.set_ylabel("F1")
            ax.set_xticks(xs)
            ax.set_xticklabels(GESTURE_CLASSES, rotation=30, ha="right")
            ax.grid(True, axis="y", alpha=0.35)
            for b, v in zip(bars, per_class_f1):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    float(v) + 0.01,
                    f"{float(v):.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            fig.tight_layout()
            _save_fig(fig, out_dir / f"per_class_f1_{rd.name}.png")
            _save_fig(fig, out_dir / f"per_class_f1_{rd.name}.pdf")
            plt.close(fig)

    if rows:
        rows = sorted(rows, key=lambda r: ["RGB", "Depth", "RGB-D", "RGB-D + Mask-guided"].index(r["name"]) if r["name"] in {"RGB", "Depth", "RGB-D", "RGB-D + Mask-guided"} else 999)
        names = [r["name"] for r in rows]
        metrics_keys = [
            ("seg_dice", "Segmentation Dice"),
            ("det_acc@0.5", "Detection Acc@0.5"),
            ("cls_accuracy", "Classification Acc"),
            ("cls_macro_f1", "Classification Macro-F1"),
        ]

        fig = plt.figure(figsize=(12.5, 7.4))
        axes = [fig.add_subplot(2, 2, i + 1) for i in range(4)]
        for ax, (key, title) in zip(axes, metrics_keys):
            vals = [r[key] for r in rows]
            xs = np.arange(len(vals))
            colors = (palette * 10)[: len(vals)]
            bars = ax.bar(xs, vals, color=colors, edgecolor="#222222", linewidth=0.3)
            ax.set_xticks(xs)
            ax.set_xticklabels(names, rotation=0)
            ax.set_title(title)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, axis="y", alpha=0.35)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    float(v) + 0.01,
                    f"{float(v):.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        fig.suptitle("Baseline vs Proposed Method (Validation)", fontsize=14, y=1.02)
        fig.tight_layout()
        _save_fig(fig, out_dir / "baseline_comparison.png")
        _save_fig(fig, out_dir / "baseline_comparison.pdf")
        plt.close(fig)

        fig = plt.figure(figsize=(10.8, 2.6))
        ax = fig.add_subplot(111)
        ax.axis("off")
        header = ["Method", "Seg Dice", "Det Acc@0.5", "Cls Acc", "Macro-F1"]
        table_rows = []
        for r in rows:
            table_rows.append(
                [
                    r["name"],
                    f"{r['seg_dice']:.3f}",
                    f"{r['det_acc@0.5']:.3f}",
                    f"{r['cls_accuracy']:.3f}",
                    f"{r['cls_macro_f1']:.3f}",
                ]
            )
        tbl = ax.table(cellText=table_rows, colLabels=header, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 1.4)
        fig.tight_layout()
        _save_fig(fig, out_dir / "baseline_table.png")
        _save_fig(fig, out_dir / "baseline_table.pdf")
        plt.close(fig)

        csv_path = out_dir / "summary.csv"
        header = ["name", "seg_dice", "seg_mean_iou", "det_acc@0.5", "det_mean_iou", "cls_accuracy", "cls_macro_f1"]
        lines = [",".join(header)]
        for r in rows:
            lines.append(",".join(str(r[h]) for h in header))
        csv_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
