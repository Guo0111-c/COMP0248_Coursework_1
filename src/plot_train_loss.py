#!/usr/bin/env python3
"""plot training loss curve from saved train_log.json with polished styling"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d


def parse_args() -> argparse.Namespace:
    """parse command line arguments"""
    parser = argparse.ArgumentParser(description="Plot training loss curve")
    parser.add_argument("--log_path", type=str, required=True, help="Path to train_log.json")
    parser.add_argument("--output_dir", type=str, default="figures", help="Output directory")
    parser.add_argument("--smooth_sigma", type=float, default=1.5, help="Gaussian smoothing sigma")
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI")
    return parser.parse_args()


def load_log(log_path: str) -> dict:
    """load training log json"""
    data = json.loads(Path(log_path).read_text())
    if not {"epoch", "train_loss"}.issubset(data.keys()):
        raise ValueError("train_log.json must contain 'epoch' and 'train_loss' keys")
    return data


def apply_style() -> None:
    """apply consistent matplotlib style for publication"""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
    })


def smooth_curve(y: np.ndarray, sigma: float) -> np.ndarray:
    """apply gaussian smoothing to curve"""
    return gaussian_filter1d(y, sigma=sigma, mode="nearest")


def annotate_best_epoch(ax, epochs: np.ndarray, losses: np.ndarray, smoothed: np.ndarray) -> None:
    """annotate the best epoch with lowest smoothed loss"""
    best_idx = np.argmin(smoothed)
    best_epoch = epochs[best_idx]
    best_loss = smoothed[best_idx]
    ax.scatter(
        best_epoch,
        best_loss,
        color="red",
        zorder=5,
        s=60,
        label=f"Best: Epoch {best_epoch}",
    )
    ax.annotate(
        f"{best_loss:.4f}",
        xy=(best_epoch, best_loss),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=10,
        color="red",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", lw=0.5, alpha=0.8),
    )


def save_fig(fig, output_dir: str, name: str, dpi: int) -> None:
    """save figure in multiple formats"""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for fmt in ["png", "pdf", "svg"]:
        fig.savefig(out_path / f"{name}.{fmt}", dpi=dpi, bbox_inches="tight")
    print(f"Saved figures to {out_path}")


def main() -> None:
    """main plotting function"""
    args = parse_args()
    data = load_log(args.log_path)
    epochs = np.array(data["epoch"])
    losses = np.array(data["train_loss"])
    
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # raw curve
    ax.plot(epochs, losses, alpha=0.3, color="steelblue", linewidth=1, label="Raw")
    
    # smoothed curve
    smoothed = smooth_curve(losses, args.smooth_sigma)
    ax.plot(epochs, smoothed, color="steelblue", linewidth=2.5, label="Smoothed")
    
    # annotate best
    annotate_best_epoch(ax, epochs, losses, smoothed)
    
    # styling
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss Curve")
    ax.legend(loc="upper right")
    ax.set_ylim(bottom=0)
    
    # add subtle grid
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    save_fig(fig, args.output_dir, "train_loss_curve", args.dpi)
    plt.show()


if __name__ == "__main__":
    main()
