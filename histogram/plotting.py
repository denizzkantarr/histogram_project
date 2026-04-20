import numpy as np
import matplotlib.pyplot as plt

from .utils import get_hist


def plot_comparison(
    src: np.ndarray,
    ref: np.ndarray,
    classic: np.ndarray,
    improved: np.ndarray,
    title: str,
    out_path: str,
) -> None:
    """2×4 grid: top row = images, bottom row = histograms."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f"{title} - Image and Histogram Comparison", fontsize=14)

    images = [src, ref, classic, improved]
    img_titles = ["Source Image", "Reference Image", "Classical Matching", "Improved Matching"]
    for ax, img, t in zip(axes[0], images, img_titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t)
        ax.axis("off")

    hists = [get_hist(img) for img in images]
    hist_titles = ["Source Hist.", "Reference Hist.", "Classical Hist.", "Improved Hist."]
    colors = ["blue", "green", "orange", "red"]
    for ax, h, t, c in zip(axes[1], hists, hist_titles, colors):
        ax.bar(range(256), h, color=c, alpha=0.7, width=1)
        ax.set_title(t)
        ax.set_xlim([0, 255])
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Pixel Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_smoothing(
    ref: np.ndarray,
    smoothed_hist: np.ndarray,
    title: str,
    out_path: str,
) -> None:
    """Side-by-side comparison of original vs. Gaussian-smoothed reference histogram."""
    total_pixels = ref.shape[0] * ref.shape[1]
    h_smoothed_scaled = smoothed_hist / smoothed_hist.sum() * total_pixels

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{title} - Effect of Gaussian Smoothing on Target Histogram", fontsize=13)

    axes[0].bar(range(256), get_hist(ref), color="green", alpha=0.7, width=1)
    axes[0].set_title("Original Reference Histogram")
    axes[0].set_xlabel("Intensity")
    axes[0].set_ylabel("Pixel Count")

    axes[1].bar(range(256), h_smoothed_scaled, color="purple", alpha=0.7, width=1)
    axes[1].set_title("Gaussian Smoothed Target Histogram (sigma=5)")
    axes[1].set_xlabel("Intensity")
    axes[1].set_ylabel("Pixel Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_cdf(
    src: np.ndarray,
    ref: np.ndarray,
    classic: np.ndarray,
    improved: np.ndarray,
    title: str,
    out_path: str,
) -> None:
    """Overlay CDFs for source, reference, and both matched outputs."""
    fig, ax = plt.subplots(figsize=(8, 5))

    images = [src, ref, classic, improved]
    labels = ["Source", "Reference", "Classical", "Improved"]
    colors = ["blue", "green", "orange", "red"]

    for img, label, color in zip(images, labels, colors):
        h = get_hist(img)
        cdf = np.cumsum(h) / h.sum()
        ax.plot(cdf, label=label, color=color)

    ax.set_title(f"{title} - CDF Comparison")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Cumulative Ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
