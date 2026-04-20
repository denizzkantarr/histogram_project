import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from skimage.exposure import match_histograms

# ── YARDIMCI FONKSİYONLAR ─────────────────────────────────────────
def get_hist(img):
    h, _ = np.histogram(img.flatten(), bins=256, range=[0, 256])
    return h

def improved_matching(src, ref):
    ref_hist, _ = np.histogram(ref.flatten(), bins=256, range=[0, 256])
    smoothed_hist = gaussian_filter1d(ref_hist.astype(float), sigma=5)
    smoothed_hist = np.clip(smoothed_hist, 0, None)
    total_pixels = src.shape[0] * src.shape[1]
    smoothed_hist_norm = smoothed_hist / smoothed_hist.sum()
    pixel_counts = (smoothed_hist_norm * total_pixels).astype(int)
    pixel_counts[-1] += total_pixels - pixel_counts.sum()
    synthetic_ref_pixels = np.repeat(np.arange(256), pixel_counts)
    np.random.shuffle(synthetic_ref_pixels)
    synthetic_ref = synthetic_ref_pixels.reshape(src.shape).astype(np.uint8)
    result = match_histograms(src, synthetic_ref)
    return result.astype(np.uint8), smoothed_hist

def run_experiment(src, ref, title, out_prefix):
    # Klasik matching
    classic = match_histograms(src, ref).astype(np.uint8)
    # Geliştirilmiş matching
    improved, smoothed_hist = improved_matching(src, ref)

    total_pixels = src.shape[0] * src.shape[1]

    # Histogramlar
    h_src      = get_hist(src)
    h_ref      = get_hist(ref)
    h_classic  = get_hist(classic)
    h_improved = get_hist(improved)
    h_smoothed = smoothed_hist / smoothed_hist.sum() * total_pixels

    # Figure 1: Görüntü + Histogram karşılaştırması
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f'{title} - Image and Histogram Comparison', fontsize=14)

    imgs   = [src, ref, classic, improved]
    titles = ['Source Image', 'Reference Image', 'Classical Matching', 'Improved Matching']
    for i, (img, t) in enumerate(zip(imgs, titles)):
        axes[0, i].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[0, i].set_title(t)
        axes[0, i].axis('off')

    hists  = [h_src, h_ref, h_classic, h_improved]
    htitles = ['Source Hist.', 'Reference Hist.', 'Classical Hist.', 'Improved Hist.']
    colors  = ['blue', 'green', 'orange', 'red']
    for i, (h, t, c) in enumerate(zip(hists, htitles, colors)):
        axes[1, i].bar(range(256), h, color=c, alpha=0.7, width=1)
        axes[1, i].set_title(t)
        axes[1, i].set_xlim([0, 255])
        axes[1, i].set_xlabel('Intensity')
        axes[1, i].set_ylabel('Pixel Count')

    plt.tight_layout()
    plt.savefig(f'{out_prefix}_fig1_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Figure 2: Gaussian smoothing etkisi
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
    fig2.suptitle(f'{title} - Effect of Gaussian Smoothing on Target Histogram', fontsize=13)
    axes2[0].bar(range(256), h_ref, color='green', alpha=0.7, width=1)
    axes2[0].set_title('Original Reference Histogram')
    axes2[0].set_xlabel('Intensity')
    axes2[0].set_ylabel('Pixel Count')
    axes2[1].bar(range(256), h_smoothed, color='purple', alpha=0.7, width=1)
    axes2[1].set_title('Gaussian Smoothed Target Histogram (sigma=5)')
    axes2[1].set_xlabel('Intensity')
    axes2[1].set_ylabel('Pixel Count')
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_fig2_smoothing.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Figure 3: CDF karşılaştırması
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    for h, label, color in zip(
        [h_src, h_ref, h_classic, h_improved],
        ['Source', 'Reference', 'Classical', 'Improved'],
        ['blue', 'green', 'orange', 'red']
    ):
        cdf = np.cumsum(h) / np.sum(h)
        ax3.plot(cdf, label=label, color=color)
    ax3.set_title(f'{title} - CDF Comparison')
    ax3.set_xlabel('Intensity')
    ax3.set_ylabel('Cumulative Ratio')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_fig3_cdf.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"{title} - all figures saved!")

# ══════════════════════════════════════════════════════════════════
# EXPERIMENT 1: Synthetic Images
# ══════════════════════════════════════════════════════════════════
src1 = np.random.normal(60, 30, (256, 256)).clip(0, 255).astype(np.uint8)
ref1 = np.random.normal(128, 60, (256, 256)).clip(0, 255).astype(np.uint8)
run_experiment(src1, ref1, 'Experiment 1 - Synthetic Images', 'exp1_synthetic')

# ══════════════════════════════════════════════════════════════════
# EXPERIMENT 2: Standard Test Images (Cameraman + Coins)
# ══════════════════════════════════════════════════════════════════
src2 = cv2.imread('test_cameraman.png', cv2.IMREAD_GRAYSCALE)
ref2 = cv2.imread('test_coins.png',     cv2.IMREAD_GRAYSCALE)
# Aynı boyuta getir
ref2 = cv2.resize(ref2, (src2.shape[1], src2.shape[0]))
run_experiment(src2, ref2, 'Experiment 2 - Standard Test Images', 'exp2_test')

# ══════════════════════════════════════════════════════════════════
# EXPERIMENT 3: Real Image
# ══════════════════════════════════════════════════════════════════
real = cv2.imread('real_image.jpeg', cv2.IMREAD_GRAYSCALE)
if real is None:
    real = cv2.imread('real_image.jpg', cv2.IMREAD_GRAYSCALE)

# Karanlık versiyon oluştur (source), orijinal referans olacak
src3 = np.clip(real.astype(np.int32) - 60, 0, 255).astype(np.uint8)
ref3 = real.copy()
run_experiment(src3, ref3, 'Experiment 3 - Real Image', 'exp3_real')

print("\nAll experiments completed!")
