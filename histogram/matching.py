import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.exposure import match_histograms


def classic_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Standard histogram matching: map src intensities to match ref's CDF."""
    return match_histograms(src, ref).astype(np.uint8)


def improved_match(
    src: np.ndarray,
    ref: np.ndarray,
    sigma: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Histogram matching against a Gaussian-smoothed version of the reference
    histogram, which avoids harsh spikes in the output.

    Returns
    -------
    result        : matched image (uint8)
    smoothed_hist : the smoothed histogram used as target (raw counts, float)
    """
    ref_hist, _ = np.histogram(ref.flatten(), bins=256, range=[0, 256])

    smoothed_hist = gaussian_filter1d(ref_hist.astype(float), sigma=sigma)
    smoothed_hist = np.clip(smoothed_hist, 0, None)

    total_pixels = src.shape[0] * src.shape[1]
    pixel_counts = (smoothed_hist / smoothed_hist.sum() * total_pixels).astype(int)
    pixel_counts[-1] += total_pixels - pixel_counts.sum()

    synthetic_pixels = np.repeat(np.arange(256), pixel_counts)
    np.random.shuffle(synthetic_pixels)
    synthetic_ref = synthetic_pixels.reshape(src.shape).astype(np.uint8)

    result = match_histograms(src, synthetic_ref).astype(np.uint8)
    return result, smoothed_hist
