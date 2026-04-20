import numpy as np


def get_hist(img: np.ndarray) -> np.ndarray:
    """Return a 256-bin intensity histogram for a grayscale image."""
    h, _ = np.histogram(img.flatten(), bins=256, range=[0, 256])
    return h
