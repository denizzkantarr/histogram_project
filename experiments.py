import cv2
import numpy as np

from histogram import classic_match, improved_match, plot_comparison, plot_smoothing, plot_cdf


RESULTS_DIR = "results"
IMAGES_DIR  = "images"


def run_experiment(src: np.ndarray, ref: np.ndarray, title: str, out_prefix: str) -> None:
    classic = classic_match(src, ref)
    improved, smoothed_hist = improved_match(src, ref)

    plot_comparison(src, ref, classic, improved, title, f"{RESULTS_DIR}/{out_prefix}_fig1_comparison.png")
    plot_smoothing(ref, smoothed_hist, title,          f"{RESULTS_DIR}/{out_prefix}_fig2_smoothing.png")
    plot_cdf(src, ref, classic, improved, title,       f"{RESULTS_DIR}/{out_prefix}_fig3_cdf.png")

    print(f"{title} - all figures saved.")


def experiment_synthetic() -> None:
    src = np.random.normal(60,  30, (256, 256)).clip(0, 255).astype(np.uint8)
    ref = np.random.normal(128, 60, (256, 256)).clip(0, 255).astype(np.uint8)
    run_experiment(src, ref, "Experiment 1 - Synthetic Images", "exp1_synthetic")


def experiment_test_images() -> None:
    src = cv2.imread(f"{IMAGES_DIR}/test_cameraman.png", cv2.IMREAD_GRAYSCALE)
    ref = cv2.imread(f"{IMAGES_DIR}/test_coins.png",     cv2.IMREAD_GRAYSCALE)
    ref = cv2.resize(ref, (src.shape[1], src.shape[0]))
    run_experiment(src, ref, "Experiment 2 - Standard Test Images", "exp2_test")


def experiment_real_image() -> None:
    real = cv2.imread(f"{IMAGES_DIR}/real_image.jpeg", cv2.IMREAD_GRAYSCALE)
    if real is None:
        real = cv2.imread(f"{IMAGES_DIR}/real_image.jpg", cv2.IMREAD_GRAYSCALE)

    src = np.clip(real.astype(np.int32) - 60, 0, 255).astype(np.uint8)
    ref = real.copy()
    run_experiment(src, ref, "Experiment 3 - Real Image", "exp3_real")
