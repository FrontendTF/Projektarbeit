"""
Pipeline Ablauf: Bilder laden, FFT + DCT anwenden, Ergebnisse speichern
Erwartet Bilder in data/{sd15, midjourney, gpt_image2, real}/
Ergebnisse landen in output/
Sichtbar fürs Repo(Betreuer) und späteren Vergleich Ergebnisse in Branch: Result-F1
"""

import os
import numpy as np
from PIL import Image
from scipy.fft import dctn
import matplotlib.pyplot as plt

# Config (eventuell später auslagern wenn viel mehr Parameter vorhanden sind)
DATA_DIR = "data"
OUTPUT_DIR = "output"
IMAGE_SIZE = (512, 512)  # einheitliche Grösse fuer Vergleichbarkeit (nach Feedback eingearbeitet)
MODELS = ["sd15", "midjourney", "gpt_image2", "real"]

# Extract 
def load_images(model_dir: str, max_images: int = 20) -> list[tuple[str, np.ndarray]]:
    """Bilder auf einheitliche Größe 512x512 bringen"""
    path = os.path.join(DATA_DIR, model_dir)
    if not os.path.exists(path):
        print(f"  Ordner nicht gefunden: {path}")
        return []

    images = []
    for fname in sorted(os.listdir(path))[:max_images]:
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        filepath = os.path.join(path, fname)
        try:
            img = Image.open(filepath).convert("L").resize(IMAGE_SIZE)
            images.append((fname, np.array(img, dtype=np.float64)))
        except Exception as e:
            print(f"  Fehler bei {fname}: {e}")
    return images


# Transform
def apply_fft(img_array: np.ndarray) -> np.ndarray:
    """2D FFT, zentriert, Log-Magnitude."""
    f = np.fft.fft2(img_array)
    f_shifted = np.fft.fftshift(f)
    return np.log1p(np.abs(f_shifted))


def apply_dct(img_array: np.ndarray) -> np.ndarray:
    """2D DCT (Typ II), Log-Magnitude."""
    d = dctn(img_array, type=2, norm="ortho")
    return np.log1p(np.abs(d))


# Ergebnisse speichern
def save_single_comparison(model: str, fname: str, img: np.ndarray,
                           fft_spec: np.ndarray, dct_spec: np.ndarray):
    """Ein Bild: Original + FFT + DCT nebeneinander speichern."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(fft_spec, cmap="viridis")
    axes[1].set_title("FFT Spektrum")
    axes[1].axis("off")

    axes[2].imshow(dct_spec, cmap="viridis")
    axes[2].set_title("DCT Spektrum")
    axes[2].axis("off")

    plt.suptitle(f"{model} - {fname}")
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, model)
    os.makedirs(out_path, exist_ok=True)
    plt.savefig(os.path.join(out_path, f"{os.path.splitext(fname)[0]}.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def save_mean_spectrum(model: str, fft_spectra: list, dct_spectra: list):
    """Durchschnitts Spektrum über alle Bilder eines Modells."""
    if not fft_spectra:
        return

    mean_fft = np.mean(fft_spectra, axis=0)
    mean_dct = np.mean(dct_spectra, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(mean_fft, cmap="viridis")
    axes[0].set_title(f"FFT Mittelwert ({len(fft_spectra)} Bilder)")
    axes[0].axis("off")

    axes[1].imshow(mean_dct, cmap="viridis")
    axes[1].set_title(f"DCT Mittelwert ({len(dct_spectra)} Bilder)")
    axes[1].axis("off")

    plt.suptitle(f"{model}- Durchschnitts-Spektrum")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model}_mean.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


# Pipeline
def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for model in MODELS:
        print(f"\n=== {model} ===")
        images = load_images(model)

        if not images:
            print(f"  Keine Bilder gefunden, überspringe.")
            continue

        print(f"  {len(images)} Bilder geladen")

        fft_spectra = []
        dct_spectra = []

        for fname, img in images:
            fft_spec = apply_fft(img)
            dct_spec = apply_dct(img)

            fft_spectra.append(fft_spec)
            dct_spectra.append(dct_spec)

            save_single_comparison(model, fname, img, fft_spec, dct_spec)

        save_mean_spectrum(model, fft_spectra, dct_spectra)
        print(f"  Fertig. Einzelbilder + Mittelwert in output/{model}/")

    print(f"\nAlle Ergebnisse in {OUTPUT_DIR}/")


if __name__ == "__main__":
    run()