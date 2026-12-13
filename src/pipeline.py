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

import grid_score

# Config (eventuell später auslagern wenn viel mehr Parameter vorhanden sind)
DATA_DIR = "data"
OUTPUT_DIR = "output"
IMAGE_SIZE = (512, 512)  # einheitliche Grösse für Vergleichbarkeit (nach Feedback eingearbeitet) Crop statt Resize
MAX_IMAGES = 100 # Bilder pro Modell
N_EXAMPLES = 5 # Einzelvergleiche pro Modell

REFERENCE = "real"
MODELS = ["sd15", "midjourney", "gpt_image2", "real"]

# Extract 
def load_images(model_dir: str, max_images: int = MAX_IMAGES) -> list[tuple[str, np.ndarray]]:
    """Bilder, laden, Graustufen, CenterCrop auf Image Größe < 512 wird übersprungen"""
    path = os.path.join(DATA_DIR, model_dir)
    if not os.path.exists(path):
        print(f"  Ordner nicht gefunden: {path}")
        return []

    crop_w, crop_h = IMAGE_SIZE
    images = []
    skipped = 0
    for fname in sorted(os.listdir(path)):
        if len(images) >= max_images:
            break
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        filepath = os.path.join(path, fname)
        try:
            img = np.array(Image.open(filepath).convert("L"), dtype=np.float64)
            h, w = img.shape
            if h < crop_h or w < crop_w:
                skipped += 1
                continue
            top = (h-crop_h) // 2
            left = (w -crop_w) // 2
            images.append((fname, img[top:top + crop_h, left:left + crop_w]))
        except Exception as e:
            print(f"  Fehler bei {fname}: {e}")

    if skipped:
        print(f"  {skipped} Bilder kleiner als {crop_w} mal {crop_h}, übersprungen")

    return images

# Transform
# Hann Fenster einbinden für flüssigen Übergang(Nur bei fft nötig, Leck Effect)

WINDOW = np.outer(np.hanning(IMAGE_SIZE[1]), np.hanning(IMAGE_SIZE[0]))

def apply_fft(img_array: np.ndarray) -> np.ndarray:
    """2D FFT mit Hann Fensterübergang, zentriert, Log-Magnitude."""
    f = np.fft.fft2(img_array * WINDOW)
    f_shifted = np.fft.fftshift(f)
    return np.log1p(np.abs(f_shifted))


def apply_dct(img_array: np.ndarray) -> np.ndarray:
    """2D DCT (Typ II), Log-Magnitude und ohne Hann wegen Spiegelung"""
    d = dctn(img_array, type=2, norm="ortho")
    return np.log1p(np.abs(d))


# Ergebnisse speichern
def save_single_comparison(model: str, fname: str, img: np.ndarray,
                           fft_spec: np.ndarray, dct_spec: np.ndarray):
    """Ein Bild: Original + FFT + DCT nebeneinander speichern."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original mit Crop")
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


def save_mean_spectrum(model: str, mean_fft: np.ndarray, mean_dct: np.ndarray, n: int):
    """Durchschnitts Spektrum über alle Bilder eines Modells."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(mean_fft, cmap="viridis")
    axes[0].set_title(f"FFT Mittelwert ({n} Bilder)")
    axes[0].axis("off")

    axes[1].imshow(mean_dct, cmap="viridis")
    axes[1].set_title(f"DCT Mittelwert ({n} Bilder)")
    axes[1].axis("off")

    plt.suptitle(f"{model}- Durchschnitts-Spektrum")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model}_mean.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

def save_difference(model: str, means: dict):
    """Differenz Modell minus Referenz (echte Fotos).
    Rot = Die Frequenz beim Modell stärker als bei echten Fotos, Blau = schwächer"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, key, title in [(axes[0], "fft", "FFT"), (axes[1], "dct", "DCT")]:
        diff = means[model][key] - means[REFERENCE][key]
        limit = np.percentile(np.abs(diff), 99)  # symmetrische Skala, damit 0 = weiß
        im = ax.imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}: {model} - {REFERENCE}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)

    plt.suptitle(f"Differenzspektrum {model} vs. {REFERENCE}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model}_diff.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

# Pipeline
def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    means = {}
    scores = {}  # Gitter-Score pro Bild: {modell: {"p8": [...], "p7": [...]}}

    for model in MODELS:
        print(f"\n=== {model} ===")
        images = load_images(model)

        if not images:
            print(f"  Keine Bilder gefunden, überspringe.")
            continue

        print(f"  {len(images)} Bilder geladen")

        fft_spectra = []
        dct_spectra = []

        for i, (fname, img) in enumerate(images):
            fft_spec = apply_fft(img)
            dct_spec = apply_dct(img)

            fft_spectra.append(fft_spec)
            dct_spectra.append(dct_spec)
            s = scores.setdefault(model, {"p8": [], "p7": []})
            s["p8"].append(grid_score.grid_score(fft_spec, period=8))
            s["p7"].append(grid_score.grid_score(fft_spec, period=7))

            if i < N_EXAMPLES:
                save_single_comparison(model, fname, img, fft_spec, dct_spec)

        # Mittelwert einmal nach allen Bildern berechnen
        means[model] = {
            "fft": np.mean(fft_spectra, axis=0),
            "dct": np.mean(dct_spectra, axis=0),
            "n": len(images),
        }

        save_mean_spectrum(model, means[model]["fft"], means[model]["dct"], len(images))
        print(f"  Fertig. {min(N_EXAMPLES, len(images))} Beispiele + Mittelwert in {OUTPUT_DIR}/")

    # Differenzbilder: jedes Modell gegen echte Fotos (erst wenn alle Modelle durch sind)
    if REFERENCE in means:
        for model in means:
            if model != REFERENCE:
                save_difference(model, means)
                print(f"  Differenz {model} - {REFERENCE} gespeichert")
    else:
        print(f"\nKeine Referenzbilder ({REFERENCE}), Differenzbilder übersprungen.")

    # Gitter-Score: Boxplot pro Klasse
    print("\n=== Gitter-Score ===")
    grid_score.save_boxplot(scores, OUTPUT_DIR)

    print(f"\n Abgeschlossen, alle Ergebnisse in {OUTPUT_DIR}/")


if __name__ == "__main__":
    run()