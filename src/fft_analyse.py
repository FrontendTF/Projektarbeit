"""
FFT Frequenzanalyse für Bilder die das Frequenzspektrum eines AI Bildes zeigen.
Sichtbare Muster sind meistens Kreuze oder Raster die echte Fotos nicht haben.

Welche Dateien verwendet werden:
    fft_analyse.py bild.jpg
    fft_analyse.py bild1.jpg bild2.jpg bild3.jpg   # der Vergleich nebeneinander
"""

import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def fft_spectrum(image_path: str) -> np.ndarray:
    """Bild laden, Graustufen, 2D-FFT, zentriertes Log-Spektrum zurueckgeben."""
    img = Image.open(image_path).convert("L")
    img_array = np.array(img, dtype=np.float64)

    # 2D FFT + Zentrierung (DC-Komponente in die Mitte)
    f_transform = np.fft.fft2(img_array)
    f_shifted = np.fft.fftshift(f_transform)

    # Log-Magnitude für bessere Sichtbarkeit
    magnitude = np.log1p(np.abs(f_shifted))
    return magnitude


def main():
    if len(sys.argv) < 2:
        print("Verwendung von fft_analyse.py bild1.jpg [bild2.jpg...usw]")
        sys.exit(1)

    paths = sys.argv[1:]
    n = len(paths)

    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10))

    # Bei nur einem Bild: axes zu 2D machen
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, path in enumerate(paths):
        # Originalbild
        img = Image.open(path)
        axes[0, i].imshow(img)
        axes[0, i].set_title(path.split("/")[-1], fontsize=10)
        axes[0, i].axis("off")

        # FFT Spektrum
        spectrum = fft_spectrum(path)
        axes[1, i].imshow(spectrum, cmap="viridis")
        axes[1, i].set_title("FFT Spektrum", fontsize=10)
        axes[1, i].axis("off")

    plt.suptitle("Frequenzanalyse - Original vs. FFT Spektrum", fontsize=14)
    plt.tight_layout()
    plt.savefig("fft_ergebnis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Gespeichert als fft_ergebnis.png")


if __name__ == "__main__":
    main()