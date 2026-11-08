"""
DCT Frequenzanalyse für Bilder
Zweite Analysemethode neben FFT, die vergleicht ob DCT andere/bessere
Frequenzartefakte in AI-generierten Bildern sichtbar macht.

Welche Dateien verwendet werden:
   dct_analyse.py bild.jpg
   dct_analyse.py bild1.jpg bild2.jpg bild3.jpg
"""

import sys
import numpy as np
from PIL import Image
from scipy.fft import dctn
import matplotlib.pyplot as plt


def dct_spectrum(image_path: str) -> np.ndarray:
    """Ablauf: Bild laden, Graustufen, 2D-DCT, Log-Spektrum zurueckgeben."""
    img = Image.open(image_path).convert("L")
    img_array = np.array(img, dtype=np.float64)

    # 2D DCT (Typ II, standard)  der DCT Alogorithmus zerlegt das Bild in Frequenzen
    dct_result = dctn(img_array, type=2, norm="ortho")

    # log1p() 
    # Log-Magnitude für bessere Sichtbarkeit (andere Darstellungsfomr der Daten um die Frequenzen darstellbar zu machen, dass alles in einem Bereich liegt)
    magnitude = np.log1p(np.abs(dct_result))
    return magnitude


def main():
    if len(sys.argv) < 2:
        print("Verwendung: python dct_analyse.py bild1.jpg [bild2.jpg ...]")
        sys.exit(1)

    paths = sys.argv[1:]
    n = len(paths)

    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10))

    if n == 1:
        axes = axes.reshape(2, 1)

    for i, path in enumerate(paths):
        img = Image.open(path)
        axes[0, i].imshow(img)
        axes[0, i].set_title(path.split("/")[-1], fontsize=10)
        axes[0, i].axis("off")

        spectrum = dct_spectrum(path)
        axes[1, i].imshow(spectrum, cmap="viridis")
        axes[1, i].set_title("DCT Spektrum", fontsize=10)
        axes[1, i].axis("off")

    plt.suptitle("Frequenzanalyse - Original vs. DCT Spektrum", fontsize=14)
    plt.tight_layout()
    plt.savefig("dct_ergebnis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Gespeichert als dct_ergebnis.png")


if __name__ == "__main__":
    main()