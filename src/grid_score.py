"""
Gitter-Score: Er misst ob ein Bild ein unsichtbares 8-Pixel-Muster hat.

SD 1.5 erstellt Bilder intern in 64x64 und vergrößert sie am Ende um den Faktor 8
auf 512x512. Dabei bleibt ein feines Muster zurück, das sich alle 8 Pixel wiederholt.
Im FFT-Spektrum sieht man das als helle Punkte im Abstand von 64 Pixeln (512 / 8).

Der Score vergleicht jeden dieser Punkte mit seiner Umgebung:
0 = kein Muster, über 0 = Muster vorhanden.

Kontrolle: Muster bei 7 Pixel. Dieses Muster erzeugt kein Modell und dort sollte der Score
bei allen Klassen um 0 liegen.

Punkte ganz am Rand werden ausgelassen, weil dort die Umgebung (9x9 Pixel)
nicht mehr vollständig ins Bild passt.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


#spec Spektrum eines Bildes, period = erwartete Pixel Periode (8 oder 7 Pixel)

RADIUS = 4  # Umgebung: 4 Pixel in jede Richtung zB. links + rechts insg. 9px mit Mittelpunkt

def grid_score(spec: np.ndarray, period: int = 8) -> float:
    """Wie stark stechen die Gitterpunkte aus ihrer Umgebung heraus? (0 = gar nicht)"""
    groesse = spec.shape[0]      # 512 
    mitte = groesse // 2         # 256
    schritt = groesse / period   # 64 bei Periode 8

    # Abstände von der Mitte für P8: -192, -128, -64, 0, 64, 128, 192
    abstaende = []
    for k in range(-(period // 2), period // 2 + 1):
        abstand = round(k * schritt)
        if abs(abstand) < mitte - RADIUS:   # Rand weglassen
            abstaende.append(abstand)

    werte = []
    for abstand_zeile in abstaende:
        for abstand_spalte in abstaende:
            if abstand_zeile == 0 or abstand_spalte == 0:
                continue  # Mitte auslassen(Mittelwert/ausgangspunkt)

            # Position des Gitterpunkts
            zeile = mitte + abstand_zeile
            spalte = mitte + abstand_spalte

            # Quadrat um den Punkt
            oben = zeile - RADIUS
            unten = zeile + RADIUS
            links = spalte - RADIUS
            rechts = spalte + RADIUS
            umgebung = spec[oben:unten + 1, links:rechts + 1]  # +1, weil das Ende nicht mitzählt 

            punkt = spec[zeile, spalte]
            werte.append(punkt - np.median(umgebung))

    return float(np.median(werte))


def save_boxplot(scores_p8: dict, scores_p7: dict, out_dir: str):
    """Zeichnet für jede Klasse eine Box: links Pixel Periode 8, rechts Periode 7 zur Kontrolle."""
    klassen = list(scores_p8)
    fig, (links, rechts) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)

    links.boxplot([scores_p8[k] for k in klassen], tick_labels=klassen)
    links.set_title("Periode 8 (erwartet)")
    links.set_ylabel("Gitter-Score")

    rechts.boxplot([scores_p7[k] for k in klassen], tick_labels=klassen)
    rechts.set_title("Periode 7 zur Kontrolle")

    for ax in (links, rechts):
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

    plt.suptitle("Gitter Score pro Bild")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "grid_scores_boxplot.png"), dpi=150, bbox_inches="tight")
    plt.close()

    for k in klassen:
        print(f"  {k:11s} Median p8 = {np.median(scores_p8[k]):+.3f}, p7 = {np.median(scores_p7[k]):+.3f}")