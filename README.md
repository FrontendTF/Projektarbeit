# Frequenzbasierte Strukturerkennung in AI-generierten Bildern unterschiedlicher AI Modelle

## Starten

Voraussetzung: Python 3.12, ca. 1-1,5 GB freier Speicher für die Bilder.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src\download_data.py   # lädt je 100 Bilder: SD 1.5, Midjourney (TIGAS), echt (DIV2K)
python src\pipeline.py        # FFT/DCT, Mittelwerte, Differenzbilder, Gitter-Score
```

Beide Skripte im Projektordner starten. Die Bilder landen in `data/`, die Ergebnisse in `output/`.
Beide Ordner sind nicht im Repo, die Bilder werden also beim ersten Mal geladen.
