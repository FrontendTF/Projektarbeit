from datasets import load_dataset
import csv
import os
import random
import shutil
import urllib.request
import zipfile
from huggingface_hub import HfApi, snapshot_download
from PIL import Image

# Config
DATA_DIR = "data"
CACHE_DIR = os.path.join(DATA_DIR, "_downloads")  # Rohdownloads (Zip, HF-Dateien)
MAX_IMAGES = 100
MIN_SIZE = 512  # min. für Center Crop in der Pipeline
SEED = 67  # gleiche Auswahl bei jedem Lauf

TIGAS_REPO = "H1merka/TIGAS_dataset"
TIGAS_SOURCES = {
    "sd15": "train/images/sd15_1/1_fake",          # Stable Diffusion 1.5
    "midjourney": "train/images/Midjourney/1_fake",  # Midjourney (V5, GenImage)
}

DIV2K_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
REAL_DIR = "real"

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")


def clear_images(out_dir: str):
    """Alte Bilder im Zielordner löschen (nur Bilddateien)."""
    os.makedirs(out_dir, exist_ok=True)
    for fname in os.listdir(out_dir):
        if fname.lower().endswith(IMAGE_EXT):
            os.remove(os.path.join(out_dir, fname))


def image_info(path: str) -> tuple[int, int, str]:
    with Image.open(path) as img:
        return img.size[0], img.size[1], img.format


def download_tigas(model: str, folder: str) -> list[dict]:
    """MAX_IMAGES Bilder zufällig (mit SEED) aus einem TIGAS-Ordner laden."""
    api = HfApi()
    files = sorted(
        f.path for f in api.list_repo_tree(TIGAS_REPO, path_in_repo=folder,
                                           repo_type="dataset")
        if f.path.lower().endswith(IMAGE_EXT)
    )
    print(f"{model}: {len(files)} Dateien in {folder}")

    selected = sorted(random.Random(SEED).sample(files, min(MAX_IMAGES, len(files))))

    # nur genau die ausgewählten Dateien laden, nicht den ganzen Ordner
    local_root = snapshot_download(TIGAS_REPO, repo_type="dataset",
                                   allow_patterns=selected,
                                   local_dir=os.path.join(CACHE_DIR, "tigas"))

    out_dir = os.path.join(DATA_DIR, model)
    clear_images(out_dir)
    rows = []
    for i, src in enumerate(selected):
        ext = os.path.splitext(src)[1].lower()
        dst = os.path.join(out_dir, f"{i:04d}{ext}")
        shutil.copyfile(os.path.join(local_root, src), dst)
        w, h, fmt = image_info(dst)
        rows.append({"klasse": model, "datei": os.path.basename(dst),
                     "quelle": f"{TIGAS_REPO}/{src}", "breite": w, "hoehe": h,
                     "format": fmt})
    return rows


def download_div2k() -> list[dict]:
    """DIV2K valid HR laden (ein Zip, ca. 450 MB) und MAX_IMAGES Bilder entpacken."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    zip_path = os.path.join(CACHE_DIR, "DIV2K_valid_HR.zip")
    if not os.path.exists(zip_path):
        print(f"{REAL_DIR}: lade {DIV2K_URL} ...")
        urllib.request.urlretrieve(DIV2K_URL, zip_path + ".part")
        os.replace(zip_path + ".part", zip_path)

    out_dir = os.path.join(DATA_DIR, REAL_DIR)
    clear_images(out_dir)
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".png"))
        print(f"{REAL_DIR}: {len(names)} Bilder im Zip")
        for i, name in enumerate(names[:MAX_IMAGES]):
            dst = os.path.join(out_dir, f"{i:04d}.png")
            with zf.open(name) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            w, h, fmt = image_info(dst)
            rows.append({"klasse": REAL_DIR, "datei": os.path.basename(dst),
                         "quelle": f"DIV2K_valid_HR/{os.path.basename(name)}",
                         "breite": w, "hoehe": h, "format": fmt})
    return rows


if __name__ == "__main__":
    rows = []
    for model, folder in TIGAS_SOURCES.items():
        rows += download_tigas(model, folder)
    rows += download_div2k()

    with open(os.path.join(DATA_DIR, "sources.csv"), "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for klasse in [*TIGAS_SOURCES, REAL_DIR]:
        r = [x for x in rows if x["klasse"] == klasse]
        small = sum(1 for x in r if min(x["breite"], x["hoehe"]) < MIN_SIZE)
        formats = sorted({x["format"] for x in r})
        print(f"{klasse}: {len(r)} Bilder, Formate {formats}, {small} kleiner als {MIN_SIZE}")
    print(f"Alle Quellen in {DATA_DIR}/sources.csv")
