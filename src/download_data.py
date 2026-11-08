from datasets import load_dataset
import os

# Config 
MAX_IMAGES = 20  # für ersten Test
os.makedirs("data/sd15", exist_ok=True)
os.makedirs("data/midjourney", exist_ok=True)

# Stable Diffusion 1.5 (TIGAS) 
ds_sd = load_dataset("H1merka/TIGAS_dataset", split="train", streaming=True)
for i, sample in enumerate(ds_sd):
    if i >= MAX_IMAGES:
        break
    img = sample["image"]  # PIL Image
    img.save(f"data/sd15/{i:04d}.png")

# Midjourney V5/V6
ds_mj = load_dataset("ehristoforu/midjourney-images", split="train", streaming=True)
for i, sample in enumerate(ds_mj):
    if i >= MAX_IMAGES:
        break
    img = sample["image"]
    img.save(f"data/midjourney/{i:04d}.png")