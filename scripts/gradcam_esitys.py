"""T23: Grad-CAM-kuva esitykseen (3 esimerkkiä, samat leikkeet kuin T19:ssä).

Ajo repon juuresta: python scripts/gradcam_esitys.py (vaatii models/A_fold1.keras ja data/).
Tallentaa report/kuvat/T19_gradcam_A_esitys.png.
"""
import sys
from pathlib import Path
ROOT = Path(r"C:\Users\miska\Desktop\Elainaanet-CNN"); sys.path.insert(0, str(ROOT))
import keras, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from src.data import ANIMAL_CLASSES, build_cache, fold_arrays, load_metadata, split
from src.gradcam import grad_cam

FI = {"insects": "hyönteiset", "sheep": "lammas"}
EX = [("1-17585-A-7.wav", 1), ("1-196660-A-8.wav", 1), ("1-75189-A-7.wav", 1)]
df = load_metadata(ROOT / "data"); cache = build_cache(df, ROOT / "data" / "cache")
pos = {f: i for i, f in enumerate(df["filename"])}
k = 1
xte = fold_arrays(df, k, cache)[2][0]; names = list(split(df, k)[2]["filename"])
model = keras.models.load_model(ROOT / "models" / f"A_fold{k}.keras")
fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for ax, (f, _) in zip(axes, EX):
    true = ANIMAL_CLASSES[int(df.loc[pos[f], "target"])]
    cam, cls, probs = grad_cam(model, xte[names.index(f)])
    pred = ANIMAL_CLASSES[cls]
    ax.imshow(cache[pos[f]], origin="lower", aspect="auto", cmap="gray_r")
    ax.imshow(cam, origin="lower", aspect="auto", cmap="inferno", alpha=0.5, vmin=0, vmax=1)
    verdict = "oikein" if pred == true else "väärin"
    ax.set_title(f"Oikea: {FI[true]}, ennuste: {FI[pred]} ({probs[cls]:.0%}), {verdict}", loc="left", fontsize=12, color="#191919")
    ax.set_yticks([]); ax.tick_params(colors="#666666", length=0)
    ax.set_ylabel("mel", color="#666666")
ticks = np.arange(0, 431, 86)
axes[-1].set_xticks(ticks, [f"{t * 512 / 44100:.0f} s" for t in ticks])
plt.tight_layout()
out = ROOT / "report" / "kuvat" / "T19_gradcam_A_esitys.png"
plt.savefig(out, dpi=150); print("tallennettu", out)
