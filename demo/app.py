"""T20: Gradio-demo, joka tunnistaa eläimen äänestä mallilla C1 (paras malli, T18).

Ajo repon juuresta:
    python scripts/train_demo_c1.py      # kerran: models/C1_demo.keras + C1_demo_stats.npz
    python demo/app.py                   # avaa selaimessa http://127.0.0.1:7860

Ympäristömuuttuja YAMNET_PATH: paikallinen YAMNet SavedModel -kansio (muuten hub.load).
Ketju on sama kuin mallilla C1: 16 kHz:n aaltomuoto -> YAMNet -> max-pooling ->
standardointi -> lineaarinen luokitin. Logiikka on `src/yamnet.py`:ssä.
"""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import keras
import numpy as np

from src.data import ANIMAL_CLASSES
from src.yamnet import load_wave_16k, load_yamnet, predict_c1

FI = {"dog": "koira", "rooster": "kukko", "pig": "sika", "cow": "lehmä", "frog": "sammakko",
      "cat": "kissa", "hen": "kana", "insects": "hyönteiset", "sheep": "lammas", "crow": "varis"}

model = keras.models.load_model(ROOT / "models" / "C1_demo.keras")
stats = np.load(ROOT / "models" / "C1_demo_stats.npz")
if os.environ.get("YAMNET_PATH"):
    import tensorflow as tf
    yamnet = tf.saved_model.load(os.environ["YAMNET_PATH"])
else:
    yamnet = load_yamnet()


def classify(path):
    """Äänitiedosto -> {luokka: todennäköisyys}. Ääni lyhennetään tai täytetään 5 sekuntiin."""
    if path is None:
        return {}
    probs = predict_c1(model, stats["mean"], stats["std"], yamnet, load_wave_16k(path))
    return {f"{FI[c]} ({c})": float(p) for c, p in zip(ANIMAL_CLASSES, probs)}


examples_dir = ROOT / "data" / "ESC-50" / "audio"
examples = [[str(p)] for p in sorted(examples_dir.glob("*.wav"))[::40][:10]] if examples_dir.exists() else None

demo = gr.Interface(
    fn=classify,
    inputs=gr.Audio(sources=["upload", "microphone"], type="filepath", label="Eläimen ääni"),
    outputs=gr.Label(num_top_classes=10, label="Luokka"),
    title="Eläinäänten tunnistus (Ryhmä 2)",
    description=("Malli C1: YAMNet-upotukset ja lineaarinen luokitin. Tunnistaa vain ESC-50:n "
                 "10 eläinluokkaa; ääni lyhennetään tai täytetään 5 sekuntiin. Raportoitu tarkkuus "
                 "87,5 % ± 7,1 % (5 foldin testi, T15). Demomalli on koulutettu kaikilla 400 "
                 "leikkeellä, joten ESC-50:n esimerkit ovat sille opetusdataa."),
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
