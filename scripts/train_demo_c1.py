"""T20: kouluta C1-demomalli kaikilla 400 leikkeellä ja tallenna se demoa varten.

Ajo repon juuresta:
    python scripts/train_demo_c1.py [--data-dir data] [--yamnet-path POLKU]

Tarvitsee YAMNet-upotukset (`data/cache/yamnet_emb_sr16000.npy`, T09); jos niitä ei ole,
ne lasketaan (vaatii YAMNetin). Tallentaa `models/C1_demo.keras` ja `models/C1_demo_stats.npz`
(standardoinnin keskiarvo ja keskihajonta). Mallit jaetaan Drivessa, ei gitissä.
Toimii myös C1:n uudelleenkoulutusohjeena.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.data import load_metadata
from src.yamnet import build_yamnet_cache, c1_full_epochs, train_c1_full


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--yamnet-path", default=None, help="paikallinen YAMNet SavedModel (muuten hub.load)")
    args = parser.parse_args()

    df = load_metadata(args.data_dir)
    model_kw = {}
    if args.yamnet_path:
        import tensorflow as tf
        model_kw["model"] = tf.saved_model.load(args.yamnet_path)
    emb = build_yamnet_cache(df, Path(args.data_dir) / "cache", **model_kw)
    epochs = c1_full_epochs(ROOT / "results")
    model, mean, std = train_c1_full(df, emb, epochs)

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    model.save(out / "C1_demo.keras")
    np.savez(out / "C1_demo_stats.npz", mean=mean, std=std, epochs=epochs)
    print(f"Tallennettu {out / 'C1_demo.keras'} ja C1_demo_stats.npz ({len(df)} leikettä, {epochs} epookkia)")


if __name__ == "__main__":
    main()
