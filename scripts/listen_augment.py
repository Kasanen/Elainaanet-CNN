"""Kuuntele augmentaatioita: tallentaa wav-tiedostot kansioon data/aug_audio/ (ei gitissä).

Käyttö: python scripts/listen_augment.py [tiedosto.wav] [--out data/aug_audio] [--strong]

Augmentaatiot tehdään aaltomuodolle (src/augment.py), joten tulos on oikeaa ääntä eikä
spektrogrammista palautettua. Jokainen augmentaatio pakotetaan päälle erikseen (p=1).
`--strong` käyttää rajoja, joissa ero kuuluu varmasti (vain kuuntelua varten).
"""

import argparse
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from src.augment import AUG_CONFIG, SEED, augment_wave
from src.data import SAMPLE_RATE, load_wave

STRONG = {
    "time_shift": {"max_shift_s": 1.0},
    "gain": {"db_range": (-12, -12)},
    "noise": {"snr_db_range": (0, 0)},
    "time_stretch": {"rate_range": (0.7, 0.7)},
    "pitch_shift": {"semitone_range": (-4, -4)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="4-159426-A-9.wav", help="ESC-50-leikkeen nimi")
    ap.add_argument("--out", default="data/aug_audio")
    ap.add_argument("--strong", action="store_true")
    a = ap.parse_args()

    y = load_wave(f"data/ESC-50/audio/{a.file}")
    rng = np.random.default_rng(SEED)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "alkuperainen.wav", y, SAMPLE_RATE)
    for name in STRONG:
        cfg = deepcopy(AUG_CONFIG)
        cfg[name]["p"] = 1.0
        if a.strong:
            cfg[name].update(STRONG[name])
        sf.write(out / f"{name}.wav", augment_wave(y, SAMPLE_RATE, rng, cfg, {name}), SAMPLE_RATE)
    sf.write(out / "kaikki.wav", augment_wave(y, SAMPLE_RATE, rng), SAMPLE_RATE)
    print("Tallennettu", sorted(p.name for p in out.glob("*.wav")), "->", out.resolve())


if __name__ == "__main__":
    main()
