"""Mallien vertailu valmiista tulostiedostoista (T18).

Lukee vain `results/{malli}_fold{k}.json`- ja `results/history/*.csv`-tiedostoja eikä
kouluta tai viritä mitään, joten datavuotoa ei voi syntyä. Kaikki mallit on ajettu samoilla
foldeilla (`split(df, k)`), joten vertailu tehdään parittain fold kerrallaan.

Funktiot: `load_results`, `summary_table`, `paired_diffs`, `per_class_f1`,
`pooled_confusion`, `load_history` ja `ablation_table` (T18) sekä
`predictions_table` ja `silence_ratio` (T19, virheanalyysi). Notebook:
`notebooks/T18_vertailu.ipynb`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.data import ANIMAL_CLASSES, split

MODELS = ["A", "B", "C1", "C2"]
FOLDS = [1, 2, 3, 4, 5]
ABLATIONS = ["none", "wave", "spec", "full"]   # T17: full = malli B
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"   # toimii mistä tahansa ajettuna


def load_results(name, results_dir=RESULTS_DIR):
    """Mallin `name` viisi tulostiedostoa yhdeksi DataFrameksi, rivi per foldi.

    Sarakkeet: fold, accuracy, macro_f1, params, train_seconds, y_true, y_pred (listat).
    FileNotFoundError, jos jokin foldi puuttuu: vertailu tehdään vain kokonaisilla malleilla.
    """
    rows = []
    for k in FOLDS:
        path = Path(results_dir) / f"{name}_fold{k}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: data[key] for key in
                     ("fold", "accuracy", "macro_f1", "params", "train_seconds", "y_true", "y_pred")})
    return pd.DataFrame(rows)


def summary_table(models=MODELS, results_dir=RESULTS_DIR):
    """Päätaulukko: tarkkuus ja makro-F1 (keskiarvo ja keskihajonta viiden foldin yli),
    parametrien määrä ja koulutusaika per foldi (keskiarvo, sekunteina).

    Keskihajonta on otoskeskihajonta (pandas, ddof=1), kuten `check_project.py`:ssä.
    Koulutusajat eivät ole vertailukelpoisia mallien välillä, jos ympäristöt eroavat (CPU/GPU).
    """
    rows = []
    for name in models:
        r = load_results(name, results_dir)
        rows.append({"malli": name,
                     "tarkkuus": r["accuracy"].mean(), "tarkkuus_kh": r["accuracy"].std(),
                     "makro_f1": r["macro_f1"].mean(), "makro_f1_kh": r["macro_f1"].std(),
                     "parametrit": int(r["params"].iloc[0]),
                     "koulutus_s": r["train_seconds"].mean()})
    return pd.DataFrame(rows).set_index("malli")


def paired_diffs(a, b, metric="accuracy", results_dir=RESULTS_DIR):
    """Mallin b ja a ero foldeittain (b − a), koska kaikki mallit käyttävät samoja foldeja.

    Palauttaa DataFramen (fold, a, b, ero). Viidellä foldilla tilastollista testiä ei tehdä:
    raportoidaan erot, niiden keskiarvo ja kuinka monella foldilla b on parempi.
    """
    ra, rb = load_results(a, results_dir), load_results(b, results_dir)
    out = pd.DataFrame({"fold": ra["fold"], a: ra[metric], b: rb[metric]})
    out["ero"] = out[b] - out[a]
    return out


def _pooled(name, results_dir=RESULTS_DIR):
    """Kaikkien viiden testifoldin y_true ja y_pred peräkkäin (400 leikettä)."""
    r = load_results(name, results_dir)
    return (np.concatenate(r["y_true"].tolist()), np.concatenate(r["y_pred"].tolist()))


def per_class_f1(models=MODELS, results_dir=RESULTS_DIR):
    """Luokkakohtainen F1 jokaiselle mallille kaikista 400 testileikkeestä.
    Rivit = luokat (`ANIMAL_CLASSES`), sarakkeet = mallit."""
    data = {}
    for name in models:
        y_true, y_pred = _pooled(name, results_dir)
        data[name] = f1_score(y_true, y_pred, labels=range(len(ANIMAL_CLASSES)), average=None)
    return pd.DataFrame(data, index=ANIMAL_CLASSES)


def pooled_confusion(name, results_dir=RESULTS_DIR):
    """Confusion matrix viiden testifoldin summana (rivit = oikea luokka, sarakkeet = ennuste).
    Jokaisella rivillä on 40 leikettä (8 per foldi)."""
    y_true, y_pred = _pooled(name, results_dir)
    return confusion_matrix(y_true, y_pred, labels=range(len(ANIMAL_CLASSES)))


def load_history(name, k, results_dir=RESULTS_DIR):
    """Ajon k oppimiskäyrä (CSVLogger). C2:lla vaiheet head ja ft peräkkäin, sarake `stage`.
    Sarake `epoch` numeroidaan alusta 1, 2, ... (C2:lla jatkuvasti vaiheiden yli)."""
    hist = Path(results_dir) / "history"
    if name == "C2":
        parts = []
        for stage in ("head", "ft"):
            h = pd.read_csv(hist / f"C2_fold{k}_{stage}.csv")
            h["stage"] = stage
            parts.append(h)
        h = pd.concat(parts, ignore_index=True)
    else:
        h = pd.read_csv(hist / f"{name}_fold{k}.csv")
        h["stage"] = "train"
    h["epoch"] = np.arange(1, len(h) + 1)
    return h


def ablation_table(results_dir=RESULTS_DIR):
    """T17:n ablaatio (malli B, augmentaatiot): tarkkuus ja makro-F1 keskiarvo ± kh."""
    rows = []
    for setting in ABLATIONS:
        r = load_results(f"ablation_{setting}", results_dir)
        rows.append({"asetus": setting,
                     "tarkkuus": r["accuracy"].mean(), "tarkkuus_kh": r["accuracy"].std(),
                     "makro_f1": r["macro_f1"].mean(), "makro_f1_kh": r["macro_f1"].std()})
    return pd.DataFrame(rows).set_index("asetus")


# --- T19: virheanalyysi -------------------------------------------------------------

def predictions_table(df, models=MODELS, results_dir=RESULTS_DIR):
    """Ennusteet leikkeittäin: rivi per (malli, testileike).

    Tulostiedoston `y_true`/`y_pred` ovat testifoldin rivien järjestyksessä, jonka
    `split(df, k)` palauttaa (kaikki mallit käyttävät sitä). Yhdistys tarkistetaan:
    ValueError, jos `y_true` ei vastaa metadatan luokkia. Sarakkeet: malli, fold,
    filename, src_file, target, oikea, ennuste_idx, ennuste, oikein.
    """
    rows = []
    for name in models:
        r = load_results(name, results_dir).set_index("fold")
        for k in FOLDS:
            test_df = split(df, k)[2]
            y_true, y_pred = r.loc[k, "y_true"], r.loc[k, "y_pred"]
            if list(test_df["target"]) != list(y_true):
                raise ValueError(f"{name} fold {k}: y_true ei vastaa split(df, k):n testifoldia")
            for (_, row), p in zip(test_df.iterrows(), y_pred):
                rows.append({"malli": name, "fold": k, "filename": row["filename"],
                             "src_file": row["src_file"], "target": row["target"],
                             "oikea": ANIMAL_CLASSES[row["target"]], "ennuste_idx": int(p),
                             "ennuste": ANIMAL_CLASSES[int(p)], "oikein": int(p) == row["target"]})
    return pd.DataFrame(rows)


def silence_ratio(path, top_db=40):
    """Hiljaisuuden osuus leikkeestä (T03): niiden kehysten osuus (2048/512), joiden RMS on
    yli `top_db` dB leikkeen voimakkainta kehystä hiljaisempi."""
    import librosa
    y, _ = librosa.load(path, sr=None, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    return float(np.mean(db < -top_db))
