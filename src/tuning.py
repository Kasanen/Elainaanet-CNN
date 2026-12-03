"""KerasTuner-haku mallille B (T11). VAIN opetus- ja validointidata.

Hakuavaruus perustuu T08:n vianetsintään (`results/T08_b_diagnoosi.csv`): BatchNormin
momentum on kiinteästi 0,9, ja viritetään koko, dropout, L2, oppimisnopeus, mixup ja
ReduceLROnPlateaun kärsivällisyys (`lr_patience`). Jokainen kokeilu koulutetaan
`AugmentedDataset`illa ja arvioidaan validointifoldilla. Testifoldia ei anneta tälle
moduulille lainkaan.

Käyttö (ajo k = 1):

    waves, y_tr, mean, std = train_waves(df, k, cache)
    (_, _), (x_va, y_va), _ = fold_arrays(df, k, cache)    # testiosa heitetään pois
    tuner = make_tuner(BHyperModel(waves, y_tr, mean, std, x_va, y_va, fold=k))
    tuner.search()
    trials_table(tuner)

`overwrite=False` (oletus): keskeytynyt haku jatkuu, ja valmiit kokeilut luetaan
kansiosta `tuner/` (ei gitissä).

Haun jälkeen kaksi parasta asetusta vahvistetaan kaikilla viidellä ajolla
(`validate_b`, vain validointi). Valittu asetus on `BEST_B` (T14).
"""

import keras_tuner as kt
import pandas as pd

from src.augment import AugmentedDataset, to_one_hot
from src.models import build_b
from src.train import make_callbacks, set_seed

# Hakuavaruus. Ensimmäinen arvo = T08:n D3-asetus (paitsi lr_patience, joka on T06:n oletus).
SPACE = {
    "filters_base": [16, 32],          # suodattimet (b, 2b, 4b, 8b)
    "dense": [64, 128],
    "dropout": [0.3, 0.2, 0.4],
    "l2": [1e-4, 1e-3],
    "lr": [1e-3, 3e-4, 3e-3],
    "mixup": [False, True],
    "lr_patience": [5, 10],
}


# T11:n tulos: paras asetus (haun trial_03), vahvistettu kaikilla viidellä ajolla vain
# validoinnilla (`results/T11_b_validointi.csv`). T14 käyttää tätä:
#     model = build_b(**b_kwargs(BEST_B))
#     train_model(model, train_ds, val_data, "B", k, epochs=EPOCHS_B, lr_patience=BEST_B["lr_patience"])
BEST_B = {"filters_base": 32, "dense": 64, "dropout": 0.2, "l2": 1e-4, "lr": 1e-3,
          "mixup": False, "lr_patience": 10}
EPOCHS_B = 120   # vahvistuksessa käytetty yläraja (2/5 ajoa saavutti sen)


def b_kwargs(config):
    """Muunna hakuavaruuden asetus `build_b`:n argumenteiksi (suodattimet b, 2b, 4b, 8b).

    `lr_patience` ei ole mallin vaan koulutuksen asetus, joten se jätetään pois.
    """
    base = int(config["filters_base"])
    return {"filters": tuple(base * 2 ** i for i in range(4)), "dense": int(config["dense"]),
            "dropout": float(config["dropout"]), "l2": float(config["l2"]),
            "lr": float(config["lr"]), "mixup": bool(config["mixup"])}


class BHyperModel(kt.HyperModel):
    """Malli B KerasTunerille: `build` rakentaa mallin, `fit` kouluttaa augmentaatiolla.

    Jokainen kokeilu alkaa siemenellä 42 (`set_seed`) ja uudella `AugmentedDataset`illa
    (oma `default_rng(42)`), joten kokeilut ovat vertailukelpoisia ja toistettavia.
    `fit` palauttaa validointihäviön ja -tarkkuuden parhaan epookin painoilla
    (EarlyStopping `restore_best_weights=True`) sekä epookkien määrän.
    """

    def __init__(self, waves, y_tr, mean, std, x_va, y_va, fold=1, epochs=80, batch_size=32):
        super().__init__(name="B")
        self.waves, self.y_tr, self.mean, self.std = waves, y_tr, mean, std
        self.x_va, self.y_va = x_va, y_va
        self.fold, self.epochs, self.batch_size = fold, epochs, batch_size

    def build(self, hp):
        set_seed()
        return build_b(**b_kwargs({name: hp.Choice(name, SPACE[name])
                                   for name in ("filters_base", "dense", "dropout",
                                                "l2", "lr", "mixup")}))

    def fit(self, hp, model, *args, verbose=0, callbacks=None, **kwargs):
        use_mixup = hp.get("mixup")
        train = AugmentedDataset(self.waves, self.y_tr, self.mean, self.std,
                                 batch_size=self.batch_size, mixup=use_mixup)
        y_va = to_one_hot(self.y_va) if use_mixup else self.y_va
        cbs = make_callbacks("B", self.fold, save_files=False,
                             lr_patience=hp.Choice("lr_patience", SPACE["lr_patience"]))
        history = model.fit(train, validation_data=(self.x_va, y_va), epochs=self.epochs,
                            callbacks=cbs + list(callbacks or []), verbose=verbose)
        val_loss, val_acc = model.evaluate(self.x_va, y_va, verbose=0)
        return {"val_loss": float(val_loss), "val_accuracy": float(val_acc),
                "epochs": float(len(history.history["loss"]))}


def make_tuner(hypermodel, max_trials=12, directory="tuner", project_name="T11_b_fold1",
               overwrite=False):
    """RandomSearch, tavoite validointihäviö (sama kuin EarlyStoppingilla), siemen 42.

    Satunnaishaku valittiin, koska 12 kokeilua on liian vähän Bayes-optimoinnin hyödyksi
    ja satunnaishaku on helppo selittää.
    """
    return kt.RandomSearch(hypermodel, objective=kt.Objective("val_loss", "min"),
                           max_trials=max_trials, seed=42, directory=str(directory),
                           project_name=project_name, overwrite=overwrite)


def trials_table(tuner):
    """Kaikki valmiit kokeilut DataFramena, paras (pienin val_loss) ensin."""
    rows = []
    for trial in tuner.oracle.trials.values():
        if trial.status != "COMPLETED":
            continue
        row = {"trial": trial.trial_id, **trial.hyperparameters.values}
        for metric in ("val_loss", "val_accuracy", "epochs"):
            row[metric] = trial.metrics.get_last_value(metric)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("val_loss").reset_index(drop=True)


def validate_b(df, cache, config, folds=(1, 2, 3, 4, 5), epochs=120, batch_size=32,
               verbose=0):
    """Vahvista B:n asetus kaikilla ajoilla k, arvioi VAIN validointifoldilla.

    Sama kuin `src.train.validate_folds`, mutta opetusdata on `AugmentedDataset`
    (augmentaatio vain opetusfoldeille, normalisointi opetusdatasta). Testifoldia ei
    ladata arvioitavaksi: `fold_arrays`-funktion testiosa heitetään pois. Tiedostoja ei
    tallenneta (`save_files=False`).

    Palauttaa `(taulukko, historia)`: taulukossa rivi per ajo (epookit, paras epookki,
    opetustarkkuus parhaalla epookilla augmentoidulla datalla, validointitarkkuus ja
    -häviö parhaan epookin painoilla sekä sekunnit), historiassa rivi per epookki.
    """
    import time

    from src.augment import train_waves
    from src.data import fold_arrays

    rows, hists = [], []
    for k in folds:
        waves, y_tr, mean, std = train_waves(df, k, cache)
        (_, _), (x_va, y_va), _ = fold_arrays(df, k, cache)   # testiosa heitetään pois
        set_seed()
        model = build_b(**b_kwargs(config))
        mix = bool(config["mixup"])
        train = AugmentedDataset(waves, y_tr, mean, std, batch_size=batch_size, mixup=mix)
        y_va_fit = to_one_hot(y_va) if mix else y_va
        cbs = make_callbacks("B", k, save_files=False, lr_patience=int(config["lr_patience"]))
        start = time.perf_counter()
        history = model.fit(train, validation_data=(x_va, y_va_fit), epochs=epochs,
                            callbacks=cbs, verbose=verbose)
        secs = time.perf_counter() - start
        h = pd.DataFrame(history.history)
        best = int(h["val_loss"].idxmin())
        val_loss, val_acc = model.evaluate(x_va, y_va_fit, verbose=0)
        rows.append({"fold": k, "epochs": len(h), "best_epoch": best + 1,
                     "train_acc": float(h.loc[best, "accuracy"]),
                     "val_acc": float(val_acc), "val_loss": float(val_loss),
                     "seconds": round(secs, 1)})
        hists.append(h.assign(fold=k, epoch=range(1, len(h) + 1)))
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True)


# T17: ablaation augmentaatioasetukset (`AugmentedDataset`in liput). "full" = malli B (T14).
WAVE_AUGS = ("time_shift", "gain", "noise", "time_stretch", "pitch_shift")
ABLATION = {
    "none": {**{a: False for a in WAVE_AUGS}, "spec_augment": False},   # ei augmentaatiota
    "wave": {"spec_augment": False},                                    # vain aaltomuoto
    "spec": {a: False for a in WAVE_AUGS},                              # vain SpecAugment
    "full": {},                                                         # kaikki = B
}


def final_run_b(df, cache, k, config=None, epochs=EPOCHS_B, batch_size=32, verbose=0,
                name="B", aug=None):
    """T14: lopullinen ajo k mallille B. Kouluta, arvioi testifoldi ja tallenna tulokset.

    T17 (ablaatio) käyttää samaa funktiota: `aug` on `ABLATION`-sanakirjan asetus
    (augmentaatioliput `AugmentedDataset`ille) ja `name` esim. `ablation_none`, jolloin
    tiedostot ovat `results/ablation_none_fold{k}.json` jne.

    Asetus on kiinnitetty T11:ssä (`BEST_B`) ennen tätä ajoa, eikä sitä muuteta testitulosten
    perusteella. Koulutus kuten `validate_b`: augmentaatio vain opetusfoldeille, callbackit
    seuraavat vain validointifoldia. Testifoldi arvioidaan kerran parhaan epookin painoilla.
    Tallentaa `models/B_fold{k}.keras`, `results/history/B_fold{k}.csv` ja
    `results/B_fold{k}.json` (`src.train.save_results`). Palauttaa (tulos-sanakirja, history).
    """
    from src.augment import train_waves
    from src.data import fold_arrays
    from src.train import evaluate, save_results, train_model

    config = config or BEST_B
    waves, y_tr, mean, std = train_waves(df, k, cache)
    (_, _), (x_va, y_va), (x_te, y_te) = fold_arrays(df, k, cache)
    mix = bool(config["mixup"])
    set_seed()
    model = build_b(**b_kwargs(config))
    train = AugmentedDataset(waves, y_tr, mean, std, batch_size=batch_size, mixup=mix,
                             **(aug or {}))
    val = (x_va, to_one_hot(y_va)) if mix else (x_va, y_va)
    history, secs = train_model(model, train, val, name, k, epochs=epochs, verbose=verbose,
                                lr_patience=int(config["lr_patience"]))
    metrics = evaluate(model, x_te, y_te)          # ainoa kohta, jossa testifoldia käytetään
    save_results(name, k, metrics, model.count_params(), secs)
    return metrics, history
