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
        base = hp.Choice("filters_base", SPACE["filters_base"])
        return build_b(filters=tuple(base * 2 ** i for i in range(4)),
                       dense=hp.Choice("dense", SPACE["dense"]),
                       dropout=hp.Choice("dropout", SPACE["dropout"]),
                       l2=hp.Choice("l2", SPACE["l2"]),
                       lr=hp.Choice("lr", SPACE["lr"]),
                       mixup=hp.Choice("mixup", SPACE["mixup"]))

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
