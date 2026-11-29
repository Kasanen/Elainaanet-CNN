"""Augmentaatiot (vain opetusdatalle): aikasiirto, kohina, SpecAugment, mixup (T05).

Muutokset katselmoi toinen jäsen.

Kaikki augmentaatiot toimivat jo normalisoidulle log-melille (`src.data.fold_arrays`),
koska välimuistissa on valmiit spektrogrammit eikä aaltomuotoa lasketa joka epookilla
uudelleen. Normalisoinnin jälkeen 0 tarkoittaa kaistan opetusdatan keskiarvoa, joten
maskit täytetään nollalla ja kohina lisätään normalisoituun arvoon.

DATAVUOTO: anna `AugmentedDataset`ille vain opetusfoldit. Validointi- ja testidata
annetaan malleille sellaisenaan ilman augmentaatiota (`fold_arrays`-funktion tulos).

Käyttö (malli B):

    (x_tr, y_tr), (x_va, y_va), _ = fold_arrays(df, k, cache)
    train = AugmentedDataset(x_tr, y_tr, batch_size=32, mixup=True)
    val = (x_va, to_one_hot(y_va))     # kun mixup on päällä (häviö: categorical)
    train_model(model, train, val, "B", k)

Ilman mixupia `AugmentedDataset` antaa luokkanumerot (sparse-häviö, kuten malli A).
Mixupin kanssa se antaa one-hot-vektorit, jolloin mallin häviö on
`categorical_crossentropy` ja validointilabelit pitää muuntaa `to_one_hot`-funktiolla.
"""

import keras
import numpy as np

from src.data import N_CLASSES

SEED = 42
TIME_AXIS = 1   # yhden esimerkin muoto (mel, aika, 1)
MEL_AXIS = 0


def to_one_hot(y, n_classes=N_CLASSES):
    """Luokkanumerot (0-9) -> one-hot-matriisi (n, n_classes), float32."""
    return np.eye(n_classes, dtype=np.float32)[np.asarray(y, dtype=int)]


def time_shift(x, rng, max_fraction=0.2):
    """Siirrä spektrogrammia ajassa kiertäen (np.roll), enintään `max_fraction` pituudesta.

    Siirron suunta ja suuruus arvotaan tasaisesti välillä ±max_fraction. Kierto pitää
    tiedon mukana (ääni, joka lähtee oikealta, tulee vasemmalta), joten mitään ei
    leikkaudu pois ja muoto säilyy.
    """
    limit = int(x.shape[TIME_AXIS] * max_fraction)
    shift = int(rng.integers(-limit, limit + 1))
    return np.roll(x, shift, axis=TIME_AXIS)


def add_noise(x, rng, max_std=0.1):
    """Lisää normalisoituun spektrogrammiin Gaussin kohinaa.

    Kohinan keskihajonta arvotaan tasaisesti välillä [0, max_std] (yksikkönä
    normalisoitu keskihajonta), jolloin osa esimerkeistä on lähes koskemattomia.
    """
    std = rng.uniform(0.0, max_std)
    return x + rng.normal(0.0, std, size=x.shape).astype(np.float32)


def spec_augment(x, rng, n_freq_masks=2, max_freq_width=16, n_time_masks=2, max_time_width=40):
    """SpecAugment: peitä satunnaisia mel-kaistoja ja aikajaksoja nollalla (= kaistan keskiarvo).

    Jokaisen maskin leveys arvotaan välillä 0..max_width ja paikka satunnaisesti.
    Palauttaa kopion, alkuperäinen taulukko ei muutu.
    """
    out = x.copy()
    n_mel, n_time = x.shape[MEL_AXIS], x.shape[TIME_AXIS]
    for _ in range(n_freq_masks):
        w = int(rng.integers(0, max_freq_width + 1))
        f0 = int(rng.integers(0, n_mel - w + 1))
        out[f0:f0 + w, :] = 0.0
    for _ in range(n_time_masks):
        w = int(rng.integers(0, max_time_width + 1))
        t0 = int(rng.integers(0, n_time - w + 1))
        out[:, t0:t0 + w] = 0.0
    return out


def mixup(x_batch, y_batch, rng, alpha=0.2):
    """Mixup erälle: sekoita esimerkit satunnaiseen pariin Beta(alpha, alpha)-painolla.

    `y_batch` on one-hot-matriisi (n, n_classes). Yksi paino `lam` koko erälle, ja
    `lam` pakotetaan >= 0,5, jotta alkuperäinen esimerkki on aina hallitseva.
    Palauttaa (x_mix, y_mix), y_mix on pehmeät labelit.
    """
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    order = rng.permutation(len(x_batch))
    x_mix = lam * x_batch + (1.0 - lam) * x_batch[order]
    y_mix = lam * y_batch + (1.0 - lam) * y_batch[order]
    return x_mix.astype(np.float32), y_mix.astype(np.float32)


class AugmentedDataset(keras.utils.PyDataset):
    """Opetusdatan erät augmentaatioilla. Käytä VAIN opetusfoldeille.

    Jokainen augmentaatio kytketään päälle erikseen (`time_shift`, `noise`,
    `spec_augment`, `mixup`), jotta ablaatio (T17) onnistuu pelkillä lipuilla. Kaikki
    arvonta tulee yhdestä `np.random.default_rng(seed)`-generaattorista (siemen 42),
    joten ajot toistuvat. Erät sekoitetaan joka epookin lopussa.

    Parametrit:
        x: normalisoidut spektrogrammit (n, 128, 431, 1), esim. `fold_arrays`-funktiosta
        y: luokkanumerot (n,)
        mixup: jos True, y annetaan one-hot-/pehmeinä labeleina (categorical-häviö)
        kwargs: augmentaatioiden parametrit (`max_shift`, `max_noise_std`,
            `mixup_alpha`) tarvittaessa
    """

    def __init__(self, x, y, batch_size=32, time_shift=True, noise=True, spec_augment=True,
                 mixup=False, max_shift=0.2, max_noise_std=0.1, mixup_alpha=0.2,
                 shuffle=True, seed=SEED, **kwargs):
        super().__init__(**kwargs)
        if len(x) != len(y):
            raise ValueError(f"x:ssä {len(x)} ja y:ssä {len(y)} riviä")
        self.x = x
        self.y = np.asarray(y, dtype=int)
        self.batch_size = batch_size
        self.use_time_shift = time_shift
        self.use_noise = noise
        self.use_spec_augment = spec_augment
        self.use_mixup = mixup
        self.max_shift = max_shift
        self.max_noise_std = max_noise_std
        self.mixup_alpha = mixup_alpha
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(x))
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, index):
        idx = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        xb = np.stack([self._augment_one(self.x[i]) for i in idx]).astype(np.float32)
        if self.use_mixup:
            return mixup(xb, to_one_hot(self.y[idx]), self.rng, self.mixup_alpha)
        return xb, self.y[idx]

    def _augment_one(self, x):
        """Yhden esimerkin augmentaatiot järjestyksessä: aikasiirto, kohina, SpecAugment."""
        if self.use_time_shift:
            x = time_shift(x, self.rng, self.max_shift)
        if self.use_noise:
            x = add_noise(x, self.rng, self.max_noise_std)
        if self.use_spec_augment:
            x = spec_augment(x, self.rng)
        return x

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)
