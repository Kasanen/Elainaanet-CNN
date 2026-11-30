"""Augmentaatiot (vain opetusdatalle): aaltomuoto- ja spektrogrammiaugmentaatio (T05).

Muutokset katselmoi toinen jäsen.

Putki (opettajan vinkki, `temp/openVinkit.txt`):

    wav -> [aaltomuotoaugmentaatio] -> log-mel -> normalisointi -> [SpecAugment] -> malli

Aaltomuotoaugmentaatio (aikasiirto, voimakkuus, kohina, venytys, sävelkorkeus) tehdään
ennen mel-muunnosta, jotta jokainen muunnos on oikea ääni. Äänen pitää pysyä
luonnollisena eikä sitä saa pilkkoa: aikasiirrossa tyhjä kohta täytetään hiljaisuudella
(`mode="pad"`, ei `np.roll`, joka liimaisi lopun alkuun ja katkaisisi äänen kesken),
ja venytys ja sävelkorkeus ovat pieniä ja harvinaisia. SpecAugment tehdään
normalisoidulle spektrogrammille, jolloin maski 0 = kaistan opetusdatan keskiarvo.
Normalisoinnin tilastot lasketaan puhtaasta opetusdatasta (kuten `fold_arrays`).

DATAVUOTO: anna `AugmentedDataset`ille vain opetusfoldien aaltomuodot (`train_waves`).
Validointi- ja testidata annetaan malleille sellaisenaan ilman augmentaatiota
(`fold_arrays`-funktion tulos).

Käyttö (malli B):

    waves, y_tr, mean, std = train_waves(df, k, cache)
    (_, _), (x_va, y_va), _ = fold_arrays(df, k, cache)
    train = AugmentedDataset(waves, y_tr, mean, std, batch_size=32, mixup=True)
    val = (x_va, to_one_hot(y_va))     # kun mixup on päällä (häviö: categorical)
    train_model(model, train, val, "B", k)

Ilman mixupia `AugmentedDataset` antaa luokkanumerot (sparse-häviö, kuten malli A).
Mixupin kanssa se antaa one-hot-vektorit, jolloin mallin häviö on
`categorical_crossentropy` ja validointilabelit pitää muuntaa `to_one_hot`-funktiolla.

Toistuvuus: kaikki arvonta tulee yhdestä `np.random.default_rng(42)`-generaattorista.
Käytä `fit`issä `workers=1`, muuten arvontojen järjestys ei ole toistuva.
"""

import keras
import librosa
import numpy as np

from src.data import N_CLASSES, SAMPLE_RATE, fit_normalizer, load_wave, log_mel, split

SEED = 42

# Eläinäänet (ESC-50, 5 s). Jokaisella augmentaatiolla on oma todennäköisyys `p`.
AUG_CONFIG = {
    "time_shift":   {"p": 0.8, "max_shift_s": 0.5},          # pad: ei katkaise ääntä
    "gain":         {"p": 0.5, "db_range": (-6, 6)},
    "noise":        {"p": 0.6, "snr_db_range": (10, 30)},
    "time_stretch": {"p": 0.3, "rate_range": (0.9, 1.1)},    # pieni, jotta luonnollinen
    "pitch_shift":  {"p": 0.2, "semitone_range": (-1, 1)},   # sävelkorkeus kantaa luokkatietoa
    "freq_mask":    {"num": 2, "max_width": 10},             # mel-kaistoja (128:sta)
    "time_mask":    {"num": 2, "max_width": 30},             # kehyksiä (431:stä)
}


def to_one_hot(y, n_classes=N_CLASSES):
    """Luokkanumerot (0-9) -> one-hot-matriisi (n, n_classes), float32."""
    return np.eye(n_classes, dtype=np.float32)[np.asarray(y, dtype=int)]


# --- Aaltomuotoaugmentaatiot ------------------------------------------------------

def time_shift(y, sr, max_shift_s, rng):
    """Siirrä leikettä ajassa enintään ±max_shift_s sekuntia, tyhjä kohta hiljaisuutta.

    Ääni ei kierry ympäri: siirron yli menevä pää pudotetaan ja vastakkaiseen päähän
    tulee nollia (ESC-50-leikkeissä on usein jo hiljaista päissä).
    """
    limit = int(max_shift_s * sr)
    shift = int(rng.integers(-limit, limit + 1))
    if shift == 0:
        return y
    out = np.zeros_like(y)
    if shift > 0:
        out[shift:] = y[:-shift]
    else:
        out[:shift] = y[-shift:]
    return out


def change_gain(y, db_range, rng):
    """Satunnainen voimakkuuden muutos desibeleinä."""
    return y * (10 ** (rng.uniform(*db_range) / 20))


def _pink_noise(n, rng):
    """1/f-kohina: enemmän energiaa matalilla taajuuksilla, luonnollisempi kuin valkoinen."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.arange(len(spectrum))
    freqs[0] = 1
    pink = np.fft.irfft(spectrum / np.sqrt(freqs), n=n)
    return pink / (np.std(pink) + 1e-9)


def add_noise(y, snr_db_range, rng):
    """Lisää valkoista tai vaaleanpunaista kohinaa satunnaisella SNR:llä (dB).

    Pienempi SNR = enemmän kohinaa. Taso suhteutetaan leikkeen omaan tehoon.
    """
    noise = rng.standard_normal(len(y)) if rng.random() < 0.5 else _pink_noise(len(y), rng)
    signal_power = np.mean(y ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    snr_db = rng.uniform(*snr_db_range)
    scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    return y + scale * noise


def time_stretch(y, rate_range, rng):
    """Nopeuta tai hidasta muuttamatta sävelkorkeutta. Pituus pidetään samana."""
    stretched = librosa.effects.time_stretch(y, rate=rng.uniform(*rate_range))
    return librosa.util.fix_length(stretched, size=len(y))


def pitch_shift(y, sr, semitone_range, rng):
    """Muuta sävelkorkeutta satunnaisesti muuttamatta kestoa."""
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=rng.uniform(*semitone_range))


def augment_wave(y, sr, rng, cfg=AUG_CONFIG, enabled=None):
    """Satunnainen yhdistelmä aaltomuotoaugmentaatioita cfg:n mukaan.

    `enabled`: joukko päällä olevia nimiä (ablaatiota varten), oletus kaikki.
    Kohina tulee viimeisenä, jotta sen taso suhteutuu lopulliseen signaaliin.
    """
    def on(name):
        c = cfg.get(name)
        return c is not None and (enabled is None or name in enabled) and rng.random() < c["p"]

    y = y.astype(np.float32)
    if on("time_stretch"):
        y = time_stretch(y, cfg["time_stretch"]["rate_range"], rng)
    if on("pitch_shift"):
        y = pitch_shift(y, sr, cfg["pitch_shift"]["semitone_range"], rng)
    if on("time_shift"):
        y = time_shift(y, sr, cfg["time_shift"]["max_shift_s"], rng)
    if on("gain"):
        y = change_gain(y, cfg["gain"]["db_range"], rng)
    if on("noise"):
        y = add_noise(y, cfg["noise"]["snr_db_range"], rng)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# --- Spektrogrammiaugmentaatiot ---------------------------------------------------

def spec_augment(S, rng, cfg=AUG_CONFIG):
    """SpecAugment: peitä satunnaisia mel-kaistoja ja aikajaksoja nollalla (= keskiarvo).

    S: normalisoitu spektrogrammi, jonka kaksi ensimmäistä akselia ovat (mel, aika).
    Palauttaa kopion, alkuperäinen taulukko ei muutu.
    """
    out = S.copy()
    n_mel, n_time = S.shape[0], S.shape[1]
    for _ in range(cfg["freq_mask"]["num"]):
        w = int(rng.integers(0, cfg["freq_mask"]["max_width"] + 1))
        if 0 < w < n_mel:
            f0 = int(rng.integers(0, n_mel - w + 1))
            out[f0:f0 + w, :] = 0.0
    for _ in range(cfg["time_mask"]["num"]):
        w = int(rng.integers(0, cfg["time_mask"]["max_width"] + 1))
        if 0 < w < n_time:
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


# --- Data ja Dataset --------------------------------------------------------------

def train_waves(df, k, cache):
    """Ajon k opetusfoldien aaltomuodot ja normalisointitilastot: (waves, y, mean, std).

    Jako tulee `split(df, k)`-funktiosta ja tilastot lasketaan vain opetusfoldien
    puhtaasta log-melistä, täsmälleen kuten `fold_arrays`-funktiossa, joten
    validointi ja testi normalisoidaan samoilla luvuilla. `cache` on `build_cache(df)`.
    """
    train_df = split(df, k)[0]
    position = {name: i for i, name in enumerate(df["filename"])}
    mean, std = fit_normalizer(cache[[position[f] for f in train_df["filename"]]])
    waves = np.stack([load_wave(p) for p in train_df["path"]])
    return waves, train_df["target"].to_numpy(), mean, std


class AugmentedDataset(keras.utils.PyDataset):
    """Opetusdatan erät augmentaatioilla, uusi arvonta joka epookilla. VAIN opetusdatalle.

    Jokainen augmentaatio kytketään päälle erikseen (`time_shift`, `gain`, `noise`,
    `time_stretch`, `pitch_shift`, `spec_augment`, `mixup`), jotta ablaatio (T17)
    onnistuu pelkillä lipuilla. Todennäköisyydet ja rajat ovat `AUG_CONFIG`issa.

    Parametrit:
        waves: opetusleikkeiden aaltomuodot (n, 220500), `train_waves`-funktiosta
        y: luokkanumerot (n,)
        mean, std: normalisointitilastot (n_mels, 1), `train_waves`-funktiosta
        mixup: jos True, y annetaan one-hot-/pehmeinä labeleina (categorical-häviö)
        cfg: augmentaatioiden asetukset (oletus `AUG_CONFIG`)
    """

    def __init__(self, waves, y, mean, std, batch_size=32, time_shift=True, gain=True,
                 noise=True, time_stretch=True, pitch_shift=True, spec_augment=True,
                 mixup=False, cfg=AUG_CONFIG, shuffle=True, seed=SEED, **kwargs):
        super().__init__(**kwargs)
        if len(waves) != len(y):
            raise ValueError(f"waves:ssa {len(waves)} ja y:ssä {len(y)} riviä")
        self.waves = waves
        self.y = np.asarray(y, dtype=int)
        self.mean, self.std = mean, std
        self.batch_size = batch_size
        self.enabled = {n for n, f in [("time_shift", time_shift), ("gain", gain),
                                       ("noise", noise), ("time_stretch", time_stretch),
                                       ("pitch_shift", pitch_shift)] if f}
        self.use_spec_augment = spec_augment
        self.use_mixup = mixup
        self.cfg = cfg
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(waves))
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.waves) / self.batch_size))

    def __getitem__(self, index):
        idx = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        xb = np.stack([self._features(self.waves[i]) for i in idx]).astype(np.float32)
        if self.use_mixup:
            return mixup(xb, to_one_hot(self.y[idx]), self.rng)
        return xb, self.y[idx]

    def _features(self, wave):
        """Yksi leike: aaltomuotoaugmentaatio -> log-mel -> normalisointi -> SpecAugment."""
        y = augment_wave(wave, SAMPLE_RATE, self.rng, self.cfg, self.enabled)
        S = (log_mel(y) - self.mean) / self.std
        if self.use_spec_augment:
            S = spec_augment(S, self.rng, self.cfg)
        return S[..., np.newaxis]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)
