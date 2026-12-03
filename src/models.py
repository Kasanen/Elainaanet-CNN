"""Mallit A, B, C1 ja C2 (T07, T08, T10, T12, T16).

Funktiot: `build_a` (A), `build_c1` (C1), `build_b` (B) ja `build_c2` + `unfreeze_c2` (C2, tiedoston lopussa).
T16: C2:n lopulliset 5-fold-ajot `final_run_c2` (asetus `C2_CONFIG`).
"""

import keras

# T26:n valinta mallille A (T13 käyttää tätä): `build_a(**A_CONFIG)`. Vaiheittainen viritys
# pelkällä validoinnilla (`tune_stages`, voittaja vain, jos ≥ 2,5 %-yks. parempi):
# BatchNorm 0,617 -> 0,698 ja suodattimet 32–256 0,698 -> 0,725 valittiin; lr (1e-3) ja
# eräkoko (32) pysyivät. Koulutus: enintään 100 epookkia, eräkoko 32 (`run_folds`-oletukset).
# Ks. notebooks/T26_vahvempi_a.ipynb ja results/T26_a_viritys.csv.
A_CONFIG = {"batchnorm": True, "filters": (32, 64, 128, 256)}


def build_a(input_shape=(128, 431, 1), n_classes=10, filters=(16, 32, 64, 128), dense=64, lr=1e-3,
            batchnorm=False):
    """Malli A (T07, T26): baseline-CNN log-mel-spektrogrammeille.

    len(filters) × [Conv2D(f, 3×3, relu, same) -> MaxPool(2×2)] -> GlobalAveragePooling2D
    -> Dense(dense, relu) -> Dense(n_classes, softmax).
    `batchnorm=True` (T26): Conv2D ilman aktivointia -> BatchNormalization -> ReLU -> MaxPool.
    BatchNormin momentum on 0,9 (Kerasin oletus 0,99): opetusdatassa on vain noin 8 erää
    per epookki, joten oletuksella liukuvat keskiarvot eivät ehdi asettua ennen kuin
    EarlyStopping pysäyttää (T26:n diagnoosi foldilla k = 1, vain validointi).
    Ei Dropoutia, L2:ta eikä augmentaatiota (ne ovat mallissa B). GlobalAveragePooling
    Flattenin sijaan: Flatten antaisi noin 1,7 miljoonaa parametria ensimmäiseen
    Dense-kerrokseen, kun opetusleikkeitä on 240.
    Oletusarvot ovat ensimmäinen A (T07). Lopullinen A on `build_a(**A_CONFIG)`.
    Syöte tulee `src.data.fold_arrays`-funktiosta. Käännetty: Adam(lr),
    sparse_categorical_crossentropy, accuracy.
    """
    layers = [keras.Input(input_shape)]
    for f in filters:
        if batchnorm:
            layers += [keras.layers.Conv2D(f, 3, padding="same"),
                       keras.layers.BatchNormalization(momentum=0.9),
                       keras.layers.Activation("relu")]
        else:
            layers.append(keras.layers.Conv2D(f, 3, padding="same", activation="relu"))
        layers.append(keras.layers.MaxPooling2D(2))
    layers += [keras.layers.GlobalAveragePooling2D(),
               keras.layers.Dense(dense, activation="relu"),
               keras.layers.Dense(n_classes, activation="softmax")]

    model = keras.Sequential(layers, name="A")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_c1(input_dim, n_classes=10, hidden=256, dropout=0.5, l2=1e-4, lr=1e-3):
    """Malli C1 (T10): pieni luokitin YAMNet-upotusten päälle.

    Input(input_dim) -> Dense(hidden, relu, L2) -> Dropout -> Dense(n_classes, softmax).
    `hidden=0` jättää piilokerroksen ja Dropoutin pois, jolloin malli on pelkkä
    lineaarinen luokitin (logistinen regressio) vertailukohdaksi. Opetusleikkeitä on
    vain 240 per ajo, joten Dropout ja L2 ovat oletuksena vahvoja.
    Käännetty: Adam(lr), sparse_categorical_crossentropy, accuracy.
    """
    reg = keras.regularizers.l2(l2) if l2 else None
    layers = [keras.Input((input_dim,))]
    if hidden:
        layers += [keras.layers.Dense(hidden, activation="relu", kernel_regularizer=reg),
                   keras.layers.Dropout(dropout)]
    layers.append(keras.layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg))

    model = keras.Sequential(layers, name="C1")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_b(input_shape=(128, 431, 1), n_classes=10, filters=(16, 32, 64, 128), dense=64,
            conv_dropout=0.0, dropout=0.3, l2=1e-4, lr=1e-3, mixup=False, bn_momentum=0.9):
    """Malli B (T08): regularisoitu CNN, koulutetaan augmentaatiolla (`AugmentedDataset`).

    Sama runko kuin mallissa A (`filters`, `dense`), jotta A:n ja B:n ero mittaa
    regularisoinnin ja augmentaation vaikutusta:
    len(filters) × [Conv2D(f, 3×3, same, L2) -> BatchNorm -> ReLU -> MaxPool(2×2)
    -> SpatialDropout2D(conv_dropout)] -> GlobalAveragePooling2D -> Dropout(dropout)
    -> Dense(dense, relu, L2) -> Dropout(dropout) -> Dense(n_classes, softmax, L2).
    SpatialDropout2D pudottaa kokonaisia piirrekarttoja, koska spektrogrammin vierekkäiset
    pikselit ovat lähes samoja. `conv_dropout=0` tai `l2=0` jättää ne pois.
    `bn_momentum=0.9` (Kerasin oletus 0,99): opetusdatassa on vain 8 erää/epookki, joten
    oletuksella BatchNormin liukuvat keskiarvot eivät ehdi asettua ja päättelytila
    (validointi) on väärä (Miskan T26-diagnoosi).
    Oletusarvot (`conv_dropout=0`, `dropout=0.3`) valittiin T08:n vianetsinnässä (k = 1,
    vain validointi, `results/T08_b_diagnoosi.csv`): `conv_dropout=0.1` ja `dropout=0.5`
    yhdessä hidastivat oppimista liikaa. Arvot viritetään KerasTunerilla (T11).
    `mixup=True`: häviö on `categorical_crossentropy` (pehmeät one-hot-labelit), muuten
    `sparse_categorical_crossentropy`. Käännetty: Adam(lr), accuracy.
    """
    reg = keras.regularizers.l2(l2) if l2 else None
    layers = [keras.Input(input_shape)]
    for f in filters:
        layers += [keras.layers.Conv2D(f, 3, padding="same", kernel_regularizer=reg),
                   keras.layers.BatchNormalization(momentum=bn_momentum),
                   keras.layers.Activation("relu"),
                   keras.layers.MaxPooling2D(2)]
        if conv_dropout:
            layers.append(keras.layers.SpatialDropout2D(conv_dropout))
    layers += [keras.layers.GlobalAveragePooling2D(),
               keras.layers.Dropout(dropout),
               keras.layers.Dense(dense, activation="relu", kernel_regularizer=reg),
               keras.layers.Dropout(dropout),
               keras.layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg)]

    model = keras.Sequential(layers, name="B")
    loss = "categorical_crossentropy" if mixup else "sparse_categorical_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=["accuracy"])
    return model


def build_c2(input_shape=(128, 431, 1), n_classes=10, dropout=0.3, lr=1e-3, weights="imagenet"):
    """Malli C2 (T12), vaihe 1: EfficientNetB0 (ImageNet-painot), vain pää koulutetaan.

    Input (z-pisteytetty log-mel, 1 kanava) -> Rescaling(255/6, 127.5) -> 3 kanavaa
    -> EfficientNetB0 (include_top=False, runko jäädytetty, training=False)
    -> GlobalAveragePooling2D -> Dropout -> Dense(n_classes, softmax).
    Rescaling vie z-pisteet (noin -3...3) EfficientNetin odottamalle alueelle 0...255
    (Kerasin EfficientNet skaalaa ja normalisoi syötteen itse). Kertoimet ovat kiinteitä
    vakioita, joten opetusdatan tilastoja ei käytetä uudelleen eikä synny datavuotoa.
    `training=False` pitää rungon BatchNormin liukuvat tilastot ImageNetin arvoissa.
    Käännetty: Adam(lr), sparse_categorical_crossentropy, accuracy. Hienosäätö: `unfreeze_c2`.
    """
    inputs = keras.Input(input_shape)
    x = keras.layers.Rescaling(255 / 6, offset=127.5)(inputs)
    x = keras.layers.Concatenate()([x, x, x])
    base = keras.applications.EfficientNetB0(include_top=False, weights=weights,
                                             input_shape=(input_shape[0], input_shape[1], 3))
    base.trainable = False
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="C2")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def unfreeze_c2(model, n_layers=20, lr=1e-5):
    """C2:n vaihe 2: avaa rungon viimeiset `n_layers` kerrosta ja käännä pienellä lr:llä.

    BatchNormalization-kerrokset jäävät jäädytetyiksi (pienellä datalla niiden tilastojen
    päivitys heikentäisi painoja). Käännös on tehtävä uudelleen, jotta `trainable`-muutos
    tulee voimaan. Palauttaa saman mallin.
    """
    base = model.get_layer("efficientnetb0")
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# T16: C2:n lopullinen asetus. Kiinnitetty T12:n havainnoissa (vain validointi, k = 1)
# ennen testiajoja, eikä sitä muuteta testitulosten perusteella. Ei augmentaatiota
# (T12: validointi 0,725 ilman, 0,650 `full`-augmentaatiolla).
C2_CONFIG = {"epochs_head": 100, "lr_head": 1e-3,
             "epochs_ft": 100, "lr_ft": 1e-5, "n_layers": 20, "batch_size": 32}


def final_run_c2(df, cache, k, config=None, verbose=0):
    """T16: lopullinen ajo k mallille C2. Kouluta, arvioi testifoldi ja tallenna tulokset.

    Koulutus kuten T12:ssa: vaihe 1 (`head`, runko jäädytetty) ja vaihe 2 (`ft`,
    `unfreeze_c2`). Data `fold_arrays`-funktiosta (normalisointi vain opetusfoldeista),
    callbackit seuraavat vain validointifoldia. Testifoldi arvioidaan kerran lopuksi.
    Tallentaa `results/history/C2_fold{k}_head.csv` ja `_ft.csv`,
    `models/C2_fold{k}.keras` ja `results/C2_fold{k}.json`. Koulutusaika on molempien
    vaiheiden summa. Huom: ModelCheckpoint aloittaa vaiheessa 2 alusta, joten
    mallitiedostoon jää hienosäädön paras epookki (sama malli, joka arvioidaan).
    Palauttaa (tulos-sanakirja, (history_head, history_ft)).
    """
    from src.data import fold_arrays
    from src.train import evaluate, save_results, set_seed, train_model

    c = config or C2_CONFIG
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = fold_arrays(df, k, cache)
    set_seed()
    model = build_c2(lr=c["lr_head"])
    hist_head, secs_head = train_model(model, (x_tr, y_tr), (x_va, y_va), "C2", k,
                                       stage="head", epochs=c["epochs_head"],
                                       batch_size=c["batch_size"], verbose=verbose)
    unfreeze_c2(model, n_layers=c["n_layers"], lr=c["lr_ft"])
    hist_ft, secs_ft = train_model(model, (x_tr, y_tr), (x_va, y_va), "C2", k,
                                   stage="ft", epochs=c["epochs_ft"],
                                   batch_size=c["batch_size"], verbose=verbose)
    metrics = evaluate(model, x_te, y_te)          # ainoa kohta, jossa testifoldia käytetään
    save_results("C2", k, metrics, model.count_params(), secs_head + secs_ft)
    return metrics, (hist_head, hist_ft)
