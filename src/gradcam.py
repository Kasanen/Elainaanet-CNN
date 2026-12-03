"""Grad-CAM malleille A ja B (T19): mihin spektrogrammin kohtiin CNN:n päätös perustuu.

Grad-CAM (Selvaraju ym. 2017): luokan pisteen gradientti viimeisen konvoluutiokerroksen
aktivaatioiden suhteen keskiarvoistetaan kanavittain painoiksi, ja aktivaatiokarttojen
painotetusta summasta otetaan ReLU. Tulos skaalataan syötteen kokoon (128 × 431).
Ei koulutusta: käyttää valmiita malleja `models/{malli}_fold{k}.keras`.
"""

import keras
import numpy as np
import tensorflow as tf


def last_conv_layer(model):
    """Viimeinen kerros, jonka tuloste on 4-ulotteinen (erä, korkeus, leveys, kanavat), eli
    viimeisen konvoluutiolohkon aktivaatio ennen poolausta tai GlobalAveragePoolingia."""
    candidates = [l for l in model.layers
                  if len(l.output.shape) == 4 and not isinstance(l, keras.layers.MaxPooling2D)]
    if not candidates:
        raise ValueError("mallissa ei ole 4-ulotteista kerrosta")
    return candidates[-1].name


def grad_cam(model, x, class_idx=None, layer_name=None):
    """Grad-CAM yhdelle syötteelle `x` (128, 431, 1). Palauttaa (heatmap, class_idx, todennäköisyydet).

    `class_idx=None` käyttää mallin ennustamaa luokkaa. Heatmap on välillä 0–1 ja syötteen
    kokoinen; 0 kaikkialla, jos gradientit ovat nollia.
    """
    layer_name = layer_name or last_conv_layer(model)
    inputs = tf.convert_to_tensor(x[np.newaxis], dtype=tf.float32)
    with tf.GradientTape() as tape:
        # Sequential-malli ajetaan kerros kerrallaan, jotta välikerroksen tuloste saadaan talteen
        # (Keras 3:ssa ladatulle Sequential-mallille ei voi rakentaa uutta mallia `layer.output`illa).
        h, conv = inputs, None
        for layer in model.layers:
            h = layer(h, training=False)
            if layer.name == layer_name:
                conv = h
        probs = h
        if class_idx is None:
            class_idx = int(tf.argmax(probs[0]))
        score = probs[:, class_idx]
    grads = tape.gradient(score, conv)[0]                 # (h, w, kanavat)
    weights = tf.reduce_mean(grads, axis=(0, 1))           # kanavan paino
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1))
    cam = tf.image.resize(cam[..., tf.newaxis], x.shape[:2])[..., 0].numpy()
    top = cam.max()
    return (cam / top if top > 0 else cam), class_idx, probs[0].numpy()
