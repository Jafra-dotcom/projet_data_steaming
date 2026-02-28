"""
spark_streaming/ml_model.py
----------------------------
Module de classification de tendance de prix par crypto.

Algorithme : Random Forest Classifier
Labels     : 0 = BAISSE ↓ | 1 = STABLE → | 2 = HAUSSE ↑
Seuil      : ±0.3% de variation entre deux fenêtres consécutives

Le modèle est ré-entraîné incrémentalement à chaque batch Spark
dès que 30 points historiques sont disponibles par symbole.
"""

import numpy as np
import logging
from collections import deque
from sklearn.ensemble import RandomForestClassifier

log = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
LABEL_THRESHOLD = 0.003   # ±0.3% pour définir hausse/baisse/stable
MIN_TRAIN_SIZE  = 30      # points minimum avant le premier entraînement
RETRAIN_EVERY   = 10      # ré-entraîner tous les N nouveaux points
MAX_BUFFER_SIZE = 500     # taille max du buffer glissant par symbole

LABEL_NAMES = {
    0: "BAISSE ↓",
    1: "STABLE →",
    2: "HAUSSE ↑",
}

# ─── État global (maintenu en mémoire durant la session Spark) ────────────────
# { symbol: deque([ (features, avg_price, label_or_None), ... ]) }
history_buffer: dict[str, deque] = {}

# { symbol: RandomForestClassifier }
classifiers: dict[str, RandomForestClassifier] = {}


# ─── Features ─────────────────────────────────────────────────────────────────
def make_features(avg_price: float, max_price: float, min_price: float,
                  price_stddev: float, avg_change_pct: float,
                  total_volume: float, tick_count: int) -> list[float]:
    """
    Construit un vecteur de 8 features depuis les agrégats Spark.

    Features :
        0 - Prix moyen absolu
        1 - Range de prix (max - min)
        2 - Volatilité (écart-type)
        3 - Variation moyenne en %
        4 - Volume total sur la fenêtre
        5 - Nombre de ticks reçus
        6 - Upper shadow ratio : (max - avg) / avg
        7 - Lower shadow ratio : (avg - min) / avg
    """
    eps = 1e-9
    return [
        avg_price,
        max_price - min_price,
        price_stddev or 0.0,
        avg_change_pct,
        total_volume,
        float(tick_count),
        (max_price - avg_price) / (avg_price + eps),
        (avg_price - min_price) / (avg_price + eps),
    ]


# ─── Label ────────────────────────────────────────────────────────────────────
def get_label(current_price: float, next_price: float) -> int:
    """
    Génère un label de tendance en comparant deux prix consécutifs.
    Label généré a posteriori : on ne connaît le label de la fenêtre N
    qu'à la réception de la fenêtre N+1 (comportement réaliste).
    """
    change = (next_price - current_price) / (current_price + 1e-9)
    if change > LABEL_THRESHOLD:
        return 2   # HAUSSE
    elif change < -LABEL_THRESHOLD:
        return 0   # BAISSE
    else:
        return 1   # STABLE


# ─── Classifieur principal ────────────────────────────────────────────────────
def classify_trend(symbol: str, features: list[float],
                   avg_price: float) -> tuple[int | None, float | None]:
    """
    Pipeline complet pour un symbole donné :
      1. Labellise le point précédent (maintenant que le prix actuel est connu)
      2. Ajoute le point courant au buffer (sans label encore)
      3. Ré-entraîne le modèle si le seuil est atteint
      4. Prédit la tendance de la prochaine fenêtre

    Returns:
        (predicted_label, confidence) ou (None, None) si pas assez de données
    """
    # Initialisation du buffer pour ce symbole
    if symbol not in history_buffer:
        history_buffer[symbol] = deque(maxlen=MAX_BUFFER_SIZE)

    buf = history_buffer[symbol]

    # ── Étape 1 : labelliser le point précédent ────────────────────────────
    if buf:
        prev_features, prev_price, _ = buf[-1]
        label = get_label(prev_price, avg_price)
        buf[-1] = (prev_features, prev_price, label)

    # ── Étape 2 : ajouter le point courant (label inconnu pour l'instant) ──
    buf.append((features, avg_price, None))

    # ── Étape 3 : construire le dataset d'entraînement ─────────────────────
    labeled = [(f, l) for f, _, l in buf if l is not None]

    if len(labeled) < MIN_TRAIN_SIZE:
        log.debug(f"[{symbol}] {len(labeled)}/{MIN_TRAIN_SIZE} points — entraînement en attente")
        return None, None

    # ── Étape 4 : ré-entraîner périodiquement ─────────────────────────────
    should_retrain = (
        symbol not in classifiers
        or len(labeled) % RETRAIN_EVERY == 0
    )

    if should_retrain:
        X = np.array([f for f, _ in labeled])
        y = np.array([l for _, l in labeled])

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced",   # gère le déséquilibre des classes
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X, y)
        classifiers[symbol] = clf
        log.info(f"[{symbol}] 🔁 Modèle ré-entraîné sur {len(labeled)} points")

    # ── Étape 5 : prédiction ───────────────────────────────────────────────
    clf = classifiers[symbol]
    pred_label = int(clf.predict([features])[0])
    pred_proba = clf.predict_proba([features])[0]
    confidence = float(max(pred_proba))

    log.info(
        f"[{symbol}] 🎯 Prédiction : {LABEL_NAMES[pred_label]} "
        f"(confiance : {confidence:.1%})"
    )
    return pred_label, confidence


def get_label_name(label: int | None) -> str:
    """Retourne le nom lisible d'un label."""
    if label is None:
        return "En apprentissage"
    return LABEL_NAMES.get(label, "Inconnu")
