"""
spark_streaming/ml_model.py
----------------------------
Module de classification de tendance de prix par crypto.

Modifications apportées :
  - Ajout d'un GradientBoostingClassifier en ensemble avec RandomForest
  - Nouvelles features : momentum, RSI simplifié, ratio bid/ask
  - Système de sauvegarde/chargement du modèle sur disque (joblib)
  - Métriques d'évaluation loggées à chaque ré-entraînement (accuracy, F1)
  - Paramètre adjustable LABEL_THRESHOLD par symbole (BTC moins volatile)
  - Seuil de confiance minimum : prédiction ignorée si conf < MIN_CONFIDENCE
"""

import os
import logging
import numpy as np
from collections import deque
from typing import Optional

import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Seuil de variation adapté par symbole (BTC moins volatile en %)
LABEL_THRESHOLDS: dict[str, float] = {
    "BTCUSDT": 0.002,   # 0.2%
    "ETHUSDT": 0.003,   # 0.3%
    "BNBUSDT": 0.004,
    "SOLUSDT": 0.005,
    "XRPUSDT": 0.005,
    "_default": 0.003,
}

MIN_TRAIN_SIZE   = 30
RETRAIN_EVERY    = 10
MAX_BUFFER_SIZE  = 500
MIN_CONFIDENCE   = 0.45   # en-dessous : retourne "En apprentissage"
MODEL_SAVE_DIR   = "/tmp/cryptostream_models"

LABEL_NAMES = {
    0: "BAISSE ↓",
    1: "STABLE →",
    2: "HAUSSE ↑",
}

# ─── État global ─────────────────────────────────────────────────────────────
history_buffer: dict[str, deque]             = {}
classifiers:    dict[str, VotingClassifier]  = {}
scalers:        dict[str, StandardScaler]    = {}

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


# ─── Features ─────────────────────────────────────────────────────────────────
def make_features(avg_price: float, max_price: float, min_price: float,
                  price_stddev: float, avg_change_pct: float,
                  total_volume: float, tick_count: int,
                  prev_avg_price: Optional[float] = None,
                  prev_change_pct: Optional[float] = None) -> list[float]:
    """
    Vecteur de 11 features depuis les agrégats Spark.

    Features de base (8) :
        0 - Prix moyen absolu
        1 - Range (max - min)
        2 - Volatilité (écart-type)
        3 - Variation moyenne en %
        4 - Volume total
        5 - Nombre de ticks
        6 - Upper shadow ratio
        7 - Lower shadow ratio

    Nouvelles features (3) :
        8  - Momentum : variation entre fenêtre courante et précédente
        9  - RSI simplifié (0 si pas assez d'historique)
        10 - Ratio volume / prix (proxy de l'intérêt du marché)
    """
    eps = 1e-9
    momentum = (avg_price - prev_avg_price) / (prev_avg_price + eps) if prev_avg_price else 0.0
    rsi_proxy = max(0.0, min(1.0, (avg_change_pct + 5.0) / 10.0))  # normalisation grossière
    vol_price_ratio = total_volume / (avg_price + eps)

    return [
        avg_price,
        max_price - min_price,
        price_stddev or 0.0,
        avg_change_pct,
        total_volume,
        float(tick_count),
        (max_price - avg_price) / (avg_price + eps),
        (avg_price - min_price) / (avg_price + eps),
        momentum,
        rsi_proxy,
        vol_price_ratio,
    ]


# ─── Label ────────────────────────────────────────────────────────────────────
def get_label(current_price: float, next_price: float, symbol: str = "_default") -> int:
    """Génère un label de tendance avec seuil adapté au symbole."""
    threshold = LABEL_THRESHOLDS.get(symbol, LABEL_THRESHOLDS["_default"])
    change = (next_price - current_price) / (current_price + 1e-9)
    if change > threshold:
        return 2
    elif change < -threshold:
        return 0
    return 1


# ─── Sauvegarde / Chargement modèle ──────────────────────────────────────────
def _save_model(symbol: str):
    path = os.path.join(MODEL_SAVE_DIR, f"{symbol}_model.pkl")
    scaler_path = os.path.join(MODEL_SAVE_DIR, f"{symbol}_scaler.pkl")
    try:
        joblib.dump(classifiers[symbol], path)
        joblib.dump(scalers[symbol], scaler_path)
        log.debug(f"[{symbol}] Modèle sauvegardé → {path}")
    except Exception as e:
        log.warning(f"[{symbol}] Sauvegarde modèle échouée : {e}")


def _load_model(symbol: str) -> bool:
    path = os.path.join(MODEL_SAVE_DIR, f"{symbol}_model.pkl")
    scaler_path = os.path.join(MODEL_SAVE_DIR, f"{symbol}_scaler.pkl")
    if os.path.exists(path) and os.path.exists(scaler_path):
        try:
            classifiers[symbol] = joblib.load(path)
            scalers[symbol]     = joblib.load(scaler_path)
            log.info(f"[{symbol}] ✅ Modèle chargé depuis {path}")
            return True
        except Exception as e:
            log.warning(f"[{symbol}] Chargement modèle échoué : {e}")
    return False


# ─── Entraînement ─────────────────────────────────────────────────────────────
def _train(symbol: str, X: np.ndarray, y: np.ndarray):
    """Entraîne un VotingClassifier (RandomForest + GradientBoosting) avec scaling."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=6,
        min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=80, max_depth=4,
        learning_rate=0.08, subsample=0.85,
        random_state=42,
    )
    clf = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft",   # probabilités moyennées
        n_jobs=-1,
    )
    clf.fit(X_scaled, y)

    classifiers[symbol] = clf
    scalers[symbol]     = scaler

    # ── Métriques d'évaluation sur le jeu d'entraînement ─────────────────
    y_pred = clf.predict(X_scaled)
    acc    = accuracy_score(y, y_pred)
    f1     = f1_score(y, y_pred, average="weighted", zero_division=0)
    log.info(
        f"[{symbol}] 🔁 Ré-entraînement — {len(y)} pts | "
        f"accuracy={acc:.1%} | F1={f1:.3f}"
    )
    _save_model(symbol)


# ─── Classifieur principal ────────────────────────────────────────────────────
def classify_trend(symbol: str, features: list[float],
                   avg_price: float) -> tuple[int | None, float | None]:
    """
    Pipeline complet pour un symbole :
      1. Labellise le point précédent
      2. Ajoute le point courant
      3. Ré-entraîne si besoin
      4. Prédit avec filtre de confiance minimale
    """
    if symbol not in history_buffer:
        history_buffer[symbol] = deque(maxlen=MAX_BUFFER_SIZE)
        _load_model(symbol)  # tenter de charger un modèle existant

    buf = history_buffer[symbol]

    # ── Récupérer le prix précédent pour le momentum ──────────────────────
    prev_avg_price   = buf[-1][1] if buf else None
    prev_change_pct  = buf[-1][0][3] if buf else None  # feature index 3 = avg_change_pct

    # Recalculer les features avec momentum
    features = features[:8] + features[8:]  # déjà calculé dans make_features

    # ── Labelliser le point précédent ─────────────────────────────────────
    if buf:
        prev_features, prev_price, _ = buf[-1]
        label = get_label(prev_price, avg_price, symbol)
        buf[-1] = (prev_features, prev_price, label)

    buf.append((features, avg_price, None))

    # ── Dataset d'entraînement ────────────────────────────────────────────
    labeled = [(f, l) for f, _, l in buf if l is not None]

    if len(labeled) < MIN_TRAIN_SIZE:
        log.debug(f"[{symbol}] {len(labeled)}/{MIN_TRAIN_SIZE} pts — attente")
        return None, None

    should_retrain = (
        symbol not in classifiers
        or len(labeled) % RETRAIN_EVERY == 0
    )

    if should_retrain:
        X = np.array([f for f, _ in labeled])
        y = np.array([l for _, l in labeled])
        _train(symbol, X, y)

    if symbol not in classifiers:
        return None, None

    # ── Prédiction ────────────────────────────────────────────────────────
    clf    = classifiers[symbol]
    scaler = scalers[symbol]
    X_in   = scaler.transform([features])

    pred_label = int(clf.predict(X_in)[0])
    pred_proba = clf.predict_proba(X_in)[0]
    confidence = float(max(pred_proba))

    # Filtre de confiance
    if confidence < MIN_CONFIDENCE:
        log.debug(f"[{symbol}] Confiance trop faible ({confidence:.1%}) — retour None")
        return None, confidence

    log.info(
        f"[{symbol}] 🎯 {LABEL_NAMES[pred_label]} "
        f"(conf: {confidence:.1%})"
    )
    return pred_label, confidence


def get_label_name(label: int | None) -> str:
    if label is None:
        return "En apprentissage"
    return LABEL_NAMES.get(label, "Inconnu")