# 📈 CryptoStream Analytics

Plateforme de **data streaming en temps réel** pour l'analyse et la classification
de tendances de cryptomonnaies, construite sur Kafka, Spark Structured Streaming
et un modèle de Machine Learning Random Forest.

---

## 🎯 Objectif

Consommer en continu les cours de 5 cryptomonnaies depuis l'API publique Binance,
les traiter avec Spark, prédire la **tendance à court terme** (HAUSSE / STABLE / BAISSE)
grâce à un classifieur Random Forest ré-entraîné incrémentalement, et visualiser
l'ensemble en temps réel dans un dashboard Streamlit.

---

## 🏗️ Architecture Globale

```
┌──────────────────┐      ┌─────────────────────┐      ┌──────────────────────┐
│  Binance API     │─────▶│  Kafka Producer      │─────▶│  Kafka               │
│  (REST public)   │      │  (Python)            │      │  topic: crypto-prices│
│  BTC ETH BNB     │      │  polling 10s         │      │                      │
│  SOL XRP         │      └─────────────────────┘      └──────────┬───────────┘
└──────────────────┘                                               │
                                                     ┌─────────────▼───────────┐
                                                     │  Spark Structured       │
                                                     │  Streaming              │
                                                     │  ┌─────────────────┐   │
                                                     │  │ Data Cleaning   │   │
                                                     │  │ Agrégations     │   │
                                                     │  │ Windowing 1min  │   │
                                                     │  │ slide 30s       │   │
                                                     │  └────────┬────────┘   │
                                                     │           │             │
                                                     │  ┌────────▼────────┐   │
                                                     │  │ Random Forest   │   │
                                                     │  │ Classifier      │   │
                                                     │  │ (foreachBatch)  │   │
                                                     │  └────────┬────────┘   │
                                                     └───────────┼─────────────┘
                                                                 │
                                                    ┌────────────▼────────────┐
                                                    │  PostgreSQL             │
                                                    │  crypto_aggregates      │
                                                    │  raw_ticks              │
                                                    └────────────┬────────────┘
                                                                 │
                                                    ┌────────────▼────────────┐
                                                    │  Streamlit Dashboard    │
                                                    │  • KPI temps réel       │
                                                    │  • Graphique de prix    │
                                                    │  • Prédictions ML       │
                                                    │  • Volume & Volatilité  │
                                                    └─────────────────────────┘
```

---

## 📁 Structure du Projet

```
cryptostream-analytics/
│
├── docker-compose.yml          # Kafka + Zookeeper + PostgreSQL + Kafka UI
├── docker/
│   └── init.sql                # Initialisation des tables PostgreSQL
│
├── producer/
│   ├── binance_producer.py     # Collecte Binance API → Kafka
│   └── requirements.txt
│
├── spark_streaming/
│   ├── stream_processor.py     # Job Spark Structured Streaming principal
│   ├── ml_model.py             # Random Forest Classifier incrémental
│   └── requirements.txt
│
├── dashboard/
│   ├── app.py                  # Application Streamlit
│   ├── db.py                   # Couche d'accès PostgreSQL
│   └── requirements.txt
│
└── README.md
```

---

## ⚙️ Installation & Exécution

### Prérequis

| Outil      | Version recommandée |
|------------|---------------------|
| Docker     | ≥ 24.0              |
| Python     | ≥ 3.10              |
| Java (JDK) | 11 ou 17            |
| Apache Spark | 3.4.x             |

---

### Étape 1 — Lancer l'infrastructure Docker

```bash
# Depuis la racine du projet
docker-compose up -d
```

Services démarrés :
- **Kafka** sur `localhost:9092`
- **Zookeeper** sur `localhost:2181`
- **PostgreSQL** sur `localhost:5432` (base `cryptostream`, user `admin`, mdp `admin123`)
- **Kafka UI** sur [http://localhost:8080](http://localhost:8080)

Vérifier que tout est up :
```bash
docker-compose ps
```

---

### Étape 2 — Producer Kafka

```bash
cd producer
pip install -r requirements.txt
python binance_producer.py
```

Le producer interroge l'API Binance toutes les **10 secondes** et publie
les données de 5 cryptos sur le topic `crypto-prices`.

---

### Étape 3 — Job Spark Structured Streaming

```bash
cd spark_streaming
pip install -r requirements.txt

spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.0,org.postgresql:postgresql:42.6.0 \
  stream_processor.py
```

Le job :
1. Lit depuis Kafka en continu
2. Nettoie les données (filtres prix nuls, valeurs aberrantes)
3. Agrège par fenêtres glissantes (1 min / slide 30s)
4. Appelle le classifieur ML sur chaque batch
5. Écrit les résultats dans PostgreSQL

---

### Étape 4 — Dashboard Streamlit

```bash
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```

Dashboard accessible sur [http://localhost:8501](http://localhost:8501)

---

## 🤖 Machine Learning — Random Forest Classifier

### Objectif
Prédire la **direction du prix** sur la prochaine fenêtre temporelle :

| Label | Classe     | Condition               |
|-------|-----------|------------------------|
| `2`   | HAUSSE ↑  | variation > +0.3%       |
| `1`   | STABLE →  | variation dans ±0.3%    |
| `0`   | BAISSE ↓  | variation < -0.3%       |

### Features utilisées (8 dimensions)

| # | Feature             | Description                        |
|---|--------------------|------------------------------------|
| 0 | `avg_price`        | Prix moyen de la fenêtre           |
| 1 | `price_range`      | Max - Min sur la fenêtre           |
| 2 | `price_stddev`     | Volatilité (écart-type)            |
| 3 | `avg_change_pct`   | Variation moyenne en %             |
| 4 | `total_volume`     | Volume échangé sur la fenêtre      |
| 5 | `tick_count`       | Nombre de ticks reçus              |
| 6 | `upper_shadow`     | (Max - Avg) / Avg                  |
| 7 | `lower_shadow`     | (Avg - Min) / Avg                  |

### Stratégie d'entraînement incrémental

```
Fenêtre N+1 reçue
      │
      ▼
Labelliser Fenêtre N avec le prix de N+1
      │
      ▼
Ajouter N+1 au buffer (sans label)
      │
      ▼
Assez de points ? (≥30) ──Non──▶ Retourner None
      │ Oui
      ▼
Ré-entraîner tous les 10 nouveaux points
      │
      ▼
Prédire la tendance de N+2
```

Le modèle est **indépendant par symbole** — un classifieur dédié par crypto.

---

## 📊 Visualisations

| Graphique                    | Description                                          |
|-----------------------------|------------------------------------------------------|
| KPI métriques               | Prix actuel, variation %, tendance prédite, confiance |
| Prix + annotations ML        | Courbe de prix avec points colorés par tendance       |
| Confiance du modèle          | Évolution de la probabilité max du classifieur        |
| Tableau des prédictions      | 12 dernières fenêtres avec tendance et confiance      |
| Distribution des classes     | Camembert HAUSSE/STABLE/BAISSE sur la dernière heure  |
| Volume cumulé                | Bar chart par crypto sur N heures                     |
| Volatilité                   | Courbe d'écart-type multi-symboles                    |
| Ticks bruts                  | Prix haute fréquence (100 derniers ticks)             |

---

## 👥 Équipe & Organisation GitHub

| Membre          | Branche               | Responsabilité                    |
|----------------|----------------------|-----------------------------------|
| [Prénom NOM 1] | `feature/producer`   | Kafka Producer + Docker Compose   |
| [Prénom NOM 2] | `feature/spark-ml`   | Spark Streaming + ML Model        |
| [Prénom NOM 3] | `feature/dashboard`  | Streamlit Dashboard + PostgreSQL  |

**Workflow Git :**
- Développement sur branche personnelle
- Pull Request vers `main` après validation
- `main` = version finale stable uniquement

---

## 🔗 Ressources

- [Binance API Docs](https://binance-docs.github.io/apidocs/spot/en/)
- [Spark Structured Streaming](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html)
- [Confluent Kafka Python](https://docs.confluent.io/kafka-clients/python/current/overview.html)
- [Streamlit Docs](https://docs.streamlit.io/)

---

*Projet M2 BDIA — Data Streaming · 2025/2026*
