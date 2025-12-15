## Détection de fraude en streaming avec GNN, Flink et FastAPI

Ce projet met en place une **pipeline de détection de fraude en temps quasi-réel** basée sur :
- **Prétraitement** du dataset IEEE-CIS (`data/preprocess_ieee_cis.py`)
- **Entraînement** d’un modèle **GNN incrémental** (`model/atgnn_bd.py`, `model/train.py`)
- **Serving** du modèle via **FastAPI** (`serving/app.py`)
- **Streaming** avec **Apache Flink + Kafka** (`flink/job.py`)
- **Stockage** des prédictions dans **Cassandra** (`cassandra/schema.cql`)
- **Monitoring** avec Prometheus & Grafana (`monitoring/`)

L’objectif est de calculer un score de fraude pour chaque transaction et de suivre dynamiquement le risque d’une carte bancaire.

---

## Structure du projet

- **`data/`**
  - `preprocess_ieee_cis.py` : prétraitement du CSV IEEE-CIS Kaggle vers un flux d’événements JSONL.
- **`model/`**
  - `atgnn_bd.py` : architecture du modèle GNN incrémental.
  - `train.py` : script d’entraînement, sauvegarde un checkpoint dans `artifacts/atgnn.pt`.
  - `export.py` : utilitaires d’export (si besoin).
- **`serving/`**
  - `app.py` : serveur FastAPI de scoring, avec rechargement à chaud du modèle et batching asynchrone.
- **`flink/`**
  - `job.py` : job PyFlink qui lit le flux Kafka, maintient un état incrémental, appelle le service FastAPI et écrit dans Cassandra.
- **`cassandra/`**
  - `schema.cql` : schéma pour stocker les prédictions (`fraud.predictions`).
- **`monitoring/`**
  - `prometheus.yml`, `grafana_dashboard.json` : configuration monitoring.
- **Fichiers racine**
  - `docker-compose.yml` : orchestration des services (Kafka, Flink, Cassandra, serving, monitoring).
  - `Dockerfile.serving` : image du service FastAPI.
  - `Dockerfile.flink` : image du job Flink.
  - `requirements.txt` : dépendances Python du projet.

---

## Prérequis

- **Python 3.11** (recommandé)
- **Docker** et **docker-compose** si tu veux lancer l’architecture complète.
- Accès au dataset **IEEE-CIS Fraud Detection** de Kaggle (non fourni dans ce repo).

---

## Installation (en local, sans Docker)

1. **Cloner le dépôt**

```bash
git clone <URL_DU_REPO>
cd projet_D
```

2. **Créer un environnement virtuel (optionnel mais recommandé)**

```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
# ou
source .venv/bin/activate  # Linux / macOS
```

3. **Installer les dépendances**

```bash
pip install -r requirements.txt
```

---

## Prétraitement des données

1. Placer le fichier **IEEE-CIS** dans `data/raw/ieee_cis.csv`.  
   - Le script `data/preprocess_ieee_cis.py` suppose ce chemin.

2. Lancer le prétraitement :

```bash
python data/preprocess_ieee_cis.py
```

- Cette étape génère un fichier `data/processed/events.jsonl` contenant les événements nettoyés.

---

## Entraînement du modèle GNN

Le script `model/train.py` lit des échantillons JSONL (un par ligne) dans un dossier (par défaut `data/training`) et sauvegarde un modèle entraîné dans `artifacts/atgnn.pt`.

Exemple de lancement avec les paramètres par défaut :

```bash
python -m model.train \
  --data data/training \
  --epochs 5 \
  --hidden-dim 128 \
  --lr 1e-3 \
  --device cpu \
  --output artifacts/atgnn.pt
```

- Le fichier de checkpoint attendu par le serveur est `artifacts/atgnn.pt` (chemin par défaut dans `serving/app.py`).

---

## Service de scoring (FastAPI)

Le service de scoring est implémenté dans `serving/app.py` :

- Charge le modèle `IncrementalATGNNBD` depuis `artifacts/atgnn.pt`.
- Expose une route **POST** `/infer` qui accepte :

```json
{
  "card_features": [[...], ...],
  "device_features": [[...], ...],
  "merchant_features": [[...], ...],
  "edge_index": [[u, v], ...]
}
```

- Et renvoie :

```json
{
  "scores": [0.1, 0.9, ...],
  "latency_ms": 1.23,
  "model_ts": 1700000000.0
}
```

### Lancer le serveur en local

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload
```

Tu peux ensuite tester avec `curl` ou un client HTTP :

```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d "{\"card_features\": [[1.0, 2.0]], \"device_features\": [[0.5, 0.1]], \"merchant_features\": [[0.3, 0.7]], \"edge_index\": [[0, 1], [1, 2]]}"
```

---

## Job de streaming Flink

Le job Flink (`flink/job.py`) :

- Lit des événements JSON depuis **Kafka** (`KAFKA_BROKERS`, `KAFKA_TOPIC`).
- Applique un opérateur incrémental (`IncrementalGNNOperator`) pour maintenir un état par carte (score, BDI, etc.).
- Appelle le service FastAPI (`serving:8000/infer`) via une étape `AsyncInference`.
- Écrit le résultat dans **Cassandra** (table `fraud.predictions`).

Les principaux paramètres sont passés via les variables d’environnement :

- `KAFKA_BROKERS` (par défaut `kafka:9092`)
- `KAFKA_TOPIC` (par défaut `fraud_tx`)
- `CASSANDRA_HOST` (par défaut `cassandra`)
- `FLINK_STATE_DIR` (par défaut `file:///flink/checkpoints`)

Le lancement se fait généralement via Docker / docker-compose (voir section suivante).

---

## Lancement avec Docker Compose

Une stack complète (Kafka, Flink, Cassandra, service de scoring, monitoring) peut être lancée avec :

```bash
docker-compose up --build
```

Selon la configuration de ton `docker-compose.yml`, tu auras :

- Un service `serving` basé sur `Dockerfile.serving`.
- Un cluster Flink (JobManager / TaskManager) basé sur `Dockerfile.flink`.
- Un cluster Cassandra (avec le schéma `cassandra/schema.cql` chargé).
- Kafka + Zookeeper.
- Prometheus + Grafana pour le monitoring.

Vérifie/ajuste les ports exposés dans `docker-compose.yml` selon ton environnement.

---

## Monitoring

Le dossier `monitoring/` contient :

- `prometheus.yml` : configuration Prometheus.
- `grafana_dashboard.json` : exemple de dashboard Grafana pour visualiser les métriques (latence, throughput, scores, etc.).

---

## Variables d’environnement importantes

- **Modèle & serving**
  - `MODEL_PATH` : chemin du checkpoint modèle (par défaut `artifacts/atgnn.pt`).
  - `BATCH_INTERVAL_MS` : intervalle de batching asynchrone (par défaut `20` ms).
  - `DEVICE` : `cpu` ou `cuda` (par défaut `cpu`).

- **Flink job**
  - `KAFKA_BROKERS`, `KAFKA_TOPIC`, `CASSANDRA_HOST`, `FLINK_STATE_DIR`.

---

## TODO / pistes d’amélioration

- Ajouter des tests unitaires sur le prétraitement et le modèle.
- Enrichir le job Flink avec des features supplémentaires et une meilleure gestion des erreurs réseau.
- Ajouter une documentation plus détaillée sur le schéma des événements Kafka et le contrat entre Flink et le service FastAPI.

---

## Licence

Préciser ici la licence de ton choix (par ex. MIT, Apache-2.0, ou usage académique uniquement).


