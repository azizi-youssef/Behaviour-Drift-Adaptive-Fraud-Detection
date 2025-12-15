<!-- .github/copilot-instructions.md - guidance for AI coding agents working on this repo -->
# Copilot / AI agent instructions for this repository

Short, targeted guidance so an AI agent can be immediately productive.

- **Big picture**: This repo implements a near-real-time fraud-detection pipeline:
  - Preprocess raw IEEE-CIS CSV into event JSONL (`data/preprocess_ieee_cis.py`).
  - Train an incremental GNN model (`model/atgnn_bd.py`, `model/train.py`) producing `artifacts/atgnn.pt`.
  - Serve the model via a FastAPI service (`serving/app.py`) exposing POST `/infer`.
  - Stream processing with PyFlink (`flink/job.py`) that reads Kafka → maintains per-card state → calls the FastAPI service for async inference → writes to Cassandra (`cassandra/schema.cql`).
  - The whole stack is orchestrated with `docker-compose.yml` and container images (`Dockerfile.serving`, `Dockerfile.flink`).

- **Key files to inspect first**:
  - `README.md` — architectural overview and run examples.
  - `serving/app.py` — hot-reload model server, async batching, request merge logic (`merge_requests`).
  - `model/atgnn_bd.py` — model architecture and state handling (`IncrementalATGNNBD`, `IncrementalStateStore`).
  - `model/train.py` — expected training data format (`data/training/*.json`), collate function and export format (`artifacts/atgnn.pt`).
  - `flink/job.py` — stream job: Kafka source, `IncrementalGNNOperator`, `AsyncInference` (calls `http://serving:8000/infer`), and `CassandraSink`.

- **Non-obvious runtime contracts & conventions**:
  - Serving expects a model checkpoint at `artifacts/atgnn.pt`. The server checks file mtime and hot-reloads when it changes.
  - `/infer` payload shape is strict: `card_features`, `device_features`, `merchant_features`, `edge_index` (lists of lists). Keep the contract unchanged unless coordinated with Flink job.
  - The serving code batches incoming requests using an asyncio `Queue` and a `BATCH_INTERVAL_MS` env var; `merge_requests` concatenates node lists and offsets `edge_index` accordingly — preserve offset correctness when modifying batching logic.
  - Flink `AsyncInference` uses `aiohttp` and synchronously runs async calls in a dedicated loop (`run_until_complete`) — careful when refactoring concurrency there.
  - Flink state: `IncrementalGNNOperator` stores per-card pickled state in a `MapStateDescriptor` (so state shape evolves with code; migrations require careful handling).

- **Environment & run commands (explicit examples)**:
  - Run the model server locally:

    uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload

  - Train model (defaults):

    python -m model.train --data data/training --epochs 5 --output artifacts/atgnn.pt

  - Preprocess raw CSV into events (expects `data/raw/ieee_cis.csv`):

    python data/preprocess_ieee_cis.py

  - Bring up full stack with Docker Compose (builds images in repo):

    docker-compose up --build

- **Important env vars used in code** (don't change silently):
  - `MODEL_PATH` (serving) — default `artifacts/atgnn.pt`.
  - `BATCH_INTERVAL_MS` (serving) — batching window for async batching.
  - `DEVICE` (serving/train) — `cpu` or `cuda`.
  - `KAFKA_BROKERS`, `KAFKA_TOPIC`, `CASSANDRA_HOST`, `FLINK_STATE_DIR` (flink/job.py).

- **Testing & data expectations**:
  - Training expects one JSON object per line under `data/training/*.json`. The `collate_fn` expects fields like `amount`, `transaction_dt`, `device_risk`, `bdi_seed`, `merchant_risk`, `is_fraud`.
  - Preprocessing writes `data/processed/events.jsonl` which the streaming stack expects to produce the Kafka events.

- **Patterns & antipatterns observed (do / don't)**:
  - Do: Preserve the model file format saved by `model.train` (dict with `model_state` and `hidden_dim`).
  - Do: Keep `/infer` response shape (scores list, model_ts); many components depend on `scores[0]` convention in Flink.
  - Don't: Replace the simple synchronous `run_until_complete` approach in the Flink `AsyncInference` without validating performance and stability in the Flink environment.
  - Don't: Modify the Flink state storage type (rocksdb + pickled blobs) without a migration plan.

- **Where to add changes / how to propose them**:
  - Small fixes: open PR against `serving/` or `model/` with unitable, focused diffs.
  - Cross-cutting changes (payload schema, state format, Docker layout): open an RFC issue and coordinate changes across `flink/job.py`, `serving/app.py`, and `README.md`.

- **Useful code snippets to reference when making edits**:
  - Batching + merge: see `serving/app.py` `batch_worker()` and `merge_requests()`.
  - Model checkpoint format: `model/train.py` save block and `serving/app.py` `_load_model()`.
  - Flink sink insert: see `flink/job.py` `CassandraSink.invoke()`.

If any of these assumptions are wrong or there are undocumented workflows you rely on, tell me which areas to expand and I'll update this guidance.
