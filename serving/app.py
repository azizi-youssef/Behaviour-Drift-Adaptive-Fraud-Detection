# FastAPI model server with async batching and hot reload
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model.atgnn_bd import IncrementalATGNNBD

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/atgnn.pt"))
BATCH_INTERVAL = float(os.getenv("BATCH_INTERVAL_MS", "20")) / 1000
DEVICE = os.getenv("DEVICE", "cpu")


class InferenceRequest(BaseModel):
    card_features: List[List[float]]
    device_features: List[List[float]]
    merchant_features: List[List[float]]
    edge_index: List[List[int]]


class InferenceResponse(BaseModel):
    scores: List[float]
    latency_ms: float
    model_ts: float


class ModelServer:
    def __init__(self) -> None:
        self.model: Optional[IncrementalATGNNBD] = None
        self.model_ts: float = 0.0
        self.device = DEVICE
        self._load_lock = asyncio.Lock()
        self._load_model()

    def _load_model(self) -> None:
        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        model = IncrementalATGNNBD(2, checkpoint["hidden_dim"])
        model.load_state_dict(checkpoint["model_state"])
        model.to(self.device)
        model.eval()
        self.model = model
        self.model_ts = MODEL_PATH.stat().st_mtime

    async def maybe_reload(self) -> None:
        async with self._load_lock:
            mtime = MODEL_PATH.stat().st_mtime
            if mtime > self.model_ts:
                self._load_model()

    async def infer(self, payload: InferenceRequest) -> InferenceResponse:
        if not self.model:
            raise HTTPException(503, "model not loaded")
        await self.maybe_reload()
        start = time.perf_counter()
        x = torch.tensor(
            payload.card_features + payload.device_features + payload.merchant_features,
            dtype=torch.float32,
            device=self.device,
        )
        edge_index = torch.tensor(
            payload.edge_index, dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            scores, _ = self.model(x, edge_index)
        latency_ms = (time.perf_counter() - start) * 1000
        return InferenceResponse(
            scores=scores.squeeze(-1).cpu().tolist(),
            latency_ms=latency_ms,
            model_ts=self.model_ts,
        )


app = FastAPI()
server = ModelServer()
queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()


@app.on_event("startup")
async def startup_event() -> None:
    asyncio.create_task(batch_worker())


async def batch_worker() -> None:
    while True:
        batch: List[Dict[str, Any]] = []
        try:
            item = await asyncio.wait_for(queue.get(), timeout=BATCH_INTERVAL)
            batch.append(item)
        except asyncio.TimeoutError:
            pass
        while not queue.empty() and len(batch) < 32:
            batch.append(queue.get_nowait())
        if not batch:
            await asyncio.sleep(BATCH_INTERVAL)
            continue
        merged = merge_requests([b["request"] for b in batch])
        response = await server.infer(merged)
        for idx, item in enumerate(batch):
            item["future"].set_result(response.scores[idx])


def merge_requests(requests: List[InferenceRequest]) -> InferenceRequest:
    card_features: List[List[float]] = []
    device_features: List[List[float]] = []
    merchant_features: List[List[float]] = []
    edge_index: List[List[int]] = []
    offset = 0
    for req in requests:
        num_nodes = len(req.card_features + req.device_features + req.merchant_features)
        card_features.extend(req.card_features)
        device_features.extend(req.device_features)
        merchant_features.extend(req.merchant_features)
        edge_index.extend([[u + offset, v + offset] for u, v in req.edge_index])
        offset += num_nodes
    return InferenceRequest(
        card_features=card_features,
        device_features=device_features,
        merchant_features=merchant_features,
        edge_index=edge_index,
    )


@app.post("/infer", response_model=InferenceResponse)
async def infer(request: InferenceRequest) -> InferenceResponse:
    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()
    await queue.put({"request": request, "future": future})
    score = await future
    return InferenceResponse(scores=[score], latency_ms=0.0, model_ts=server.model_ts)
