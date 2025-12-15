# Assumes torch>=2.2, torch_geometric>=2.4 installed
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn.conv import GATConv


@dataclass
class NodeState:
    embedding: Tensor
    last_ts: float
    bdi: float


class TemporalAggregator(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gru = nn.GRUCell(dim, dim)

    def forward(self, prev: Tensor, msg: Tensor) -> Tensor:
        return self.gru(msg, prev)


class DriftAwareGate(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim * 2 + 1, 1)

    def forward(self, h_old: Tensor, h_new: Tensor, bdi: Tensor) -> Tensor:
        gate = torch.sigmoid(self.linear(torch.cat([h_old, h_new, bdi], dim=-1)))
        return gate * h_new + (1 - gate) * h_old


class IncrementalATGNNBD(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.gnn = GATConv(hidden_dim, hidden_dim // heads, heads=heads, concat=True)
        self.aggregator = TemporalAggregator(hidden_dim)
        self.drift_gate = DriftAwareGate(hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_state: Optional[Tensor] = None,
        delta_t: Optional[Tensor] = None,
        bdi: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        h = self.encoder(x)
        h = self.gnn(h, edge_index)
        if node_state is not None:
            h = self.aggregator(node_state, h)
        if delta_t is not None:
            decay = torch.exp(-torch.relu(delta_t)).unsqueeze(-1)
            h = h * decay
        if bdi is None:
            bdi = torch.zeros(h.size(0), 1, device=h.device)
        h = self.drift_gate(node_state if node_state is not None else h, h, bdi)
        score = torch.sigmoid(self.scorer(h))
        return score, h


class IncrementalStateStore:
    def __init__(self, dim: int, device: torch.device) -> None:
        self.dim = dim
        self.device = device
        self.state: Dict[str, NodeState] = {}

    def get(self, node_id: str) -> NodeState:
        if node_id not in self.state:
            self.state[node_id] = NodeState(
                embedding=torch.zeros(self.dim, device=self.device),
                last_ts=0.0,
                bdi=0.0,
            )
        return self.state[node_id]

    def update(self, node_id: str, embedding: Tensor, ts: float, bdi: float) -> None:
        self.state[node_id] = NodeState(embedding.detach(), ts, bdi)


def compute_bdi(prev_emb: Tensor, new_emb: Tensor, alpha: float = 0.2) -> Tensor:
    dist = torch.norm(new_emb - prev_emb, p=2, dim=-1, keepdim=True)
    return torch.tanh(alpha * dist)


def build_card_device_graph(batch: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
    cards = batch["card_features"]
    devices = batch["device_features"]
    merchants = batch["merchant_features"]
    x = torch.cat([cards, devices, merchants], dim=0)
    num_cards = cards.size(0)
    num_devices = devices.size(0)
    edges_card_device = torch.stack(
        [
            torch.arange(num_cards),
            torch.arange(num_cards) + num_cards,
        ]
    )
    edges_device_merchant = torch.stack(
        [
            torch.arange(num_devices) + num_cards,
            torch.arange(num_devices) + num_cards + num_devices,
        ]
    )
    edge_index = torch.cat([edges_card_device, edges_device_merchant], dim=1)
    return x, edge_index

