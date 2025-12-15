# Training script expects prepared tensors under data/training/
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

from .atgnn_bd import IncrementalATGNNBD, build_card_device_graph

torch.manual_seed(42)


class FraudDataset(Dataset):
    def __init__(self, data_path: Path) -> None:
        self.samples = []
        for file in data_path.glob("*.json"):
            with file.open() as f:
                for line in f:
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        return self.samples[idx]


def collate_fn(batch: Dict) -> Dict[str, torch.Tensor]:
    card_feats = torch.tensor(
        [[item["amount"], item["transaction_dt"]] for item in batch],
        dtype=torch.float32,
    )
    device_feats = torch.tensor(
        [[item["device_risk"], item["bdi_seed"]] for item in batch],
        dtype=torch.float32,
    )
    merchant_feats = torch.tensor(
        [[item["merchant_risk"], item["amount"]] for item in batch],
        dtype=torch.float32,
    )
    labels = torch.tensor([[item["is_fraud"]] for item in batch], dtype=torch.float32)
    return {
        "card_features": card_feats,
        "device_features": device_feats,
        "merchant_features": merchant_feats,
        "labels": labels,
    }


def train(
    dataset_path: Path,
    epochs: int,
    hidden_dim: int,
    lr: float,
    device: str,
    output_path: Path,
) -> None:
    dataset = FraudDataset(dataset_path)
    loader = DataLoader(
        dataset, batch_size=512, shuffle=True, drop_last=True, collate_fn=collate_fn
    )
    model = IncrementalATGNNBD(input_dim=2, hidden_dim=hidden_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            for key in batch:
                batch[key] = batch[key].to(device)
            x, edge_index = build_card_device_graph(batch)
            labels = batch["labels"]
            scores, _ = model(x, edge_index)
            loss = criterion(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch={epoch} loss={total_loss/len(loader):.4f}")
    os.makedirs(output_path.parent, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "hidden_dim": hidden_dim,
        },
        output_path,
    )


def parse_args() -> Tuple[argparse.Namespace, Path]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/training"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=Path("artifacts/atgnn.pt"))
    args = parser.parse_args()
    return args, args.output


if __name__ == "__main__":
    args, output = parse_args()
    train(
        dataset_path=args.data,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        device=args.device,
        output_path=output,
    )

