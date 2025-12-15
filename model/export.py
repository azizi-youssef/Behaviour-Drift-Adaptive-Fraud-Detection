# Converts trained weights to TorchScript and ONNX for serving
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .atgnn_bd import IncrementalATGNNBD


def export(model_path: Path, ts_out: Path, onnx_out: Path) -> None:
    checkpoint = torch.load(model_path, map_location="cpu")
    model = IncrementalATGNNBD(input_dim=2, hidden_dim=checkpoint["hidden_dim"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dummy_x = torch.zeros(3, 2)
    dummy_edge = torch.tensor([[0, 1], [1, 2]])
    scripted = torch.jit.trace(model, (dummy_x, dummy_edge))
    ts_out.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(ts_out.as_posix())
    torch.onnx.export(
        model,
        (dummy_x, dummy_edge),
        onnx_out.as_posix(),
        input_names=["x", "edge_index"],
        output_names=["score", "state"],
        opset_version=15,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/atgnn.pt"))
    parser.add_argument("--ts-out", type=Path, default=Path("artifacts/atgnn.ts"))
    parser.add_argument("--onnx-out", type=Path, default=Path("artifacts/atgnn.onnx"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export(args.model, args.ts_out, args.onnx_out)

