"""Training utility for the PerceptX trajectory LSTM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.trajectory_lstm import TrajectoryLSTM


class TrajectoryDataset(Dataset):
    """Load sequence data from NPZ or JSON/JSONL files."""

    def __init__(self, dataset_path: str) -> None:
        self.inputs, self.targets = self._load(dataset_path)

    def _load(self, dataset_path: str) -> Tuple[np.ndarray, np.ndarray]:
        path = Path(dataset_path)
        if path.suffix == ".npz":
            data = np.load(path)
            return data["inputs"].astype(np.float32), data["targets"].astype(np.float32)

        if path.suffix in {".json", ".jsonl"}:
            records = []
            with open(path, "r", encoding="utf-8") as handle:
                if path.suffix == ".jsonl":
                    for line in handle:
                        if line.strip():
                            records.append(json.loads(line))
                else:
                    records = json.load(handle)
            inputs = np.asarray([record["history"] for record in records], dtype=np.float32)
            targets = np.asarray([record["future"] for record in records], dtype=np.float32)
            return inputs, targets

        raise ValueError("Unsupported dataset format. Use .npz, .json, or .jsonl.")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return torch.tensor(self.inputs[index]), torch.tensor(self.targets[index])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PerceptX trajectory LSTM.")
    parser.add_argument("--dataset", required=True, help="Path to a trajectory dataset (.npz, .json, .jsonl).")
    parser.add_argument("--output", default="weights/trajectory_lstm.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Training device.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = TrajectoryDataset(args.dataset)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    prediction_steps = dataset.targets.shape[1]
    model = TrajectoryLSTM(prediction_steps=prediction_steps).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        running_loss = 0.0
        for batch_inputs, batch_targets in dataloader:
            batch_inputs = batch_inputs.to(args.device)
            batch_targets = batch_targets.to(args.device)

            optimizer.zero_grad()
            predictions = model(batch_inputs)
            loss = criterion(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(len(dataloader), 1)
        print(f"epoch={epoch + 1} loss={avg_loss:.6f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, output_path)
    print(f"Saved checkpoint to {output_path}")


if __name__ == "__main__":
    main()
