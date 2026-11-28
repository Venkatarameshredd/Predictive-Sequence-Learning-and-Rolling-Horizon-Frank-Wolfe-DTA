"""BPTT training loop with Adam and L2-regularized MSE loss."""

from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.stage02_deep_sequence_lstm import L2RegularizedMSELoss, LSTMConfig, StackedTrafficLSTM
from .config import TrainingConfig


def train_stacked_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    lstm_cfg: LSTMConfig | None = None,
    train_cfg: TrainingConfig | None = None,
) -> tuple[StackedTrafficLSTM, Dict[str, List[float]]]:
    """Train StackedTrafficLSTM on normalized sequence windows."""
    lstm_cfg = lstm_cfg or LSTMConfig()
    train_cfg = train_cfg or TrainingConfig()
    torch.manual_seed(train_cfg.seed)

    model = StackedTrafficLSTM(lstm_cfg)
    criterion = L2RegularizedMSELoss(l2_lambda=train_cfg.l2_lambda)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)

    dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float())
    loader = DataLoader(dataset, batch_size=train_cfg.batch_size, shuffle=True, drop_last=False)

    history: List[float] = []
    model.train()
    for _ in range(train_cfg.epochs):
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb, model)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        history.append(epoch_loss / max(1, n_batches))

    return model, {"train_loss": history}


def predict_flows(model: StackedTrafficLSTM, x_eval: np.ndarray) -> np.ndarray:
    """Run deterministic inference in eval mode."""
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(x_eval).float())
    return preds.cpu().numpy()
