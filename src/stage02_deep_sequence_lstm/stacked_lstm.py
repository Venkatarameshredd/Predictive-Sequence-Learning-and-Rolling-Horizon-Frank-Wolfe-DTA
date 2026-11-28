"""Two-layer regularized stacked LSTM predictor matching Table 2."""

from typing import Dict
import torch
import torch.nn as nn

from .config import LSTMConfig


class StackedTrafficLSTM(nn.Module):
    """Compact two-layer stacked LSTM with interleaved spatial-temporal dropout."""

    def __init__(self, cfg: LSTMConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LSTMConfig()
        self.lstm1 = nn.LSTM(
            input_size=self.cfg.input_features,
            hidden_size=self.cfg.hidden_layer1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=self.cfg.dropout_rate)
        self.lstm2 = nn.LSTM(
            input_size=self.cfg.hidden_layer1,
            hidden_size=self.cfg.hidden_layer2,
            batch_first=True,
        )
        self.batch_norm = nn.BatchNorm1d(
            num_features=self.cfg.hidden_layer2,
            eps=self.cfg.bn_eps,
            momentum=self.cfg.bn_momentum,
        )
        self.head = nn.Linear(self.cfg.hidden_layer2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x shape (B, T=24, d=3) -> forecast shape (B, 1)."""
        seq_out, _ = self.lstm1(x)
        masked = self.dropout(seq_out)
        _, (h_n, _) = self.lstm2(masked)
        context = h_n[-1]  # Final time-step context vector h_T^(2) in R^32
        normed = self.batch_norm(context)
        return self.head(normed)

    def parameter_audit(self) -> Dict[str, int]:
        """Return per-layer parameter counts."""
        l1 = sum(p.numel() for p in self.lstm1.parameters())
        l2 = sum(p.numel() for p in self.lstm2.parameters())
        bn_train = sum(p.numel() for p in self.batch_norm.parameters())
        bn_buffers = sum(b.numel() for b in self.batch_norm.buffers() if b.ndim > 0)
        head = sum(p.numel() for p in self.head.parameters())
        return {
            "lstm1": l1,
            "lstm2": l2,
            "batch_norm_trainable": bn_train,
            "batch_norm_total": bn_train + bn_buffers,
            "head": head,
            "total_trainable": l1 + l2 + bn_train + head,
        }
