"""Two-layer regularized stacked LSTM predictor matching Table 2 (30,241 parameters)."""

from typing import Dict, List
import torch
import torch.nn as nn

from .config import LSTMConfig


class SingleBiasLSTM(nn.Module):
    """LSTM layer matching Eqs. (7)-(9) with one bias vector b per gate (4*(d*m + m^2 + m) params)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.cell = nn.LSTMCell(input_size, hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(4 * hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process (B, T, d) and return final hidden state h_T of shape (B, m)."""
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        c = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        # Precompute input projection + bias across all T steps once for speed
        x_proj = x @ self.cell.weight_ih.t() + self.bias
        w_hh_t = self.cell.weight_hh.t()
        for t in range(seq_len):
            gates = x_proj[:, t, :] + h @ w_hh_t
            i_g, f_g, g_g, o_g = gates.chunk(4, dim=1)
            i = torch.sigmoid(i_g)
            f = torch.sigmoid(f_g)
            g = torch.tanh(g_g)
            o = torch.sigmoid(o_g)
            c = f * c + i * g
            h = o * torch.tanh(c)
        return h


class StackedTrafficLSTM(nn.Module):
    """Exact 30,241-parameter stacked LSTM matching Table 2 of the manuscript:

    - Layer 1: LSTM (3 -> 64, return sequences) -> 17,664 params
    - Layer 2: Interleaved Spatial-Temporal Dropout (p = 0.20) -> 0 params
    - Layer 3: Single-bias LSTM (64 -> 32, final state) -> 12,416 params
    - Layer 4: Batch Normalization (momentum=0.99, eps=1e-3) -> 128 params (64 trainable + 64 stats)
    - Layer 5: Dense Output Linear(32 -> 1) -> 33 params
    Total = 30,241 params
    """

    def __init__(self, cfg: LSTMConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LSTMConfig()
        self.lstm1 = nn.LSTM(
            input_size=self.cfg.input_features,
            hidden_size=self.cfg.hidden_layer1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=self.cfg.dropout_rate)
        self.lstm2 = SingleBiasLSTM(
            input_size=self.cfg.hidden_layer1,
            hidden_size=self.cfg.hidden_layer2,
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
        context = self.lstm2(masked)
        normed = self.batch_norm(context)
        return self.head(normed)

    def parameter_audit(self) -> Dict[str, int]:
        """Return exact per-layer and total parameter counts matching Table 2."""
        l1 = sum(p.numel() for p in self.lstm1.parameters())
        l2 = sum(p.numel() for p in self.lstm2.parameters())
        bn_train = sum(p.numel() for p in self.batch_norm.parameters())
        bn_buffers = sum(b.numel() for b in self.batch_norm.buffers() if b.ndim > 0)
        bn_total = bn_train + bn_buffers
        head = sum(p.numel() for p in self.head.parameters())
        return {
            "lstm1": l1,
            "lstm2": l2,
            "batch_norm_trainable": bn_train,
            "batch_norm_total": bn_total,
            "head": head,
            "total_trainable": l1 + l2 + bn_train + head,
            "total_params": l1 + l2 + bn_total + head,
        }

    def layer_summary(self) -> List[Dict[str, object]]:
        """Return Table 2 layer-by-layer specification summary."""
        audit = self.parameter_audit()
        return [
            {"idx": 0, "layer": "Input Layer", "output": (self.cfg.lookback_steps, self.cfg.input_features), "params": 0},
            {"idx": 1, "layer": "LSTM Layer 1", "output": (self.cfg.lookback_steps, self.cfg.hidden_layer1), "params": audit["lstm1"]},
            {"idx": 2, "layer": "Dropout Layer", "output": (self.cfg.lookback_steps, self.cfg.hidden_layer1), "params": 0},
            {"idx": 3, "layer": "LSTM Layer 2", "output": (self.cfg.hidden_layer2,), "params": audit["lstm2"]},
            {"idx": 4, "layer": "Batch Norm", "output": (self.cfg.hidden_layer2,), "params": audit["batch_norm_total"]},
            {"idx": 5, "layer": "Dense Output", "output": (1,), "params": audit["head"]},
        ]
