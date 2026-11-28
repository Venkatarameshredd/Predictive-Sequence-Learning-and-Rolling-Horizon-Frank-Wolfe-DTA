"""All eight forecasting baselines from Section 7 and Table 4 of the manuscript."""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR
from torch.utils.data import DataLoader, TensorDataset


class HistoricalAverageBaseline:
    """HA: Predicts target flow using historical lookback mean across the window."""

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "HistoricalAverageBaseline":
        return self

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        return x_eval[:, :, 0].mean(axis=1, keepdims=True).astype(np.float32)


class ARIMABaseline:
    """ARIMA(2,1,2): First-differenced AR(2) + residual MA(2) linear forecaster."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.ar_weights = np.zeros(2, dtype=np.float64)
        self.ma_weights = np.zeros(2, dtype=np.float64)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "ARIMABaseline":
        series = x_train[:, :, 0]  # (N, T)
        diffs = np.diff(series, axis=1)  # (N, T-1)
        phi_x = diffs[:, -3:-1]  # last 2 diffs before final step
        target_diff = y_train.ravel() - series[:, -1]

        xtx = phi_x.T @ phi_x + self.ridge * np.eye(2)
        self.ar_weights = np.linalg.solve(xtx, phi_x.T @ target_diff)

        # Estimate residual MA(2) weights on training residuals
        ar_pred_prev = diffs[:, -4:-2] @ self.ar_weights
        e_prev1 = diffs[:, -2] - ar_pred_prev
        ar_pred_prev2 = diffs[:, -5:-3] @ self.ar_weights
        e_prev2 = diffs[:, -3] - ar_pred_prev2
        res_design = np.column_stack([e_prev1, e_prev2])
        res_target = target_diff - (phi_x @ self.ar_weights)
        self.ma_weights = np.linalg.solve(res_design.T @ res_design + self.ridge * np.eye(2), res_design.T @ res_target)
        return self

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        series = x_eval[:, :, 0]
        diffs = np.diff(series, axis=1)
        phi_x = diffs[:, -3:-1]
        e1 = diffs[:, -2] - (diffs[:, -4:-2] @ self.ar_weights)
        e2 = diffs[:, -3] - (diffs[:, -5:-3] @ self.ar_weights)
        pred_diff = phi_x @ self.ar_weights + np.column_stack([e1, e2]) @ self.ma_weights
        return (series[:, -1] + pred_diff).reshape(-1, 1).astype(np.float32)


class RBFSVRBaseline:
    """SVR (RBF): Radial-basis Support Vector Regression on flattened recent telemetry."""

    def __init__(self, c: float = 10.0, epsilon: float = 0.01) -> None:
        self.model = SVR(kernel="rbf", C=c, epsilon=epsilon)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "RBFSVRBaseline":
        self.model.fit(x_train.reshape(x_train.shape[0], -1), y_train.ravel())
        return self

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        return self.model.predict(x_eval.reshape(x_eval.shape[0], -1)).reshape(-1, 1).astype(np.float32)


class StandardGRUNet(nn.Module):
    """Standard GRU (64 units) baseline."""

    def __init__(self, input_features: int = 3, hidden_size: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        return self.head(h_n[-1])


class CNNLSTMNet(nn.Module):
    """CNN-LSTM hybrid baseline extracting local 1D temporal motifs before LSTM recurrence."""

    def __init__(self, input_features: int = 3, conv_channels: int = 32, hidden_size: int = 48) -> None:
        super().__init__()
        self.conv = nn.Conv1d(input_features, conv_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.lstm = nn.LSTM(conv_channels, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(self.conv(x.transpose(1, 2))).transpose(1, 2)
        _, (h_n, _) = self.lstm(z)
        return self.head(h_n[-1])


class STGCNBlockNet(nn.Module):
    """Lightweight STGCN-style spatio-temporal gated convolutional baseline."""

    def __init__(self, input_features: int = 3, channels: int = 48) -> None:
        super().__init__()
        self.proj = nn.Conv1d(input_features, channels, kernel_size=1)
        self.temp1 = nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1)
        self.spatial_mix = nn.Linear(channels, channels)
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x.transpose(1, 2))
        a, b = self.temp1(h).chunk(2, dim=1)
        glu = a * torch.sigmoid(b)
        pooled = glu.mean(dim=2)
        return self.head(torch.relu(self.spatial_mix(pooled)))


class GraphWaveNetBlockNet(nn.Module):
    """Dilated causal TCN + adaptive feature-mix baseline representing Graph WaveNet."""

    def __init__(self, input_features: int = 3, channels: int = 48) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(input_features, channels, kernel_size=1)
        self.dilated1 = nn.Conv1d(channels, channels * 2, kernel_size=2, dilation=1, padding=1)
        self.dilated2 = nn.Conv1d(channels, channels * 2, kernel_size=2, dilation=2, padding=2)
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.transpose(1, 2))
        for conv in (self.dilated1, self.dilated2):
            f, g = conv(h)[:, :, : h.size(2)].chunk(2, dim=1)
            h = h + torch.tanh(f) * torch.sigmoid(g)
        return self.head(h[:, :, -1])


class AqibDeepLSTMNet(nn.Module):
    """Deep multi-layer wide LSTM baseline (Aqib et al., 2019)."""

    def __init__(self, input_features: int = 3, hidden_size: int = 96) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_features, hidden_size, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1])


class TorchBaselineWrapper:
    """Unified fit/predict wrapper for PyTorch baseline networks."""

    def __init__(self, net: nn.Module, epochs: int = 15, batch_size: int = 32, lr: float = 1e-3, seed: int = 42) -> None:
        self.net = net
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "TorchBaselineWrapper":
        torch.manual_seed(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()),
            batch_size=self.batch_size,
            shuffle=True,
        )
        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
        return self

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.from_numpy(x_eval).float()).cpu().numpy().astype(np.float32)


def build_all_baselines(epochs: int = 15, batch_size: int = 32, seed: int = 42) -> Dict[str, object]:
    """Instantiate all eight comparative baselines from Section 7 and Table 4."""
    return {
        "Historical Average (HA)": HistoricalAverageBaseline(),
        "ARIMA(2,1,2)": ARIMABaseline(),
        "SVR (RBF)": RBFSVRBaseline(),
        "Standard GRU": TorchBaselineWrapper(StandardGRUNet(), epochs=epochs, batch_size=batch_size, seed=seed),
        "CNN-LSTM": TorchBaselineWrapper(CNNLSTMNet(), epochs=epochs, batch_size=batch_size, seed=seed),
        "STGCN": TorchBaselineWrapper(STGCNBlockNet(), epochs=epochs, batch_size=batch_size, seed=seed),
        "Graph WaveNet": TorchBaselineWrapper(GraphWaveNetBlockNet(), epochs=epochs, batch_size=batch_size, seed=seed),
        "Aqib et al.": TorchBaselineWrapper(AqibDeepLSTMNet(), epochs=epochs, batch_size=batch_size, seed=seed),
    }
