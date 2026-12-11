"""
models.py
PyTorch sequence and spatio-temporal forecasting architectures (input_dim=5:
q, v, o, sin(tod), cos(tod) -> 6 outputs: q & o at 15, 30, 60 min):
- Proposed Regularized Stacked LSTM (2 layers: 48 -> Dropout 0.15 -> 24 -> Linear 6)
- Standard GRU (48 units -> Linear 6)
- 1D-CNN-LSTM (Conv1d 32 -> LSTM 32 -> Linear 6)
- STGCN-lite (2-layer Graph Convolution over link line-graph + GRU 32 -> Linear 6)
"""
import torch
import torch.nn as nn


class ProposedStackedLSTM(nn.Module):
    """
    Compact two-layer stacked LSTM with interleaved Spatio-Temporal Dropout
    predicting [q(t+1), q(t+2), q(t+4), o(t+1), o(t+2), o(t+4)].
    """
    def __init__(self, input_dim=5, hidden1=48, hidden2=24, out_dim=6, dropout_p=0.15, use_dropout=True, single_layer=False):
        super().__init__()
        self.single_layer = single_layer
        self.use_dropout = use_dropout
        self.lstm1 = nn.LSTM(input_dim, hidden1, batch_first=True)
        self.dropout = nn.Dropout(p=dropout_p) if use_dropout else nn.Identity()
        if not single_layer:
            self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
            self.fc = nn.Linear(hidden2, out_dim)
        else:
            self.fc = nn.Linear(hidden1, out_dim)

    def forward(self, x):
        out1, _ = self.lstm1(x)
        if self.single_layer:
            feat = out1[:, -1, :]
        else:
            out1 = self.dropout(out1)
            out2, _ = self.lstm2(out1)
            feat = out2[:, -1, :]
        # Residual persistence skip from current normalized (q_t, o_t)
        base = torch.cat([x[:, -1, 0:1].repeat(1, 3), x[:, -1, 2:3].repeat(1, 3)], dim=-1)
        return base + self.fc(feat)


class StandardGRUModel(nn.Module):
    def __init__(self, input_dim=5, hidden=48, out_dim=6):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim=5, channels=32, hidden=32, out_dim=6):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)

    def forward(self, x):
        z = self.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.fc(out[:, -1, :])


class SpatioTemporalGCN(nn.Module):
    """
    Lightweight Spatio-Temporal Graph Convolutional Network (STGCN-lite):
    Processes full network tensor (B, T, E, d) via normalized link-adjacency
    propagation followed by a shared temporal GRU across links.
    """
    def __init__(self, A_hat, input_dim=5, gcn_dim=24, hidden=32, out_dim=6):
        super().__init__()
        self.register_buffer("A_hat", A_hat)
        self.gcn_w1 = nn.Linear(input_dim, gcn_dim)
        self.gcn_w2 = nn.Linear(gcn_dim, gcn_dim)
        self.gru = nn.GRU(gcn_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        B, T, E, d = x.shape
        h = torch.einsum("ij,btjd->btid", self.A_hat, x)
        h = self.relu(self.gcn_w1(h))
        h = torch.einsum("ij,btjd->btid", self.A_hat, h)
        h = self.relu(self.gcn_w2(h))
        h_seq = h.permute(0, 2, 1, 3).reshape(B * E, T, -1)
        out, _ = self.gru(h_seq)
        pred = self.fc(out[:, -1, :])
        return pred.view(B, E, -1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
