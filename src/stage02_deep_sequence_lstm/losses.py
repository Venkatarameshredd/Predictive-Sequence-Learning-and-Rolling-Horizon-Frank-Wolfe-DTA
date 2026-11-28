"""L2-regularized Mean Squared Error (MSE) objective per Eq. (10)."""

import torch
import torch.nn as nn


class L2RegularizedMSELoss(nn.Module):
    """MSE loss augmented with explicit L2 weight penalty lambda * sum(w^2)."""

    def __init__(self, l2_lambda: float = 1e-4) -> None:
        super().__init__()
        self.l2_lambda = l2_lambda
        self.mse = nn.MSELoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor, model: nn.Module) -> torch.Tensor:
        loss = self.mse(preds, targets)
        if self.l2_lambda > 0.0:
            l2_penalty = sum((p ** 2).sum() for p in model.parameters() if p.requires_grad)
            loss = loss + self.l2_lambda * l2_penalty
        return loss
