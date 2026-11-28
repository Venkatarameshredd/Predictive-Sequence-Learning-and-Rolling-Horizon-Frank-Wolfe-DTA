"""Loader for Caltrans PeMS04 / PeMS08 benchmark archives and road-network distance graphs."""

import os
from typing import Tuple
import numpy as np
import pandas as pd


def load_pems_dataset(
    dataset_name: str = "pems04",
    data_root: str = "data/raw",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load PeMS04 or PeMS08 telemetry (T, N, 3) reordered to [flow, speed, occupancy] and edge distances.

    Standard PeMS .npz stores channels as [flow, occupancy, speed]; this helper normalizes
    channel order to [flow, speed, occupancy] to match Stage 01-02 input convention.
    """
    key = dataset_name.lower()
    if key not in ("pems04", "pems08"):
        raise ValueError(f"Unsupported PeMS benchmark '{dataset_name}'. Expected 'pems04' or 'pems08'.")

    folder = os.path.join(data_root, key)
    npz_path = os.path.join(folder, f"{key}.npz")
    dist_path = os.path.join(folder, "distance.csv")

    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing PeMS archive: {npz_path}")

    raw = np.load(npz_path)["data"].astype(np.float64)
    # Reorder [flow(0), occupancy(1), speed(2)] -> [flow(0), speed(2), occupancy(1)]
    reordered = raw[..., [0, 2, 1]]
    dist_df = pd.read_csv(dist_path) if os.path.exists(dist_path) else pd.DataFrame(columns=["from", "to", "cost"])
    return reordered, dist_df
