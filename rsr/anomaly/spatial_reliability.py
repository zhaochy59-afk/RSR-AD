from __future__ import annotations

import math
import torch


def spatial_reference_weights(
    neighbor_indices: torch.Tensor,
    grid_h: int,
    sigma: float = 0.05,
    floor: float = 0.25,
) -> torch.Tensor:
    """Return the validated spatial reliability weights for KNN references.

    `neighbor_indices` has shape [N,K]. Nearby references are down-weighted,
    but never removed; the minimum weight is `floor`.
    """
    if neighbor_indices.ndim != 2:
        raise ValueError(f"Expected [N,K] neighbor indices, got {tuple(neighbor_indices.shape)}")
    n = int(neighbor_indices.shape[0])
    device = neighbor_indices.device
    rows = torch.arange(n, device=device)
    rr = rows // int(grid_h)
    cc = rows % int(grid_h)

    nb_r = rr[neighbor_indices]
    nb_c = cc[neighbor_indices]
    denom = max(int(grid_h) - 1, 1)
    dr = (nb_r.float() - rr[:, None].float()) / denom
    dc = (nb_c.float() - cc[:, None].float()) / denom
    ds = torch.sqrt(dr * dr + dc * dc) / math.sqrt(2.0)

    c_space = 1.0 - torch.exp(-(ds * ds) / (2.0 * float(sigma) * float(sigma)))
    return float(floor) + (1.0 - float(floor)) * c_space
