from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def tensor_to_numpy(tensor: torch.Tensor, dtype: Any = np.float32) -> np.ndarray:
    """Convert a tensor to NumPy without using torch's NumPy bridge.

    Some torch builds compiled against NumPy 1.x warn or fail when NumPy 2.x is
    installed. Going through a Python list is slower but robust for this demo's
    small visualization arrays.
    """

    return np.asarray(tensor.detach().cpu().tolist(), dtype=dtype)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    config: dict[str, Any],
    loss_history: list[float],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "loss_history": loss_history,
        },
        path,
    )


def load_checkpoint(path: str | Path, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location)
