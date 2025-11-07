from __future__ import annotations
import os, json, random, time
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from rich.console import Console

_con = Console()

@dataclass
class DeviceCfg:
    device: str = "cuda:0"
    amp: bool = True
    deterministic: bool = False

def setup_device(cfg: DeviceCfg) -> torch.device:
    if not torch.cuda.is_available() and cfg.device.startswith("cuda"):
        _con.print("[yellow]CUDA not available; falling back to CPU[/yellow]")
        return torch.device("cpu")
    dev = torch.device(cfg.device) if cfg.device != "auto" else (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )
    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
    return dev

def fix_seeds(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_jsonl(path: str, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
