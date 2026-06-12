from __future__ import annotations

import json
from pathlib import Path

DEFAULT_GPU_KB = {
    "RTX 3080": {
        "architecture": "Ampere",
        "starting_block_sizes": [128, 256, 512],
        "notes": ["Benchmark memory coalescing and occupancy tradeoffs."],
    },
    "RTX 4090": {
        "architecture": "Ada Lovelace",
        "starting_block_sizes": [128, 256, 512],
        "notes": ["Large L2 cache can change memory-bound tuning results."],
    },
    "A100": {
        "architecture": "Ampere",
        "starting_block_sizes": [128, 256, 512],
        "notes": ["Consider Tensor Core and cp.async paths for matrix workloads."],
    },
    "H100": {
        "architecture": "Hopper",
        "starting_block_sizes": [128, 256, 512],
        "notes": ["Consider TMA and warp-group MMA for advanced kernels."],
    },
    "B100": {
        "architecture": "Blackwell",
        "starting_block_sizes": [128, 256, 512],
        "notes": ["Treat as an evolving target and verify with hardware metrics."],
    },
}


def ensure_kb(path: Path) -> dict:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_GPU_KB, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def query_gpu(path: Path, gpu: str | None = None) -> dict:
    data = ensure_kb(path)
    if gpu is None:
        return {"gpus": sorted(data.keys())}
    return {"gpu": gpu, "knowledge": data.get(gpu), "found": gpu in data}
