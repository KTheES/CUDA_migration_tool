from __future__ import annotations

import random
from pathlib import Path

from .models import TuneResult, Variant
from .tuner import Tuner


def run_search(
    config_path: Path,
    strategy: str = "grid",
    budget: int | None = None,
    dry_run: bool = False,
    backend: str | None = None,
) -> TuneResult:
    tuner = Tuner.from_config(config_path, backend=backend)
    variants = tuner._variants()
    selected = _select_variants(variants, strategy=strategy, budget=budget)
    original_variants = tuner._variants
    tuner._variants = lambda: selected  # type: ignore[method-assign]
    try:
        return tuner.run(dry_run=dry_run)
    finally:
        tuner._variants = original_variants  # type: ignore[method-assign]


def _select_variants(variants: list[Variant], strategy: str, budget: int | None) -> list[Variant]:
    if budget is None or budget >= len(variants):
        return variants
    if strategy == "random":
        rng = random.Random(42)
        return sorted(rng.sample(variants, budget), key=lambda item: item.index)
    if strategy in {"grid", "budgeted-grid"}:
        step = max(1, len(variants) // budget)
        return variants[::step][:budget]
    raise ValueError(f"Unsupported search strategy: {strategy}")
