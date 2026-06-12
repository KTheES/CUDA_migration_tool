from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Variant:
    index: int
    defines: dict[str, str]
    compiler_flags: list[str]

    @property
    def label(self) -> str:
        define_part = "_".join(f"{key}{value}" for key, value in sorted(self.defines.items()))
        flag_digest = hashlib.sha1(" ".join(self.compiler_flags).encode("utf-8")).hexdigest()[:8]
        flag_part = "flags" + flag_digest
        return f"v{self.index:03d}_{define_part}_{flag_part}"


@dataclass
class VariantResult:
    variant: Variant
    backend: str = "cuda"
    executable: Path | None = None
    compile_command: list[str] = field(default_factory=list)
    compile_ok: bool = False
    compile_stdout: str = ""
    compile_stderr: str = ""
    run_ok: bool = False
    validation_passed: bool = False
    elapsed_samples_ms: list[float] = field(default_factory=list)
    checksum: float | None = None
    error: str | None = None

    @property
    def label(self) -> str:
        return self.variant.label

    @property
    def mean_ms(self) -> float:
        if not self.elapsed_samples_ms:
            return float("inf")
        return sum(self.elapsed_samples_ms) / len(self.elapsed_samples_ms)


@dataclass
class TuneResult:
    variants: list[Variant]
    results: list[VariantResult]
    best: VariantResult | None
    report_path: Path
    json_path: Path
