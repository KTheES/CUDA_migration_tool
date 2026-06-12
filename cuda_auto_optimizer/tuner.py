from __future__ import annotations

import itertools
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .models import TuneResult, Variant, VariantResult
from .reporter import write_reports

METRIC_RE = re.compile(
    r"validation=(?P<validation>PASS|FAIL).*?"
    r"elapsed_ms=(?P<elapsed>[0-9]+(?:\.[0-9]+)?).*?"
    r"checksum=(?P<checksum>-?[0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class TunerConfig:
    backend: str
    source: Path
    build_dir: Path
    output_dir: Path
    executable_name: str
    defines: dict[str, list[str]]
    compiler_flag_sets: list[list[str]]
    benchmark_repeats: int
    timeout_seconds: int


class Tuner:
    def __init__(self, config: TunerConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, path: Path, backend: str | None = None) -> "Tuner":
        data = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent.parent if path.parent.name == "configs" else path.parent
        config = TunerConfig(
            source=(base / data["source"]).resolve(),
            build_dir=(base / data.get("build_dir", "build")).resolve(),
            output_dir=(base / data.get("output_dir", "reports")).resolve(),
            executable_name=data.get("executable_name", "benchmark"),
            backend=backend or data.get("backend", "cuda"),
            defines={key: [str(item) for item in values] for key, values in data["defines"].items()},
            compiler_flag_sets=data.get("compiler_flag_sets", [["-O3"]]),
            benchmark_repeats=int(data.get("benchmark_repeats", 5)),
            timeout_seconds=int(data.get("timeout_seconds", 30)),
        )
        return cls(config)

    def run(self, dry_run: bool = False) -> TuneResult:
        variants = self._variants()
        report_path = self.config.output_dir / "summary.md"
        json_path = self.config.output_dir / "results.json"

        if dry_run:
            return TuneResult(variants=variants, results=[], best=None, report_path=report_path, json_path=json_path)

        self.config.build_dir.mkdir(parents=True, exist_ok=True)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        results = [self._evaluate(variant) for variant in variants]
        valid = [item for item in results if item.compile_ok and item.run_ok and item.validation_passed]
        best = min(valid, key=lambda item: item.mean_ms) if valid else None

        tune_result = TuneResult(
            variants=variants,
            results=results,
            best=best,
            report_path=report_path,
            json_path=json_path,
        )
        write_reports(tune_result, self.config.output_dir)
        return tune_result

    def _variants(self) -> list[Variant]:
        keys = list(self.config.defines.keys())
        define_products = itertools.product(*(self.config.defines[key] for key in keys))
        variants = []
        index = 0
        for values in define_products:
            defines = dict(zip(keys, values))
            for flags in self.config.compiler_flag_sets:
                variants.append(Variant(index=index, defines=defines, compiler_flags=list(flags)))
                index += 1
        return variants

    def _evaluate(self, variant: Variant) -> VariantResult:
        executable = self._executable_path(variant)
        compile_command = self._compile_command(variant, executable)
        result = VariantResult(
            variant=variant,
            backend=self.config.backend,
            executable=executable,
            compile_command=compile_command,
        )

        if self.config.backend == "mock":
            return self._evaluate_mock(variant, result)
        if self.config.backend != "cuda":
            result.error = f"unsupported backend: {self.config.backend}"
            return result

        try:
            compile_proc = subprocess.run(
                compile_command,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result.error = f"compile failed: {exc}"
            return result

        result.compile_stdout = compile_proc.stdout
        result.compile_stderr = compile_proc.stderr
        result.compile_ok = compile_proc.returncode == 0
        if not result.compile_ok:
            result.error = result.compile_stderr.strip() or "nvcc returned a non-zero exit code"
            return result

        for _ in range(self.config.benchmark_repeats):
            try:
                run_proc = subprocess.run(
                    [str(executable)],
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                result.error = f"benchmark failed: {exc}"
                return result

            if run_proc.returncode != 0:
                result.error = run_proc.stderr.strip() or "benchmark returned a non-zero exit code"
                return result

            parsed = METRIC_RE.search(run_proc.stdout)
            if not parsed:
                result.error = f"benchmark output did not match contract: {run_proc.stdout.strip()}"
                return result

            result.run_ok = True
            result.validation_passed = parsed.group("validation").upper() == "PASS"
            result.elapsed_samples_ms.append(float(parsed.group("elapsed")))
            result.checksum = float(parsed.group("checksum"))
            if not result.validation_passed:
                result.error = "benchmark reported validation=FAIL"
                return result

        return result

    def _evaluate_mock(self, variant: Variant, result: VariantResult) -> VariantResult:
        result.compile_ok = True
        result.run_ok = True
        result.validation_passed = True
        result.compile_stdout = "mock backend: compile skipped"
        result.compile_stderr = ""
        result.checksum = 3145728.0
        base_ms = 1.25
        block_size = _int_define(variant, "BLOCK_SIZE", 256)
        unroll = _int_define(variant, "UNROLL", 1)
        flag_bonus = 0.93 if "-O3" in variant.compiler_flags else 1.0
        fast_math_bonus = 0.97 if "--use_fast_math" in variant.compiler_flags else 1.0
        occupancy_penalty = 1.0 + abs(block_size - 256) / 1024.0
        unroll_bonus = {1: 1.0, 2: 0.92, 4: 0.88, 8: 0.90}.get(unroll, 1.05)
        model_ms = base_ms * occupancy_penalty * unroll_bonus * flag_bonus * fast_math_bonus
        jitter_seed = int(variant.label.encode("utf-8").hex(), 16)
        for repeat in range(self.config.benchmark_repeats):
            jitter = ((jitter_seed + repeat * 17) % 19 - 9) * 0.001
            result.elapsed_samples_ms.append(round(max(0.01, model_ms + jitter), 6))
        return result

    def _compile_command(self, variant: Variant, executable: Path) -> list[str]:
        command = ["nvcc", str(self.config.source), "-o", str(executable)]
        for key, value in variant.defines.items():
            command.append(f"-D{key}={value}")
        command.extend(variant.compiler_flags)
        return command

    def _executable_path(self, variant: Variant) -> Path:
        suffix = ".exe" if _is_windows() else ""
        return self.config.build_dir / f"{self.config.executable_name}_{variant.label}{suffix}"


def _is_windows() -> bool:
    return "\\" in str(Path.cwd()) or Path("C:\\").exists()


def _int_define(variant: Variant, name: str, default: int) -> int:
    try:
        return int(variant.defines.get(name, default))
    except ValueError:
        return default
