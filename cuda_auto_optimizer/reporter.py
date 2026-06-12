from __future__ import annotations

import json
from pathlib import Path

from .models import TuneResult, VariantResult


def write_reports(result: TuneResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result.report_path.write_text(_markdown(result), encoding="utf-8")
    result.json_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")


def _markdown(result: TuneResult) -> str:
    lines = [
        "# CUDA Tuning Summary",
        "",
        f"Total variants: {len(result.results)}",
        "",
    ]

    if result.best is None:
        lines.extend(["## Best Variant", "", "No valid variant found.", ""])
    else:
        lines.extend(
            [
                "## Best Variant",
                "",
        f"- Label: `{result.best.label}`",
        f"- Mean time: `{result.best.mean_ms:.4f} ms`",
        f"- Backend: `{result.best.backend}`",
        f"- Defines: `{result.best.variant.defines}`",
        f"- Compiler flags: `{result.best.variant.compiler_flags}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Results",
            "",
            "| Variant | Compile | Validation | Mean ms | Samples |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for item in sorted(result.results, key=lambda entry: entry.mean_ms):
        validation = "PASS" if item.validation_passed else "FAIL"
        compile_state = "PASS" if item.compile_ok else "FAIL"
        mean = "inf" if item.mean_ms == float("inf") else f"{item.mean_ms:.4f}"
        samples = ", ".join(f"{sample:.4f}" for sample in item.elapsed_samples_ms)
        lines.append(f"| `{item.label}` | {compile_state} | {validation} | {mean} | {samples} |")

    lines.append("")
    return "\n".join(lines)


def _jsonable(result: TuneResult) -> dict:
    return {
        "best": _variant_result(result.best) if result.best else None,
        "results": [_variant_result(item) for item in result.results],
    }


def _variant_result(item: VariantResult | None) -> dict | None:
    if item is None:
        return None
    return {
        "label": item.label,
        "backend": item.backend,
        "defines": item.variant.defines,
        "compiler_flags": item.variant.compiler_flags,
        "compile_ok": item.compile_ok,
        "run_ok": item.run_ok,
        "validation_passed": item.validation_passed,
        "elapsed_samples_ms": item.elapsed_samples_ms,
        "mean_ms": item.mean_ms,
        "checksum": item.checksum,
        "error": item.error,
        "executable": str(item.executable) if item.executable else None,
    }
