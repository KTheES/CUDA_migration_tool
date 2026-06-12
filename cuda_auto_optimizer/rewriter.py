from __future__ import annotations

import difflib
import re
from pathlib import Path

RESTRICTABLE_POINTER_RE = re.compile(r"\b(float|double|int|long|short|char)\s*\*\s*(\w+)")
KERNEL_SIGNATURE_RE = re.compile(r"(__global__\s+[\w:<>,*&\s]+?\s+[A-Za-z_]\w*\s*\([^)]*\))")


def rewrite_source(source: Path, output: Path, rules: list[str] | None = None) -> dict:
    rules = rules or ["restrict", "launch_bounds_hint"]
    original = source.read_text(encoding="utf-8")
    rewritten = original
    applied = []

    if "restrict" in rules:
        rewritten, count = _add_restrict(rewritten)
        if count:
            applied.append({"rule": "restrict", "edits": count})

    if "launch_bounds_hint" in rules:
        rewritten, count = _add_launch_bounds_hint(rewritten)
        if count:
            applied.append({"rule": "launch_bounds_hint", "edits": count})

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rewritten, encoding="utf-8")
    diff = "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            rewritten.splitlines(),
            fromfile=str(source),
            tofile=str(output),
            lineterm="",
        )
    )
    diff_path = output.with_suffix(output.suffix + ".diff")
    diff_path.write_text(diff + "\n", encoding="utf-8")

    return {
        "source": str(source),
        "output": str(output),
        "diff": str(diff_path),
        "applied": applied,
        "changed": original != rewritten,
    }


def _add_restrict(text: str) -> tuple[str, int]:
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        segment = match.group(0)
        if "__restrict__" in segment:
            return segment
        count += 1
        return RESTRICTABLE_POINTER_RE.sub(r"\1* __restrict__ \2", segment)

    return KERNEL_SIGNATURE_RE.sub(replace, text), count


def _add_launch_bounds_hint(text: str) -> tuple[str, int]:
    if "CUDA_AUTO_LAUNCH_BOUNDS" in text:
        return text, 0
    replacement_count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal replacement_count
        replacement_count += 1
        return match.group(1).replace("__global__", "__global__ __launch_bounds__(CUDA_AUTO_LAUNCH_BOUNDS)", 1)

    rewritten = KERNEL_SIGNATURE_RE.sub(replace, text)
    if replacement_count:
        header = "#ifndef CUDA_AUTO_LAUNCH_BOUNDS\n#define CUDA_AUTO_LAUNCH_BOUNDS 256\n#endif\n\n"
        rewritten = header + rewritten
    return rewritten, replacement_count
