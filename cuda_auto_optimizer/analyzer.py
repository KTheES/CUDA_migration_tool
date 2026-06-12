from __future__ import annotations

import re
from pathlib import Path

KERNEL_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(?:[\w:<>,*&\s]+?)\s+([A-Za-z_]\w*)\s*\(",
    re.MULTILINE,
)
IGNORED_DIRS = {".git", ".svn", ".hg", "__pycache__", "build", "reports", ".pytest_cache"}

PARAM_RE = re.compile(r"\((?P<params>.*?)\)", re.DOTALL)
GLOBAL_LOAD_RE = re.compile(r"\b(?P<array>[A-Za-z_]\w*)\s*\[[^\]]+\]")
SHARED_RE = re.compile(r"__shared__\s+")
BARRIER_RE = re.compile(r"__syncthreads\s*\(")
DIVERGENCE_RE = re.compile(r"\b(if|switch)\s*\([^)]*(threadIdx|warp|lane)[^)]*\)")
REDUCTION_RE = re.compile(r"(\+=|atomicAdd|atomicMax|atomicMin|atomicCAS|__shfl|warpReduce|blockReduce)")
MATMUL_NAME_RE = re.compile(r"\b(matmul|gemm|matrixMul|sgemm|dgemm|hgemm)\b", re.IGNORECASE)
MATMUL_BODY_RE = re.compile(r"for\s*\([^)]*\)\s*{[^{}]*for\s*\([^)]*\)\s*{[^{}]*for\s*\(", re.DOTALL)


def analyze_source(source: Path) -> dict:
    text = source.read_text(encoding="utf-8")
    kernels = []
    for match in KERNEL_RE.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        body = _extract_function_body(text, match.end())
        kernels.append(_kernel_report(match.group(1), line, body))

    return {
        "source": str(source),
        "kernel_count": len(kernels),
        "kernels": kernels,
    }


def analyze_project(root: Path) -> dict:
    sources = sorted(_source_files(root))
    reports = [analyze_source(source) for source in sources]
    kernels = [kernel for report in reports for kernel in report["kernels"]]
    return {
        "root": str(root),
        "source_count": len(sources),
        "kernel_count": len(kernels),
        "sources": reports,
        "summary": _project_summary(kernels),
    }


def _kernel_report(name: str, line: int, body: str) -> dict:
    arrays = sorted(set(match.group("array") for match in GLOBAL_LOAD_RE.finditer(body)))
    shared_memory = bool(SHARED_RE.search(body))
    barriers = len(BARRIER_RE.findall(body))
    reduction = bool(REDUCTION_RE.search(body))
    matmul = bool(MATMUL_NAME_RE.search(name) or MATMUL_BODY_RE.search(body))
    divergence = bool(DIVERGENCE_RE.search(body))
    pattern = "matrix_multiplication" if matmul else "reduction" if reduction else "generic"
    occupancy_risk = _occupancy_risk(shared_memory, barriers, body)
    recommendations = _recommendations(shared_memory, reduction, matmul, divergence, arrays)

    return {
        "name": name,
        "line": line,
        "pattern": pattern,
        "shared_memory": shared_memory,
        "barriers": barriers,
        "memory_access_arrays": arrays,
        "reduction_detected": reduction,
        "matrix_multiplication_detected": matmul,
        "warp_divergence_risk": "medium" if divergence else "low",
        "occupancy_risk": occupancy_risk,
        "recommendations": recommendations,
    }


def _extract_function_body(text: str, start: int) -> str:
    open_brace = text.find("{", start)
    if open_brace == -1:
        return ""

    depth = 0
    for index in range(open_brace, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1 : index]
    return text[open_brace + 1 :]


def _occupancy_risk(shared_memory: bool, barriers: int, body: str) -> str:
    local_arrays = len(re.findall(r"\b(float|double|int)\s+\w+\s*\[[^\]]+\]", body))
    if shared_memory and (barriers > 2 or local_arrays > 2):
        return "high"
    if shared_memory or barriers or local_arrays:
        return "medium"
    return "low"


def _recommendations(
    shared_memory: bool,
    reduction: bool,
    matmul: bool,
    divergence: bool,
    arrays: list[str],
) -> list[str]:
    items = []
    if arrays and not shared_memory:
        items.append("Check coalescing and consider shared-memory tiling for repeated global reads.")
    if reduction:
        items.append("Benchmark warp-level reductions and block-level shared-memory reductions.")
    if matmul and not shared_memory:
        items.append("Try tiled matrix multiplication with shared memory and Tensor Core paths when applicable.")
    if divergence:
        items.append("Review branch conditions that depend on thread or lane identifiers.")
    if not items:
        items.append("Start with block-size, unroll, and compiler-flag tuning.")
    return items


def _project_summary(kernels: list[dict]) -> dict:
    patterns: dict[str, int] = {}
    for kernel in kernels:
        patterns[kernel["pattern"]] = patterns.get(kernel["pattern"], 0) + 1
    return {
        "patterns": patterns,
        "high_occupancy_risk": [kernel["name"] for kernel in kernels if kernel["occupancy_risk"] == "high"],
        "divergence_risk": [kernel["name"] for kernel in kernels if kernel["warp_divergence_risk"] != "low"],
    }


def _source_files(root: Path):
    for suffix in ("*.cu", "*.cuh"):
        for path in root.rglob(suffix):
            if any(part in IGNORED_DIRS for part in path.parts):
                continue
            yield path
