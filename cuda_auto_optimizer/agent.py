from __future__ import annotations


def make_optimization_plan(analysis: dict, profile: dict | None = None, target_gpu: str | None = None) -> dict:
    steps = []
    for source in analysis.get("sources", [analysis]):
        for kernel in source.get("kernels", []):
            steps.extend(_kernel_steps(kernel))

    if profile:
        for finding in profile.get("findings", []):
            steps.append(f"Profiler: address {finding['issue']} from {finding['metric']}.")

    if target_gpu:
        steps.insert(0, f"Use `{target_gpu}` knowledge-base defaults for the first tuning space.")

    if not steps:
        steps.append("Run Stage 1 tuning with block-size, unroll, and compiler flags.")

    return {
        "target_gpu": target_gpu,
        "step_count": len(steps),
        "steps": _dedupe(steps),
    }


def _kernel_steps(kernel: dict) -> list[str]:
    name = kernel.get("name", "unknown")
    steps = [f"Kernel `{name}`: run parameter tuning and keep only validation-passing variants."]
    if kernel.get("shared_memory"):
        steps.append(f"Kernel `{name}`: inspect shared-memory size and synchronization overhead.")
    if kernel.get("reduction_detected"):
        steps.append(f"Kernel `{name}`: try warp-level and block-level reduction templates.")
    if kernel.get("matrix_multiplication_detected"):
        steps.append(f"Kernel `{name}`: test shared-memory tiling and Tensor Core candidates.")
    if kernel.get("warp_divergence_risk") != "low":
        steps.append(f"Kernel `{name}`: reduce branch divergence around thread/lane-dependent paths.")
    if kernel.get("occupancy_risk") in {"medium", "high"}:
        steps.append(f"Kernel `{name}`: compare occupancy against register and shared-memory usage.")
    return steps


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output
