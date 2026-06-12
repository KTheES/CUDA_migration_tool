from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path


def profile_executable(
    executable: Path,
    output_dir: Path,
    tool: str = "auto",
    timeout_seconds: int = 120,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_tool(tool)
    if selected is None:
        report = {
            "status": "skipped",
            "reason": "Nsight Compute, Nsight Systems, and nvidia-smi were not found on PATH.",
            "executable": str(executable),
        }
        _write_profile(output_dir, report)
        return report

    if selected == "ncu":
        command = ["ncu", "--csv", "--target-processes", "all", str(executable)]
    elif selected == "nsys":
        report_base = output_dir / "nsys_profile"
        command = ["nsys", "profile", "-o", str(report_base), str(executable)]
    else:
        command = ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"]

    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        report = {"status": "failed", "tool": selected, "error": str(exc), "command": command}
        _write_profile(output_dir, report)
        return report

    report = {
        "status": "ok" if proc.returncode == 0 else "failed",
        "tool": selected,
        "command": command,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-12000:],
        "stderr": proc.stderr[-12000:],
        "metrics": _parse_metrics(proc.stdout),
    }
    _write_profile(output_dir, report)
    return report


def load_profile(path: Path) -> dict:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return {"rows": list(csv.DictReader(handle))}
    return {"raw": path.read_text(encoding="utf-8")}


def bottleneck_report(profile: dict) -> dict:
    metrics = profile.get("metrics", {})
    findings = []
    for key, value in metrics.items():
        lowered = key.lower()
        if "occupancy" in lowered and _as_float(value) is not None and _as_float(value) < 50:
            findings.append({"issue": "Low occupancy", "metric": key, "value": value})
        if "memory" in lowered and "throughput" in lowered:
            findings.append({"issue": "Memory throughput needs review", "metric": key, "value": value})
        if "warp" in lowered and "efficiency" in lowered and _as_float(value) is not None and _as_float(value) < 75:
            findings.append({"issue": "Warp efficiency risk", "metric": key, "value": value})
    return {"finding_count": len(findings), "findings": findings}


def _select_tool(tool: str) -> str | None:
    candidates = [tool] if tool != "auto" else ["ncu", "nsys", "nvidia-smi"]
    for candidate in candidates:
        if shutil.which(candidate):
            return candidate
    return None


def _parse_metrics(output: str) -> dict:
    metrics = {}
    for line in output.splitlines():
        parts = [part.strip().strip('"') for part in line.split(",")]
        if len(parts) >= 3 and parts[0] and parts[-1]:
            metrics[parts[0]] = parts[-1]
    return metrics


def _write_profile(output_dir: Path, report: dict) -> None:
    (output_dir / "profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _as_float(value: object) -> float | None:
    try:
        return float(str(value).replace("%", "").strip())
    except ValueError:
        return None
