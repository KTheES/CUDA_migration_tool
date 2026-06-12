from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

METRIC_RE = re.compile(
    r"validation=(?P<validation>PASS|FAIL).*?"
    r"elapsed_ms=(?P<elapsed>-?[0-9]+(?:\.[0-9]+)?).*?"
    r"checksum=(?P<checksum>-?[0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE | re.DOTALL,
)


def validate_commands(
    baseline_command: list[str],
    candidate_command: list[str],
    tolerance: float,
    output_dir: Path,
    timeout_seconds: int = 60,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = _run(baseline_command, timeout_seconds)
    candidate = _run(candidate_command, timeout_seconds)
    passed = False
    difference = None

    if baseline.get("checksum") is not None and candidate.get("checksum") is not None:
        difference = abs(baseline["checksum"] - candidate["checksum"])
        passed = bool(baseline["validation_passed"] and candidate["validation_passed"] and difference <= tolerance)

    report = {
        "passed": passed,
        "tolerance": tolerance,
        "checksum_difference": difference,
        "baseline": baseline,
        "candidate": candidate,
    }
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _run(command: list[str], timeout_seconds: int) -> dict:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc), "command": command}

    parsed = METRIC_RE.search(proc.stdout)
    result = {
        "ok": proc.returncode == 0,
        "command": command,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "validation_passed": False,
        "elapsed_ms": None,
        "checksum": None,
    }
    if parsed:
        result["validation_passed"] = parsed.group("validation").upper() == "PASS"
        result["elapsed_ms"] = float(parsed.group("elapsed"))
        result["checksum"] = float(parsed.group("checksum"))
    return result
