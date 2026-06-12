from __future__ import annotations

import json
from pathlib import Path

from .agent import make_optimization_plan
from .analyzer import analyze_project
from .knowledge_base import query_gpu
from .search import run_search


def optimize_project(
    project: Path,
    config: Path,
    target_gpu: str | None,
    output_dir: Path,
    dry_run: bool = False,
    backend: str | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_project(project)
    kb = query_gpu(output_dir / "gpu_knowledge.json", target_gpu) if target_gpu else None
    plan = make_optimization_plan(analysis, target_gpu=target_gpu)
    tune_result = run_search(config, strategy="grid", dry_run=dry_run, backend=backend)

    report = {
        "project": str(project),
        "target_gpu": target_gpu,
        "analysis": analysis,
        "knowledge": kb,
        "plan": plan,
        "tuning": {
            "backend": backend or "config",
            "variant_count": len(tune_result.variants),
            "best": tune_result.best.label if tune_result.best else None,
            "report_path": str(tune_result.report_path),
        },
    }
    (output_dir / "optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "optimization_summary.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict) -> str:
    lines = [
        "# Optimization Summary",
        "",
        f"Project: `{report['project']}`",
        f"Target GPU: `{report.get('target_gpu') or 'unspecified'}`",
        "",
        "## Analysis",
        "",
        f"- Sources: {report['analysis']['source_count']}",
        f"- Kernels: {report['analysis']['kernel_count']}",
        "",
        "## Plan",
        "",
    ]
    lines.extend(f"- {step}" for step in report["plan"]["steps"])
    lines.extend(
        [
            "",
            "## Tuning",
            "",
            f"- Backend: `{report['tuning']['backend']}`",
            f"- Variants: {report['tuning']['variant_count']}",
            f"- Best: `{report['tuning']['best']}`",
            f"- Report: `{report['tuning']['report_path']}`",
            "",
        ]
    )
    return "\n".join(lines)
