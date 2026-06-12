from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import make_optimization_plan
from .analyzer import analyze_project, analyze_source
from .knowledge_base import query_gpu
from .orchestrator import optimize_project
from .profiler import bottleneck_report, load_profile, profile_executable
from .rewriter import rewrite_source
from .search import run_search
from .tuner import Tuner
from .validator import validate_commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cuda-auto-optimizer",
        description="Automated CUDA tuning MVP.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tune = subparsers.add_parser("tune", help="Generate, compile, benchmark, and rank variants.")
    tune.add_argument("--config", required=True, help="Path to a JSON tuning config.")
    tune.add_argument("--backend", choices=["cuda", "mock"], default=None, help="Override config backend.")
    tune.add_argument("--dry-run", action="store_true", help="Print variants without compiling.")

    analyze = subparsers.add_parser("analyze", help="Discover CUDA kernels in a .cu file.")
    analyze.add_argument("--source", required=True, help="Path to a CUDA source file.")
    analyze.add_argument("--project", action="store_true", help="Treat --source as a project directory.")
    analyze.add_argument("--json", action="store_true", help="Print JSON instead of text.")

    profile = subparsers.add_parser("profile", help="Run Nsight/nvidia-smi profiling wrapper.")
    profile.add_argument("--executable", required=True, help="Executable to profile.")
    profile.add_argument("--output-dir", default="reports/profile", help="Directory for profile.json.")
    profile.add_argument("--tool", default="auto", choices=["auto", "ncu", "nsys", "nvidia-smi"])

    bottleneck = subparsers.add_parser("bottleneck", help="Summarize profiler bottlenecks from JSON/CSV/text.")
    bottleneck.add_argument("--profile", required=True, help="Profile file path.")

    rewrite = subparsers.add_parser("rewrite", help="Apply conservative CUDA source rewrites.")
    rewrite.add_argument("--source", required=True, help="Input CUDA source.")
    rewrite.add_argument("--output", required=True, help="Output CUDA source.")
    rewrite.add_argument("--rules", default="restrict,launch_bounds_hint", help="Comma-separated rules.")

    validate = subparsers.add_parser("validate", help="Compare baseline and candidate benchmark commands.")
    validate.add_argument("--baseline", nargs="+", required=True, help="Baseline executable command.")
    validate.add_argument("--candidate", nargs="+", required=True, help="Candidate executable command.")
    validate.add_argument("--tolerance", type=float, default=1e-4, help="Checksum tolerance.")
    validate.add_argument("--output-dir", default="reports/validation")

    search = subparsers.add_parser("search", help="Run budgeted grid or random tuning search.")
    search.add_argument("--config", required=True)
    search.add_argument("--strategy", default="grid", choices=["grid", "budgeted-grid", "random"])
    search.add_argument("--budget", type=int)
    search.add_argument("--backend", choices=["cuda", "mock"], default=None)
    search.add_argument("--dry-run", action="store_true")

    plan = subparsers.add_parser("plan", help="Generate an optimization plan from analysis/profile data.")
    plan.add_argument("--project", required=True, help="CUDA project directory.")
    plan.add_argument("--target-gpu", default=None)
    plan.add_argument("--profile", default=None, help="Optional profile JSON/CSV/text path.")

    kb = subparsers.add_parser("kb", help="Query the GPU knowledge base.")
    kb.add_argument("--path", default="data/gpu_knowledge.json")
    kb.add_argument("--gpu", default=None)

    optimize = subparsers.add_parser("optimize", help="Run the staged project optimizer.")
    optimize.add_argument("--project", required=True)
    optimize.add_argument("--config", required=True)
    optimize.add_argument("--target-gpu", default=None)
    optimize.add_argument("--output-dir", default="reports/optimization")
    optimize.add_argument("--backend", choices=["cuda", "mock"], default=None)
    optimize.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "tune":
        tuner = Tuner.from_config(Path(args.config), backend=args.backend)
        result = tuner.run(dry_run=args.dry_run)
        if args.dry_run:
            for variant in result.variants:
                print(variant.label)
            return 0

        print(f"Report: {result.report_path}")
        if result.best is None:
            print("No valid variant found.")
            return 2

        print(f"Best: {result.best.label} ({result.best.mean_ms:.4f} ms)")
        return 0

    if args.command == "analyze":
        report = analyze_project(Path(args.source)) if args.project else analyze_source(Path(args.source))
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            if args.project:
                print(f"Project: {report['root']}")
                print(f"Sources: {report['source_count']}")
                print(f"Kernels: {report['kernel_count']}")
            else:
                print(f"Source: {report['source']}")
            kernels = report.get("kernels", [])
            if args.project:
                kernels = [kernel for source in report["sources"] for kernel in source["kernels"]]
            for kernel in kernels:
                print(f"- {kernel['name']} at line {kernel['line']} pattern={kernel['pattern']}")
            if not kernels:
                print("No __global__ kernels found.")
        return 0

    if args.command == "profile":
        report = profile_executable(Path(args.executable), Path(args.output_dir), tool=args.tool)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] in {"ok", "skipped"} else 2

    if args.command == "bottleneck":
        print(json.dumps(bottleneck_report(load_profile(Path(args.profile))), indent=2))
        return 0

    if args.command == "rewrite":
        rules = [rule.strip() for rule in args.rules.split(",") if rule.strip()]
        print(json.dumps(rewrite_source(Path(args.source), Path(args.output), rules), indent=2))
        return 0

    if args.command == "validate":
        report = validate_commands(args.baseline, args.candidate, args.tolerance, Path(args.output_dir))
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 2

    if args.command == "search":
        result = run_search(
            Path(args.config),
            strategy=args.strategy,
            budget=args.budget,
            dry_run=args.dry_run,
            backend=args.backend,
        )
        if args.dry_run:
            for variant in result.variants:
                print(variant.label)
        else:
            print(f"Report: {result.report_path}")
            print(f"Best: {result.best.label if result.best else 'none'}")
        return 0 if args.dry_run or result.best else 2

    if args.command == "plan":
        analysis = analyze_project(Path(args.project))
        profile = bottleneck_report(load_profile(Path(args.profile))) if args.profile else None
        print(json.dumps(make_optimization_plan(analysis, profile=profile, target_gpu=args.target_gpu), indent=2))
        return 0

    if args.command == "kb":
        print(json.dumps(query_gpu(Path(args.path), args.gpu), indent=2))
        return 0

    if args.command == "optimize":
        report = optimize_project(
            project=Path(args.project),
            config=Path(args.config),
            target_gpu=args.target_gpu,
            output_dir=Path(args.output_dir),
            dry_run=args.dry_run,
            backend=args.backend,
        )
        print(json.dumps(report, indent=2))
        return 0

    parser.error("Unknown command.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
