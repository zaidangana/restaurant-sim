#!/usr/bin/env python
"""CLI: run one scenario from a YAML config.

Usage:
    python scripts/run_scenario.py --config config/default.yaml \
        --seed 20261126 --output outputs/baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runner import DEFAULT_CONFIG, load_config, run_baseline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one restaurant queue scenario")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="YAML scenario file (default: config/default.yaml)",
    )
    parser.add_argument("--seed", type=int, default=None, help="override RNG seed")
    parser.add_argument(
        "--output",
        default=None,
        help="output directory (default: outputs/baseline)",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="only print the summary JSON path"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    summary = run_baseline(config, seed=args.seed, output_dir=args.output)

    if args.quiet:
        print(summary["outputs"]["summary"])
        return 0

    metrics = summary["simulation"]["metrics"]
    print(json.dumps(
        {
            "config": str(Path(args.config).resolve()),
            "seed": summary["meta"]["seed"],
            "n_servers": metrics["n_servers"],
            "n_customers": metrics["n_customers"],
            "mean_wait_min": round(metrics["mean_wait_min"], 4),
            "p95_wait_min": round(metrics["p95_wait_min"], 4),
            "pct_customers_waiting": round(metrics["pct_customers_waiting"], 2),
            "utilization": round(metrics["utilization"], 4),
            "makespan_min": round(metrics["makespan_min"], 2),
            "outputs": summary["outputs"],
        },
        indent=2,
    ))
    for warning in summary["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())