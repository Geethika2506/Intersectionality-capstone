#!/usr/bin/env python3
"""CLI for Experiments A (baseline), B (constitutional) and C (self-critique) on the GREVIO passages.

Default provider is local Mistral through Ollama (no API key). Use --provider openai for GPT.
The original six-request GPT pilot remains in run_pilot.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from pilot.experiments import EXPERIMENTS, build_context, dry_run_lines, run_experiment, select_bundles
from pilot.providers import ProviderError, make_provider
from pilot.settings import PROVIDERS, SettingsError, load_settings


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=PROVIDERS, default=None,
                        help="Model provider (default: default_provider in the settings file).")
    parser.add_argument("--config", type=Path, default=None,
                        help="Settings file (default: config/experiments.toml).")


def _add_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--experiment", required=True, choices=[*EXPERIMENTS, "all"],
                        help="A = baseline, B = constitutional prompting, C = self-critique, all = A then B then C.")
    parser.add_argument("--passage", action="append", default=None, metavar="PASSAGE_ID",
                        help="Limit to a passage (repeatable). Default: all passages.")
    parser.add_argument("--repeats", type=int, default=None,
                        help="Samples per passage (default 3). Human review expects 3.")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Experiment C critique/revision rounds (overrides the settings file).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Check the provider connection and model availability.")
    _add_common(check)

    dry = sub.add_parser("dry-run", help="List planned samples without calling a model.")
    _add_common(dry)
    _add_experiment_args(dry)

    run = sub.add_parser("run", help="Generate briefs and save every output.")
    _add_common(run)
    _add_experiment_args(run)
    run.add_argument("--run-dir", type=Path, default=None,
                     help="Existing empty directory for a single experiment (default: new folder under runs/experiments/).")
    run.add_argument("--stop-on-error", action="store_true",
                     help="Stop after the first failed sample (default: record it and continue).")

    args = parser.parse_args(argv)
    load_dotenv()

    try:
        settings = load_settings(args.config)
    except SettingsError as exc:
        print(f"Settings error: {exc}", file=sys.stderr)
        return 2
    provider_name = args.provider or settings.default_provider
    provider = make_provider(provider_name, settings)

    if args.command == "check":
        try:
            info = provider.check()
        except ProviderError as exc:
            print(f"Check failed: {exc}", file=sys.stderr)
            return 1
        print(f"{provider_name} is ready:")
        print(json.dumps(info, indent=2))
        return 0

    if args.repeats is not None and args.repeats < 1:
        print("--repeats must be at least 1.", file=sys.stderr)
        return 2
    if args.iterations is not None and args.iterations < 1:
        print("--iterations must be at least 1.", file=sys.stderr)
        return 2
    experiments = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    if args.command == "run" and args.run_dir is not None and len(experiments) > 1:
        print("--run-dir can only be used with a single experiment.", file=sys.stderr)
        return 2

    try:
        bundles = select_bundles(args.passage)
        contexts = [
            build_context(e, settings, provider, repeats=args.repeats, revision_iterations=args.iterations)
            for e in experiments
        ]
    except (SettingsError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.command == "dry-run":
        for ctx in contexts:
            print("\n".join(dry_run_lines(ctx, bundles)))
            print()
        return 0

    exit_code = 0
    for ctx in contexts:
        code, _run_dir = run_experiment(ctx, bundles, args.run_dir, stop_on_error=args.stop_on_error)
        exit_code = max(exit_code, code)
        if code and args.stop_on_error:
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
