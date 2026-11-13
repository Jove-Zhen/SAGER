"""One entry point for offline validation, data conversion, and paid evaluation."""

import argparse
from pathlib import Path

from sager import __version__
from sager.config import load_config


def build_parser():
    parser = argparse.ArgumentParser(prog="sager", description="SAGER community implementation (unofficial)")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        sub = commands.add_parser(
            name,
            help='Offline input validation' if name == 'preflight' else 'Run evaluation with an LLM API',
        )
        sub.add_argument("--config", required=True, type=Path)
        sub.add_argument(
            '--data-dir',
            type=Path,
            help='Override dataset path (relative to current directory)',
        )
        sub.add_argument("--users", type=int, help="Exact user count; cannot exceed the eligible cohort")
        sub.add_argument("--user-list", type=Path, help="Ordered JSON list of internal processed user IDs")
        sub.add_argument("--output-root", default="runs", type=Path)
        sub.add_argument("--run-id", help="Optional name; an existing directory is always rejected")
        sub.add_argument("--seed", type=int)
        sub.add_argument("--workers", type=int)
        sub.add_argument("--warmup-workers", type=int)
        sub.add_argument("--debug-prompts", action="store_true")
        sub.add_argument("--debug-users", type=int, default=10)
    commands.add_parser("preprocess", help="Convert trusted InstructRec data to processed TSV")
    smoke = commands.add_parser("smoke", help="Synthetic end-to-end run, no API calls or credentials")
    smoke.add_argument("--output-root", default="runs", type=Path)
    return parser


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "preprocess":
        from sager.data.preprocess import main as preprocess_main
        return preprocess_main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "smoke":
        from sager.smoke import run_smoke
        run_smoke(args.output_root)
        return 0
    overrides = {}
    for section, key, value in [
        ("dataset", "data_dir", args.data_dir.resolve() if args.data_dir else None),
        ("dataset", "seed", args.seed), ("eval", "n_eval_users", args.users),
        ("eval", "eval_user_list", args.user_list.resolve() if args.user_list else None),
        ("train", "parallel_workers", args.workers),
        ("train", "warmup_parallel_workers", args.warmup_workers),
    ]:
        if value is not None:
            overrides.setdefault(section, {})[key] = str(value) if isinstance(value, Path) else value
    try:
        from sager.pipeline import prepare_inputs, execute
        config = load_config(args.config, overrides)
        dataset, workspace = prepare_inputs(config, args.output_root, args.run_id)
        print(f"Fresh run directory: {workspace.root}")
        if args.command == "preflight":
            print(f"Preflight passed: {config['eval']['n_eval_users']} users; no LLM client or API calls")
            return 0
        execute(config, dataset, workspace, debug_prompts=args.debug_prompts,
                debug_users=args.debug_users)
        return 0
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"sager: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
