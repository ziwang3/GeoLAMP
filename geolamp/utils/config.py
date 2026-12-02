"""Config loading and path resolution shared by every script in ``scripts/``.

Each script builds an ``argparse`` parser, then calls :func:`parse_with_config`.
Values resolve in this order: CLI flag > YAML file (``--config``) > parser default.

Directories are never hard-coded:

* ``--data_dir`` or ``$GEOLAMP_DATA``: processed ``*.pt`` datasets.
* ``--runs_dir`` or ``$GEOLAMP_RUNS``: output root, ``<runs_dir>/<task>/<stage>/``.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict

TASKS = ("reacflow", "heat", "elastic")


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", type=str, default=None, help="YAML config (see configs/)")
    parser.add_argument("--task", type=str, default=None, choices=TASKS)
    parser.add_argument("--data_dir", type=str, default=None,
                        help="processed dataset dir (default: $GEOLAMP_DATA)")
    parser.add_argument("--runs_dir", type=str, default=None,
                        help="checkpoint/results root (default: $GEOLAMP_RUNS or ./runs)")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_with_config(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    """Parse args. YAML values become parser defaults, so explicit CLI flags still win."""
    argv = sys.argv[1:] if argv is None else argv
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        cfg = load_yaml(pre.config)
        known = {a.dest for a in parser._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            raise ValueError(f"{pre.config}: unknown keys {unknown}")
        parser.set_defaults(**cfg)
    args = parser.parse_args(argv)
    args.data_dir = args.data_dir or os.environ.get("GEOLAMP_DATA")
    args.runs_dir = args.runs_dir or os.environ.get("GEOLAMP_RUNS") or "runs"
    return args


def require_data_dir(args) -> str:
    if not args.data_dir:
        raise SystemExit("Set --data_dir or $GEOLAMP_DATA to the processed dataset directory.")
    return args.data_dir
