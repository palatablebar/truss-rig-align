"""Package execution entry point for `python3 -m truss_rig_align`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from truss_rig_align.cli import main as cli_main


def _resolve_default_argv(raw_argv: Sequence[str]) -> list[str]:
    """Provide a safe default subcommand when invoked without arguments."""
    if raw_argv:
        return list(raw_argv)
    default_cmd = os.environ.get("TRUSS_RIG_DEFAULT_CMD", "demo").strip()
    if default_cmd in ("demo", "bench", "fault-replay", "serve", "board"):
        return [default_cmd]
    return ["demo"]


def run_module_entrypoint(raw_argv: Sequence[str] | None = None) -> int:
    """Invoke the truss_rig_align CLI with clean KeyboardInterrupt handling."""
    effective_argv = _resolve_default_argv(
        sys.argv[1:] if raw_argv is None else raw_argv
    )
    try:
        return cli_main(effective_argv)
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted by user.\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(run_module_entrypoint())
