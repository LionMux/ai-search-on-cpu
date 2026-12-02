"""PyInstaller entrypoint for aisearch-cli.exe (Headless CLI)."""

from __future__ import annotations

import multiprocessing


def _boot() -> int:
    multiprocessing.freeze_support()
    from aisearch.cli import main as cli_main

    return cli_main.main()


if __name__ == "__main__":
    raise SystemExit(_boot())
