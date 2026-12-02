"""PyInstaller entrypoint for AISearchCPU.exe (Desktop pywebview UI)."""

from __future__ import annotations

import multiprocessing


def _boot() -> int:
    multiprocessing.freeze_support()
    from aisearch.ui import desktop

    return desktop.main()


if __name__ == "__main__":
    raise SystemExit(_boot())
