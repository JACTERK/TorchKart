"""Repeat independent TorchKart training runs with fresh emulators."""

import sys

from src.run_manager import main, worker_main


if __name__ == "__main__":
    raise SystemExit(worker_main() if sys.argv[1:] == ["--worker"] else main())
