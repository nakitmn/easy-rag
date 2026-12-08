"""Compatibility entry point; all environment access lives in common.config."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import *  # noqa: F401,F403

if __name__ == "__main__":
    from common.config import self_check
    sys.exit(self_check())
