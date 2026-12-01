"""Compatibility entry; implementation ships with the fullnet package."""
from pathlib import Path
import sys
# Supports a checkout that has not yet been installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'src'))
from fullnet.profile_recovery import *  # noqa: F401,F403
if __name__ == '__main__':
    raise SystemExit(main())
