"""Resolve submission paths independently of the original Windows checkout."""

import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("SUZHOU_WORKSPACE", PACKAGE_ROOT / "workspace")).resolve()
DATA_ROOT = WORKSPACE / "core"
SPATIAL_OUTPUT = WORKSPACE / "experiments" / "spatial"
TEMPORAL_OUTPUT = WORKSPACE / "experiments" / "temporal"
GROUP_OUTPUT = WORKSPACE / "experiments" / "neighborhoods"
BASELINES = PACKAGE_ROOT / "src" / "baselines"
VENDOR = PACKAGE_ROOT / "vendor" / "scipilot"


def activate():
    """Expose legacy module names needed by imports and saved model files."""
    directories = [BASELINES, VENDOR, *(PACKAGE_ROOT / "src").iterdir()]
    for directory in directories:
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
