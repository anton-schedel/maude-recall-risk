"""Make the prediction and the linking scripts importable in the tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "prediction"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "linking"))
