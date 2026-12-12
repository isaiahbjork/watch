import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).with_name("fixtures")


@pytest.fixture(scope="session")
def cat():
    return cv2.imread(str(FIX / "chelsea.png"))


@pytest.fixture(scope="session")
def dfine():
    from watch.detector import DFineDetector, fetch_weights
    try:
        fetch_weights()
    except Exception as e:  # offline and not cached
        pytest.skip(f"D-FINE weights unavailable: {e}")
    return DFineDetector(min_confidence=0.4, threads=2)
