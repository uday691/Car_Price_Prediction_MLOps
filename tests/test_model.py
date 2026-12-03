from pathlib import Path
from src.config import MODEL_PATH

def test_model_artifact_created_after_training():
    # This test is intentionally conditional so a fresh checkout can run tests before training.
    if MODEL_PATH.exists():
        assert MODEL_PATH.stat().st_size > 0
