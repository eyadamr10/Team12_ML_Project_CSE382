from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "H2.csv"
OUTPUTS = ROOT / "outputs"
ARTIFACTS = ROOT / "artifacts"
SEED = 42
TASKS = ("regression", "classification")
TARGETS = {"regression": "ADR", "classification": "IsCanceled"}
