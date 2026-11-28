import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_comparison(path, rows):
    flat_rows = pd.json_normalize(rows, sep="_")
    flat_rows.to_csv(path, index=False)


def save_pipeline(path, pipeline):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
