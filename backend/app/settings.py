"""Lokasi artefak dan database. Nilai bawaan merujuk ke struktur repo; bisa diganti lewat variabel lingkungan."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(name, default):
    return Path(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    selection: Path = field(default_factory=lambda: _path("BANKING77_SELECTION", ROOT / "artifacts/validation_cpu/model_selection.json"))
    models_dir: Path = field(default_factory=lambda: _path("BANKING77_MODELS", ROOT / "artifacts/models"))
    labels: Path = field(default_factory=lambda: _path("BANKING77_LABELS", ROOT / "data/processed/label_mapping.json"))
    database: Path = field(default_factory=lambda: _path("BANKING77_DB", ROOT / "backend/data/predictions.db"))
    metrics: dict = field(default_factory=lambda: {
        "validation_benchmark": _path("BANKING77_VALIDATION_BENCHMARK", ROOT / "artifacts/validation_cpu/benchmark.json"),
        "test_evaluation": _path("BANKING77_TEST_REPORT", ROOT / "artifacts/test_eval/test_report.json"),
        "test_benchmark": _path("BANKING77_TEST_BENCHMARK", ROOT / "artifacts/test_cpu/benchmark.json"),
    })
    cors_origins: tuple = tuple(os.environ.get("BANKING77_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(","))
    max_chars: int = 2000
