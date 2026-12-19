"""Muat model yang dibekukan pada validasi, setelah checksum artefak dicocokkan."""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .settings import ROOT


@dataclass
class LoadedModel:
    version: str
    pipeline: str
    predict: Callable[[str], str]


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_frozen_model(settings):
    selection = json.loads(settings.selection.read_text(encoding="utf-8"))
    labels = json.loads(settings.labels.read_text(encoding="utf-8"))["id_to_label"]
    if _sha256(settings.labels) != selection["label_mapping_sha256"]:
        raise RuntimeError("Pemetaan label berbeda dari keputusan model.")
    artifact = selection["artifact"]
    path = settings.models_dir / Path(artifact["path"]).relative_to("models")
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from inference import load_bert_predictor, load_svm_predictor  # fungsi yang sama dengan benchmark

    if selection["model"] == "bert":
        actual = {f.name: _sha256(f) for f in path.iterdir() if f.is_file()}
        if actual != artifact["sha256"]:
            raise RuntimeError(f"Checksum checkpoint berbeda dari model yang dibekukan: {path}")
        predict = load_bert_predictor(path, labels, artifact["max_length"])
    else:
        if _sha256(path) != artifact["sha256"]:
            raise RuntimeError(f"Checksum pipeline berbeda dari model yang dibekukan: {path}")
        predict = load_svm_predictor(path)
    return LoadedModel(version=selection["model_version"], pipeline=selection["model"], predict=predict)
