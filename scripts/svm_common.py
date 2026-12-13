"""Data fitting/validasi dan pipeline yang dipakai baseline serta tuning SVM."""

import csv
import hashlib
import json
import warnings
from dataclasses import dataclass

from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class DevelopmentData:
    fit_text: list
    fit_y: list
    val_ids: list
    val_text: list
    val_y: list
    labels: list
    revision: str
    split_hash: str
    split_seed: int


def read_development_data(data_dir):
    manifest = load_json(data_dir / "raw/manifest.json")
    train_path = data_dir / "raw/train.csv"
    if sha256(train_path) != manifest["files"]["train.csv"]["sha256"]:
        raise ValueError("Checksum train.csv berbeda dari manifes audit")
    with train_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    split_path = data_dir / "processed/split_indices.json"
    split = load_json(split_path)
    labels = load_json(data_dir / "processed/label_mapping.json")["id_to_label"]
    fit_ids, val_ids = split["fitting_row_ids"], split["validation_row_ids"]
    if sorted(fit_ids + val_ids) != list(range(len(rows))):
        raise ValueError("Indeks fitting dan validasi harus mencakup setiap baris tepat sekali")
    fit_y = [rows[i]["category"] for i in fit_ids]
    val_y = [rows[i]["category"] for i in val_ids]
    if set(fit_y) != set(labels) or set(val_y) != set(labels):
        raise ValueError("Kelas fitting atau validasi berbeda dari pemetaan label")
    return DevelopmentData(
        fit_text=[rows[i]["text"] for i in fit_ids], fit_y=fit_y, val_ids=val_ids,
        val_text=[rows[i]["text"] for i in val_ids], val_y=val_y, labels=labels,
        revision=manifest["revision"], split_hash=sha256(split_path), split_seed=split["seed"],
    )


def fit_svm(data, ngram_range, min_df, c, seed=42):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=1.0, max_features=None)),
        ("svm", LinearSVC(C=c, random_state=seed, max_iter=1000)),
    ])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(data.fit_text, data.fit_y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in captured)
    predictions = pipeline.predict(data.val_text)
    score = f1_score(data.val_y, predictions, labels=data.labels, average="macro", zero_division=0)
    return pipeline, predictions, float(score), converged
