"""Bandingkan 12 konfigurasi SVM pada split validasi yang digunakan baseline."""

import argparse
import csv
import json
import platform
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import sklearn

from svm_common import fit_svm, load_json, read_development_data, sha256


ROOT = Path(__file__).resolve().parents[1]


def selection_key(row):
    # Skor penuh, lalu unigram, min_df lebih besar, dan C lebih kecil.
    return (-row["validation_macro_f1"], row["ngram_max"], -row["min_df"], row["C"])


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tune(data_dir, output_dir, run_name):
    results = output_dir / "results"
    models = output_dir / "models"
    reference = load_json(results / f"svm_baseline_{run_name}.json")
    data = read_development_data(data_dir)
    mapping_path = data_dir / "processed/label_mapping.json"
    if (data.split_hash != reference["split_sha256"] or data.revision != reference["data_revision"]
            or data.labels != load_json(data_dir / "raw/categories.json")):
        raise ValueError("Periksa revisi data, checksum split, dan urutan label terhadap baseline.")

    rows = []
    best = None
    reference_score = reference["validation_macro_f1"]
    for ngram_max, min_df, c in product((1, 2), (1, 2), (0.1, 1.0, 10.0)):
        model, predictions, score, converged = fit_svm(data, (1, ngram_max), min_df, c)
        row = {
            "ngram_min": 1, "ngram_max": ngram_max, "min_df": min_df, "C": c,
            "validation_macro_f1": score, "vocabulary_size": len(model["tfidf"].vocabulary_),
            "iterations": int(model["svm"].n_iter_), "converged": converged,
            "dual": model["svm"].dual, "max_iter": model["svm"].max_iter,
        }
        rows.append(row)
        print(f"[{len(rows):02}/12] ngram=(1,{ngram_max}) min_df={min_df} C={c:g} macro-F1={score:.6f}", flush=True)
        if (ngram_max, min_df, c) == (1, 1, 1.0):
            baseline_score = score
            if round(score, 6) != round(reference_score, 6):
                raise ValueError(f"Macro-F1 baseline {score:.6f} berbeda dari acuan {reference_score:.6f}.")
        if best is None or selection_key(row) < selection_key(best):
            best, winner, winner_predictions = row, model, predictions

    models.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        model_file = stage / f"svm_tuned_{run_name}.joblib"
        grid = stage / f"svm_tuning_{run_name}.csv"
        validation = stage / f"svm_tuning_{run_name}_predictions.csv"
        summary = stage / f"svm_tuning_{run_name}.json"
        joblib.dump(winner, model_file, compress=3)
        restored = joblib.load(model_file)
        if (restored.predict(data.val_text) != winner_predictions).any():
            raise ValueError("Prediksi validasi berubah sesudah model dimuat ulang.")
        write_table(grid, list(rows[0]), rows)
        fields = ("train_row_id", "label", "prediction")
        write_table(validation, fields, (
            dict(zip(fields, values)) for values in zip(data.val_ids, data.val_y, winner_predictions)
        ))
        report = {
            "run": run_name, "python": platform.python_version(), "platform": platform.platform(),
            "scikit_learn": sklearn.__version__, "data_revision": data.revision,
            "split_sha256": data.split_hash, "split_seed": data.split_seed,
            "label_mapping_sha256": sha256(mapping_path), "svm_seed": 42,
            "fitting_rows": len(data.fit_y), "validation_rows": len(data.val_y), "classes": len(data.labels),
            "configurations": len(rows), "baseline_macro_f1": baseline_score, "winner": best,
            "tfidf_max_df": 1.0, "tfidf_max_features": None, "solver": winner["svm"].get_params(),
            "reload_matches": len(data.val_ids),
            "model_filename": model_file.name, "model_sha256": sha256(model_file),
            "grid_filename": grid.name, "grid_sha256": sha256(grid),
            "predictions_filename": validation.name, "predictions_sha256": sha256(validation),
        }
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        model_file.replace(models / model_file.name)
        for path in (grid, validation, summary):
            path.replace(results / path.name)
    print(f"Hasil tersimpan di {results / summary.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", choices=("local", "colab"), required=True)
    args = parser.parse_args()
    tune(args.data_dir, args.output_dir, args.run_name)
